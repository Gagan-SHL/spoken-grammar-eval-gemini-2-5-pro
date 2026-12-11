
import argparse
import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torch.utils.data import Dataset, DataLoader
from transformers import Wav2Vec2Model, BertModel, BertTokenizer
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error
import math

# region Helper Functions and Classes

def set_seed(seed):
    """Set seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class SpokenGrammarDataset(Dataset):
    """Custom Dataset for spoken grammar scoring."""
    def __init__(self, data_frame, audio_dir, tokenizer, max_audio_sec, is_train=False, augment=False):
        self.data_frame = data_frame
        self.audio_dir = audio_dir
        self.tokenizer = tokenizer
        self.max_audio_sec = max_audio_sec
        self.sample_rate = 16000
        self.is_train = is_train
        self.augment = augment

    def __len__(self):
        return len(self.data_frame)

    def _apply_augmentations(self, waveform):
        """Apply training-only augmentations."""
        if not self.augment:
            return waveform

        # Random gain
        gain_db = random.uniform(-6, 6)
        gain_factor = 10**(gain_db / 20)
        waveform = waveform * gain_factor

        # Additive Gaussian noise
        snr_db = random.uniform(15, 30)
        noise = torch.randn_like(waveform)

        signal_power = waveform.pow(2).mean()
        noise_power = noise.pow(2).mean()

        if signal_power > 1e-6 and noise_power > 1e-6:
            snr = 10**(snr_db / 10)
            scale = (signal_power / (snr * noise_power)).sqrt()
            waveform = waveform + noise * scale

        return waveform

    def __getitem__(self, idx):
        row = self.data_frame.iloc[idx]
        try:
            audio_path = os.path.join(self.audio_dir, row['filename'])
            waveform, sample_rate = torchaudio.load(audio_path)
        except Exception as e:
            print(f"Warning: Could not load audio for {row['filename']}. Returning zeros. Error: {e}")
            waveform = torch.zeros(1, self.sample_rate * 1)
            sample_rate = self.sample_rate

        if sample_rate != self.sample_rate:
            waveform = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=self.sample_rate)(waveform)

        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)

        max_len = int(self.max_audio_sec * self.sample_rate)
        if waveform.shape[1] > max_len:
            waveform = waveform[:, :max_len]

        waveform = self._apply_augmentations(waveform)

        transcript = row['transcript']
        score = torch.tensor(row['score'], dtype=torch.float)

        return {
            "id": row['id'],
            "waveform": waveform.squeeze(0),
            "transcript": transcript,
            "score": score
        }

def collate_fn(batch, tokenizer, audio_pad_value=0.0):
    """Collate function to handle padding for batching."""
    # Handle transcripts and scores
    transcripts = [item['transcript'] for item in batch]
    scores = torch.stack([item['score'] for item in batch])
    ids = [item['id'] for item in batch]

    # Tokenize text
    text_inputs = tokenizer(transcripts, padding=True, truncation=True, return_tensors="pt")

    # Handle audio
    waveforms = [item['waveform'] for item in batch]
    max_wave_len = max(w.shape[0] for w in waveforms)

    padded_waveforms = torch.full((len(waveforms), max_wave_len), audio_pad_value, dtype=torch.float)
    audio_key_padding_mask = torch.ones((len(waveforms), max_wave_len), dtype=torch.bool) # True means ignore

    for i, w in enumerate(waveforms):
        padded_waveforms[i, :w.shape[0]] = w
        audio_key_padding_mask[i, :w.shape[0]] = False # False means attend

    return {
        "ids": ids,
        "waveforms": padded_waveforms,
        "audio_key_padding_mask": audio_key_padding_mask,
        "text_inputs": text_inputs,
        "scores": scores
    }

class LearnableWeightedSum(nn.Module):
    """Computes a learnable weighted sum of hidden layers."""
    def __init__(self, num_layers):
        super().__init__()
        self.num_layers = num_layers
        # The weights are often initialized to be equal.
        # We use Parameter to make it learnable.
        self.layer_weights = nn.Parameter(torch.ones(num_layers))

    def forward(self, hidden_states):
        # hidden_states is a tuple of tensors, one for each layer
        # Stack along a new dimension to allow for weighted sum
        stacked_hidden = torch.stack(hidden_states, dim=0) # (num_layers, batch, seq_len, dim)

        # Softmax to get weights that sum to 1
        softmax_weights = F.softmax(self.layer_weights, dim=0)

        # Reshape weights for broadcasting
        # (num_layers, 1, 1, 1) to multiply with (num_layers, batch, seq_len, dim)
        weighted_sum = (stacked_hidden * softmax_weights.view(-1, 1, 1, 1)).sum(dim=0)
        return weighted_sum, softmax_weights

# endregion

# region Model Components

class MaskedAttentionPooling(nn.Module):
    """Attention-based pooling that handles padding."""
    def __init__(self, in_features, d_model):
        super().__init__()
        self.attention_net = nn.Sequential(
            nn.Linear(in_features, d_model),
            nn.Tanh(),
            nn.Linear(d_model, 1)
        )

    def forward(self, features, key_padding_mask):
        """
        Args:
            features (torch.Tensor): (batch, seq_len, dim)
            key_padding_mask (torch.Tensor): (batch, seq_len), True for padded
        """
        attn_logits = self.attention_net(features).squeeze(-1) # (batch, seq_len)
        attn_logits.masked_fill_(key_padding_mask, -float('inf'))
        attn_weights = F.softmax(attn_logits, dim=-1)

        pooled_output = torch.bmm(attn_weights.unsqueeze(1), features).squeeze(1) # (batch, dim)
        return pooled_output

# endregion

# region Main Model
class SpokenGrammarScoringModel(nn.Module):
    def __init__(self, d_model=256):
        super().__init__()
        self.d_model = d_model

        # --- Audio Stream ---
        self.wav2vec = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base-960h")
        self.wav2vec.freeze_feature_extractor()
        for param in self.wav2vec.parameters():
            param.requires_grad = False

        self.audio_layer_sum = LearnableWeightedSum(len(self.wav2vec.config.hidden_states_output) if hasattr(self.wav2vec.config, 'hidden_states_output') and self.wav2vec.config.hidden_states_output else 13)
        self.audio_project = nn.Linear(self.wav2vec.config.hidden_size, d_model)

        transformer_encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model*4, dropout=0.1, activation='relu', batch_first=True
        )
        self.audio_transformer_encoder = nn.TransformerEncoder(transformer_encoder_layer, num_layers=1)
        self.audio_pooling = MaskedAttentionPooling(d_model, d_model)

        # --- Text Stream ---
        self.bert = BertModel.from_pretrained("bert-base-uncased")
        for param in self.bert.parameters():
            param.requires_grad = False

        self.text_layer_sum = LearnableWeightedSum(len(self.bert.config.hidden_states_output) if hasattr(self.bert.config, 'hidden_states_output') and self.bert.config.hidden_states_output else 13)
        self.text_project = nn.Linear(self.bert.config.hidden_size, d_model)

        self.text_gru = nn.GRU(
            d_model, d_model, bidirectional=True, batch_first=True
        )
        self.text_pooling_project = nn.Linear(d_model * 4, d_model) # 2 for bidir * 2 for (mean+max)

        # --- Cross-Modal Attention ---
        self.cross_attention = nn.MultiheadAttention(embed_dim=d_model, num_heads=4, dropout=0.1, batch_first=True)
        self.cross_modal_norm = nn.LayerNorm(d_model)
        # Note: Using text_pooling_project for projection after mean pooling as well
        self.cross_modal_project = nn.Linear(d_model, d_model)

        # --- Fusion and Scoring ---
        self.gate_logit_net = nn.Linear(d_model * 3, d_model * 3)
        self.mlp_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, 1)
        )

    def forward(self, waveforms, audio_key_padding_mask, text_inputs):
        # === Audio Stream ===
        # Wav2Vec2 expects no padding mask for feature extraction, but needs it for transformer blocks
        w2v_output = self.wav2vec(waveforms, attention_mask=~audio_key_padding_mask, output_hidden_states=True)
        audio_frames, _ = self.audio_layer_sum(w2v_output.hidden_states)
        audio_frames = self.audio_project(audio_frames) # (batch, audio_seq_len, d_model)

        # Create key padding mask for Transformer encoder. The shape matches the subsampled audio frames
        audio_transformer_mask = F.interpolate(audio_key_padding_mask.float().unsqueeze(1), size=audio_frames.shape[1]).squeeze(1).bool()

        audio_frames_encoded = self.audio_transformer_encoder(audio_frames, src_key_padding_mask=audio_transformer_mask)
        audio_vector_a = self.audio_pooling(audio_frames_encoded, audio_transformer_mask) # (batch, d_model)

        # === Text Stream ===
        bert_output = self.bert(**text_inputs, output_hidden_states=True)
        text_tokens, _ = self.text_layer_sum(bert_output.hidden_states)
        text_tokens = self.text_project(text_tokens) # (batch, text_seq_len, d_model)

        # Pack sequence for GRU to ignore padding
        text_lengths = text_inputs['attention_mask'].sum(dim=1).cpu()
        packed_text = nn.utils.rnn.pack_padded_sequence(text_tokens, text_lengths, batch_first=True, enforce_sorted=False)
        gru_output, _ = self.text_gru(packed_text)
        gru_output, _ = nn.utils.rnn.pad_packed_sequence(gru_output, batch_first=True)

        # Masked Mean/Max Pooling
        text_padding_mask = (text_inputs['attention_mask'] == 0) # True for padded
        gru_output.masked_fill_(text_padding_mask.unsqueeze(-1), 0)

        sum_pooled = gru_output.sum(dim=1)
        non_pad_elements = text_lengths.unsqueeze(1).to(gru_output.device)
        mean_pooled = sum_pooled / non_pad_elements

        gru_output.masked_fill_(text_padding_mask.unsqueeze(-1), -float('inf'))
        max_pooled = gru_output.max(dim=1)[0]
        max_pooled.masked_fill_(max_pooled == -float('inf'), 0) # Handle empty sequences

        pooled_t = torch.cat([mean_pooled, max_pooled], dim=1)
        text_vector_t = self.text_pooling_project(pooled_t) # (batch, d_model)

        # === Cross-Modal Attention ===
        # Text tokens (Q) attend to Audio frames (K, V)
        # Query: text_tokens, Key: audio_frames_encoded, Value: audio_frames_encoded
        cross_output, _ = self.cross_attention(
            query=text_tokens,
            key=audio_frames_encoded,
            value=audio_frames_encoded,
            key_padding_mask=audio_transformer_mask
        )
        cross_output = text_tokens + cross_output # Residual connection
        cross_output = self.cross_modal_norm(cross_output)

        # Masked Mean Pooling over the attended text sequence dimension
        cross_output.masked_fill_(text_padding_mask.unsqueeze(-1), 0)
        cross_vector_c = cross_output.sum(dim=1) / non_pad_elements
        cross_vector_c = self.cross_modal_project(cross_vector_c) # (batch, d_model)

        # === Fusion ===
        combined_vectors = torch.cat([audio_vector_a, text_vector_t, cross_vector_c], dim=1)
        gate_logits = self.gate_logit_net(combined_vectors).view(-1, self.d_model, 3) # (batch, d_model, 3)
        gate_weights = F.softmax(gate_logits, dim=-1)

        fused_vector = (
            audio_vector_a * gate_weights[:, :, 0] +
            text_vector_t * gate_weights[:, :, 1] +
            cross_vector_c * gate_weights[:, :, 2]
        )

        # === Scoring Head ===
        raw_score = self.mlp_head(fused_vector).squeeze(-1)

        # The problem asks to keep predictions in 1-5 range.
        # A scaled and shifted sigmoid is a common way to do this.
        # score = 1 + 4 * sigmoid(raw_score)
        final_score = torch.sigmoid(raw_score) * 4 + 1
        return final_score
# endregion

def main():
    parser = argparse.ArgumentParser(description="Spoken Grammar Scoring Training")
    parser.add_argument("--data_csv", type=str, required=True, help="Path to the data CSV file.")
    parser.add_argument("--audio_dir", type=str, required=True, help="Path to the directory containing audio files.")
    parser.add_argument("--d_model", type=int, default=256, help="Model dimension.")
    parser.add_argument("--max_audio_sec", type=int, default=30, help="Max audio duration in seconds.")
    parser.add_argument("--l1_weight", type=float, default=0.5, help="Weight for L1 loss.")
    parser.add_argument("--mse_weight", type=float, default=0.5, help="Weight for MSE loss.")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size.")
    parser.add_argument("--num_workers", type=int, default=2, help="Number of dataloader workers.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--lr_seq", type=float, default=1e-5, help="Learning rate for sequence layers.")
    parser.add_argument("--lr_head", type=float, default=1e-3, help="Learning rate for head, fusion, and layer weights.")
    parser.add_argument("--save_path", type=str, default="model.pt", help="Path to save the model checkpoint.")

    args = parser.parse_args()
    set_seed(args.seed)

    # --- Data ---
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    df = pd.read_csv(args.data_csv)
    # Simple train/val split for demonstration
    train_df = df.sample(frac=0.8, random_state=args.seed)
    val_df = df.drop(train_df.index)

    train_dataset = SpokenGrammarDataset(train_df, args.audio_dir, tokenizer, args.max_audio_sec, is_train=True, augment=True)
    val_dataset = SpokenGrammarDataset(val_df, args.audio_dir, tokenizer, args.max_audio_sec, is_train=False)

    collate_with_tokenizer = lambda batch: collate_fn(batch, tokenizer)

    # Worker init function for reproducibility with multiple workers
    def seed_worker(worker_id):
        worker_seed = torch.initial_seed() % 2**32
        np.random.seed(worker_seed)
        random.seed(worker_seed)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_with_tokenizer, num_workers=args.num_workers, worker_init_fn=seed_worker)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_with_tokenizer, num_workers=args.num_workers)

    # --- Model and Optimizer ---
    model = SpokenGrammarScoringModel(d_model=args.d_model)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # --- Parameter Groups ---
    # As per instructions: AdamW with weight decay 0.01, not applied to biases, LayerNorm, or layer-weight scalars.
    # Two learning rates: one for sequence layers, one for the rest.

    # Group 1: Sequence layers with weight decay
    seq_params_wd = []
    # Group 2: Sequence layers without weight decay (biases, layernorm)
    seq_params_no_wd = []
    # Group 3: Head/Fusion/Weights with weight decay
    head_params_wd = []
    # Group 4: Head/Fusion/Weights without weight decay
    head_params_no_wd = []

    # Identify sequence layers
    seq_layers = [
        model.audio_project, model.audio_transformer_encoder,
        model.text_project, model.text_gru,
        model.cross_attention, model.cross_modal_norm, model.cross_modal_project
    ]

    for module in seq_layers:
        for name, param in module.named_parameters():
            if not param.requires_grad:
                continue
            if 'bias' in name or 'norm' in name.lower():
                seq_params_no_wd.append(param)
            else:
                seq_params_wd.append(param)

    # Identify other trainable parameters (head, fusion, layer weights)
    all_params = set(model.parameters())
    seq_params_set = set(seq_params_wd) | set(seq_params_no_wd)
    head_fusion_weight_params = all_params - seq_params_set

    for param in head_fusion_weight_params:
        if not param.requires_grad:
            continue
        # Custom check for our LearnableWeightedSum layer_weights
        if param.dim() < 2: # heuristic for scalars, biases, e.g. layer_weights
            head_params_no_wd.append(param)
        else:
            head_params_wd.append(param)

    optimizer_groups = [
        {'params': seq_params_wd, 'lr': args.lr_seq, 'weight_decay': 0.01},
        {'params': seq_params_no_wd, 'lr': args.lr_seq, 'weight_decay': 0.0},
        {'params': head_params_wd, 'lr': args.lr_head, 'weight_decay': 0.01},
        {'params': head_params_no_wd, 'lr': args.lr_head, 'weight_decay': 0.0}
    ]

    optimizer = torch.optim.AdamW(optimizer_groups)

    total_steps = len(train_loader) * args.epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

    # --- Print initial info ---
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    print(f"Model Parameters: {total_params:,}")
    print(f"  - Trainable: {trainable_params:,}")
    print(f"  - Frozen:    {frozen_params:,}")
    print("\nOptimizer Parameter Groups:")
    for i, group in enumerate(optimizer.param_groups):
        print(f"  Group {i}: {len(group['params'])} params, lr={group['lr']:.0e}, wd={group['weight_decay']:.2f}")

    # --- Training Loop ---
    l1_loss_fn = nn.L1Loss()
    mse_loss_fn = nn.MSELoss()

    for epoch in range(args.epochs):
        model.train()
        total_train_loss = 0
        total_l1_loss = 0
        total_mse_loss = 0
        grad_norm_sum = 0

        for batch in train_loader:
            optimizer.zero_grad()

            waveforms = batch['waveforms'].to(device)
            audio_key_padding_mask = batch['audio_key_padding_mask'].to(device)
            text_inputs = {k: v.to(device) for k, v in batch['text_inputs'].items()}
            scores = batch['scores'].to(device)

            preds = model(waveforms, audio_key_padding_mask, text_inputs)

            l1 = args.l1_weight * l1_loss_fn(preds, scores)
            mse = args.mse_weight * mse_loss_fn(preds, scores)
            loss = l1 + mse

            loss.backward()

            # Gradient clipping and logging
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            grad_norm_sum += grad_norm.item()

            optimizer.step()
            scheduler.step()

            total_train_loss += loss.item()
            total_l1_loss += l1.item()
            total_mse_loss += mse.item()

        avg_train_loss = total_train_loss / len(train_loader)
        avg_l1_loss = total_l1_loss / len(train_loader)
        avg_mse_loss = total_mse_loss / len(train_loader)
        avg_grad_norm = grad_norm_sum / len(train_loader)

        # --- Validation ---
        model.eval()
        all_preds = []
        all_scores = []
        with torch.no_grad():
            for batch in val_loader:
                waveforms = batch['waveforms'].to(device)
                audio_key_padding_mask = batch['audio_key_padding_mask'].to(device)
                text_inputs = {k: v.to(device) for k, v in batch['text_inputs'].items()}
                scores = batch['scores'].to(device)

                preds = model(waveforms, audio_key_padding_mask, text_inputs)

                all_preds.extend(preds.cpu().numpy())
                all_scores.extend(scores.cpu().numpy())

        # Calculate metrics
        pearson_corr, _ = pearsonr(all_scores, all_preds)
        rmse = math.sqrt(mean_squared_error(all_scores, all_preds))

        print(f"Epoch {epoch+1}/{args.epochs} | "
              f"Train Loss: {avg_train_loss:.4f} | "
              f"L1: {avg_l1_loss:.4f} | MSE: {avg_mse_loss:.4f} | "
              f"Grad Norm: {avg_grad_norm:.4f} | "
              f"Val Pearson: {pearson_corr:.4f} | Val RMSE: {rmse:.4f}")

    # --- Save Model ---
    torch.save(model.state_dict(), args.save_path)
    print(f"
Model saved to {args.save_path}")

if __name__ == "__main__":
    main()
