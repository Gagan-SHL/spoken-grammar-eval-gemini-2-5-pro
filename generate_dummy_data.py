
import os
import pandas as pd
import torch
import torchaudio

def generate_dummy_data(num_samples=10, audio_dir="dummy_audio", data_csv="dummy_data.csv"):
    """
    Generates a dummy dataset with silent audio files and a metadata CSV.
    """
    if not os.path.exists(audio_dir):
        os.makedirs(audio_dir)

    metadata = []
    for i in range(num_samples):
        sample_id = f"sample_{i}"
        filename = f"{sample_id}.wav"
        transcript = f"This is a dummy transcript for sample {i}."
        # Assign scores that span the 1-5 range
        score = 1 + (i % 5)

        metadata.append({
            "id": sample_id,
            "filename": filename,
            "transcript": transcript,
            "score": score
        })

        # Create a short, silent mono WAV file
        audio_path = os.path.join(audio_dir, filename)
        if not os.path.exists(audio_path):
            sample_rate = 16000
            # Generate 1 to 5 seconds of silence to test variable lengths
            duration_sec = random.randint(1, 5)
            waveform = torch.zeros(1, sample_rate * duration_sec)
            torchaudio.save(audio_path, waveform, sample_rate)

    df = pd.DataFrame(metadata)
    df.to_csv(data_csv, index=False)
    print(f"Generated {num_samples} dummy samples.")
    print(f"Audio files in: {audio_dir}")
    print(f"Metadata CSV at: {data_csv}")

if __name__ == "__main__":
    import random
    generate_dummy_data()
