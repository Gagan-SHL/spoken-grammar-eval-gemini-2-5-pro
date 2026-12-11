#!/bin/bash

# Exit on any error
set -e

echo "--- Installing dependencies ---"
pip install --progress-bar off -r requirements.txt

echo "\n--- Generating dummy data ---"
python3 generate_dummy_data.py

echo "\n--- Running training script (1 epoch) ---"
python3 train.py \
    --data_csv dummy_data.csv \
    --audio_dir dummy_audio \
    --epochs 1 \
    --batch_size 4 \
    --num_workers 2 \
    --d_model 64 \
    --save_path dummy_model.pt \
    --seed 42

echo "\n--- Running test script ---"
python3 test.py \
    --data_csv dummy_data.csv \
    --audio_dir dummy_audio \
    --model_path dummy_model.pt \
    --d_model 64 \
    --output_csv preds.csv

echo "\n--- Verification complete. Contents of preds.csv: ---"
cat preds.csv
