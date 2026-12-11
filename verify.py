
import os
import subprocess
import sys

def run_command(command):
    """Executes a shell command, prints its output, and exits on error."""
    print(f"\n--- Running command: {' '.join(command)} ---\n")
    try:
        # Using Popen to stream output in real-time
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        )
        for line in iter(process.stdout.readline, ''):
            print(line, end='')

        process.wait()

        if process.returncode != 0:
            print(f"\n--- Command failed with exit code {process.returncode} ---")
            sys.exit(process.returncode)
        else:
            print(f"\n--- Command finished successfully ---")

    except FileNotFoundError:
        print(f"Error: Command not found: {command[0]}")
        sys.exit(1)
    except Exception as e:
        print(f"An error occurred: {e}")
        sys.exit(1)

def main():
    print("========= STARTING VERIFICATION SCRIPT =========")

    # 1. Install dependencies
    # Using --progress-bar off to reduce log noise
    run_command([sys.executable, "-m", "pip", "install", "--progress-bar", "off", "-r", "requirements.txt"])

    # 2. Generate dummy data
    run_command([sys.executable, "generate_dummy_data.py"])

    # Verify that dummy files were created
    assert os.path.exists("dummy_data.csv"), "dummy_data.csv was not created."
    assert os.path.exists("dummy_audio"), "dummy_audio directory was not created."
    print("\n[V] Dummy data generated successfully.")

    # 3. Run training for one epoch on dummy data
    # Using a small d_model to speed up the process for verification
    run_command([
        sys.executable, "train.py",
        "--data_csv", "dummy_data.csv",
        "--audio_dir", "dummy_audio",
        "--epochs", "1",
        "--batch_size", "4",
        "--num_workers", "2",
        "--d_model", "64",
        "--save_path", "dummy_model.pt",
        "--seed", "42" # Ensure reproducibility
    ])

    # Verify that the model checkpoint was created
    assert os.path.exists("dummy_model.pt"), "Model checkpoint dummy_model.pt was not created."
    print("\n[V] Training script ran and created model checkpoint.")

    # 4. Run testing script
    run_command([
        sys.executable, "test.py",
        "--data_csv", "dummy_data.csv",
        "--audio_dir", "dummy_audio",
        "--model_path", "dummy_model.pt",
        "--d_model", "64",
        "--output_csv", "preds.csv"
    ])

    # 5. Verify the output file
    assert os.path.exists("preds.csv"), "Prediction file preds.csv was not created."
    print("\n[V] Testing script ran and created predictions file.")
    print("\n--- Contents of preds.csv: ---")
    with open("preds.csv", "r") as f:
        print(f.read())

    print("========= VERIFICATION SCRIPT FINISHED SUCCESSFULLY =========")

if __name__ == "__main__":
    main()
