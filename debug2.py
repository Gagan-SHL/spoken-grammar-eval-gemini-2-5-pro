import os

print("--- Debugging Remote Environment ---")

# Check current working directory
print(f"\nCurrent Working Directory: {os.getcwd()}")

# List contents of the root directory
print("\n--- Contents of root directory (/) ---")
try:
    root_contents = os.listdir('/')
    print(root_contents)
except Exception as e:
    print(f"Could not list root directory: {e}")

# Check if our files are in the root directory
my_files = ['train.py', 'test.py', 'verify.py']
found_in_root = [f for f in my_files if f in root_contents]
if found_in_root:
    print(f"\nFound my files in root: {found_in_root}")

# List contents of the /content directory
print("\n--- Contents of /content directory ---")
try:
    content_contents = os.listdir('/content')
    print(content_contents)
except Exception as e:
    print(f"Could not list /content directory: {e}")

print("\n--- End of Debugging ---")
