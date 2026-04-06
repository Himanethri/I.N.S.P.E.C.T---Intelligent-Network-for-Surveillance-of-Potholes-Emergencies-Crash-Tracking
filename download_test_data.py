import kagglehub
import os

# Download latest version
path = kagglehub.dataset_download("fahaddalwai/cctvfootagevideo")

print("Path to dataset files:", path)

# List files
for root, dirs, files in os.walk(path):
    for file in files:
        if file.endswith(('.mp4', '.avi', '.mkv')):
            print(f"Found video: {os.path.join(root, file)}")
