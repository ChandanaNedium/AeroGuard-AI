import os

file_path = "data/processed/dashboard_train_data.csv"

size_bytes = os.path.getsize(file_path)
size_kb = size_bytes / 1024
size_mb = size_kb / 1024

print("File Size:", round(size_kb, 2), "KB")
print("File Size:", round(size_mb, 2), "MB")