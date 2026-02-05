from PIL import Image
import os

def clean_folder(folder_path):
    removed = 0
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            file_path = os.path.join(root, file)
            try:
                img = Image.open(file_path)
                img.verify()   # check if image is valid
            except Exception:
                print("Removing corrupted file:", file_path)
                os.remove(file_path)
                removed += 1
    return removed

train_path = "dataset_split/train"
test_path = "dataset_split/test"

print("Cleaning TRAIN folder...")
r1 = clean_folder(train_path)

print("Cleaning TEST folder...")
r2 = clean_folder(test_path)

print(f"\nRemoved {r1+r2} corrupted images.")
print("Dataset cleaned successfully!")