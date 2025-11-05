import os
import shutil

base_path = r"E:\ML DATASET"

# Go through top-level categories
for category in os.listdir(base_path):
    category_path = os.path.join(base_path, category)
    if not os.path.isdir(category_path):
        continue

    # For each subfolder in the category
    for subfolder in os.listdir(category_path):
        subfolder_path = os.path.join(category_path, subfolder)
        if os.path.isdir(subfolder_path):
            for file in os.listdir(subfolder_path):
                file_path = os.path.join(subfolder_path, file)
                if os.path.isfile(file_path):
                    # Move file to the parent category folder
                    try:
                        shutil.move(file_path, os.path.join(category_path, file))
                    except Exception as e:
                        print(f"Error moving {file_path}: {e}")

print("Images have been flattened into top-level folders.")

import splitfolders

input_folder = r"E:\ML DATASET"

splitfolders.ratio(input_folder, output="E:/ML_SPLIT", seed=42, ratio=(.8, .1, .1), group_prefix=None)
