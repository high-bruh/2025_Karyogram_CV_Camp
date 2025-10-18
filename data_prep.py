import os
import shutil
import random

# Paths
images_dir = "data/single_chromosomes_object/images"
labels_dir = "data/labels_yolo/single"

output_dir = "dataset"
train_ratio = 0.8  # 80% train, 20% val

# Make folders
for subdir in ["images/train", "images/val", "labels/train", "labels/val"]:
    os.makedirs(os.path.join(output_dir, subdir), exist_ok=True)

# Get all images
image_files = [f for f in os.listdir(images_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
random.shuffle(image_files)

# Split
train_count = int(len(image_files) * train_ratio)
train_files = image_files[:train_count]
val_files = image_files[train_count:]

def move_files(files, split):
    for img_file in files:
        # Move image
        shutil.copy(os.path.join(images_dir, img_file), os.path.join(output_dir, f"images/{split}", img_file))
        
        # Move label (same filename but .txt)
        label_file = os.path.splitext(img_file)[0] + ".txt"
        label_path = os.path.join(labels_dir, label_file)
        if os.path.exists(label_path):
            shutil.copy(label_path, os.path.join(output_dir, f"labels/{split}", label_file))

# Move train and val files
move_files(train_files, "train")
move_files(val_files, "val")

print(f"✅ Split complete: {len(train_files)} train, {len(val_files)} val")
