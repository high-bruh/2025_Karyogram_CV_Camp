import os
import cv2
import xml.etree.ElementTree as ET
from tqdm import tqdm

# ---- PATHS ----
BASE_DIR = r"C:\shite\Coding\Inter-IIT Tech 25\cv\2025_Karyogram_CV_Camp"
IMAGES_DIR = os.path.join(BASE_DIR, "data","24_chromosomes_object", "images")
ANNOTS_DIR = os.path.join(BASE_DIR, "data","24_chromosomes_object", "annotations")
OUTPUT_DIR = r"C:\shite\Coding\Inter-IIT Tech 25\cv\2025_Karyogram_CV_Camp\data_24"

TRAIN_LIST = os.path.join(BASE_DIR, "train.txt")
TEST_LIST = os.path.join(BASE_DIR, "test.txt")

# ---- LABEL MAPPING ----
# Map the letter groups (A,B,C,...) to chromosome numbers
# A1 -> 1, A2 -> 2, ..., G22 -> 22, X -> X, Y -> Y
def normalize_label(name):
    name = name.strip().upper()
    if name == 'X' or name == 'Y':
        return name
    else:
        # Remove leading letter (A,B,C,...)
        for c in "ABCDEFG":
            if name.startswith(c):
                return name[1:]  # e.g. A1 -> 1
    return name  # fallback


def process_split(split_name, split_list):
    split_out_dir = os.path.join(OUTPUT_DIR, split_name)
    os.makedirs(split_out_dir, exist_ok=True)

    with open(split_list, 'r') as f:
        image_ids = [line.strip() for line in f.readlines() if line.strip()]

    for image_id in tqdm(image_ids, desc=f"Processing {split_name}"):
        xml_path = os.path.join(ANNOTS_DIR, f"{image_id}.xml")
        img_path = os.path.join(IMAGES_DIR, f"{image_id}.jpg")

        if not os.path.exists(xml_path) or not os.path.exists(img_path):
            continue

        tree = ET.parse(xml_path)
        root = tree.getroot()
        image = cv2.imread(img_path)

        for obj in root.findall("object"):
            label = normalize_label(obj.find("name").text)
            bbox = obj.find("bndbox")
            xmin = int(bbox.find("xmin").text)
            ymin = int(bbox.find("ymin").text)
            xmax = int(bbox.find("xmax").text)
            ymax = int(bbox.find("ymax").text)

            crop = image[ymin:ymax, xmin:xmax]
            if crop.size == 0:
                continue

            label_dir = os.path.join(split_out_dir, label)
            os.makedirs(label_dir, exist_ok=True)

            out_path = os.path.join(label_dir, f"{image_id}_{label}_{xmin}.jpg")
            cv2.imwrite(out_path, crop)


# ---- MAIN ----
process_split("train", TRAIN_LIST)
process_split("test", TEST_LIST)

print("✅ Dataset successfully prepared at:", OUTPUT_DIR)
