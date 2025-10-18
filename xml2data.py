# """
# robust_xml_to_yolo.py

# Usage:
#   python robust_xml_to_yolo.py --images_dir data/single_chromosomes_object/images \
#                                --ann_dir data/single_chromosomes_object/annotations \
#                                --out_labels_dir data/labels_yolo/single \
#                                --mode single \
#                                --split_file train.txt

#   python robust_xml_to_yolo.py --images_dir data/24_chromosomes_object/images \
#                                --ann_dir data/24_chromosomes_object/annotations \
#                                --out_labels_dir data/labels_yolo/24 \
#                                --mode multi24 \
#                                --split_file train.txt

# This script:
#  - Parses Pascal VOC XML files.
#  - Produces YOLO-format .txt files (normalized center x,y,width,height).
#  - Creates an index CSV with basic checks.
# """

# import xml.etree.ElementTree as ET
# from pathlib import Path
# import argparse
# import csv
# from PIL import Image

# # mapping for 24-class dataset (if labels are textual)
# # adjust keys if the annotation uses other text (e.g., "chr1", "1", "X").
# DEFAULT_24_CLASS_ORDER = [str(i) for i in range(1,23)] + ["X", "Y"]
# CLASS_NAME_TO_ID_24 = {name: idx for idx, name in enumerate(DEFAULT_24_CLASS_ORDER)}

# def parse_pascal_voc_xml(xml_path: Path):
#     """Parse XML and return filename, (w,h,depth), list of objects with (name,xmin,ymin,xmax,ymax)."""
#     try:
#         tree = ET.parse(xml_path)
#         root = tree.getroot()
#     except Exception as e:
#         return {"error": f"XML parse error: {e}"}

#     # filename
#     fn = root.findtext("filename")
#     # size
#     size = root.find("size")
#     if size is not None:
#         try:
#             width = int(size.findtext("width") or 0)
#             height = int(size.findtext("height") or 0)
#             depth = int(size.findtext("depth") or 3)
#         except:
#             width = height = depth = 0
#     else:
#         width = height = depth = 0

#     objects = []
#     for obj in root.findall("object"):
#         name = obj.findtext("name")
#         # bndbox might contain spaces/newlines; be defensive
#         bnd = obj.find("bndbox")
#         if bnd is None:
#             continue
#         try:
#             xmin = float(bnd.findtext("xmin"))
#             ymin = float(bnd.findtext("ymin"))
#             xmax = float(bnd.findtext("xmax"))
#             ymax = float(bnd.findtext("ymax"))
#         except Exception as e:
#             # try alternative tags or nested elements
#             return {"error": f"Invalid bbox coordinates in {xml_path}: {e}"}
#         objects.append({"name": name, "xmin": xmin, "ymin": ymin, "xmax": xmax, "ymax": ymax})

#     return {"filename": fn, "width": width, "height": height, "depth": depth, "objects": objects}


# def convert_and_write_yolo(img_path: Path, ann_data: dict, out_txt_path: Path, mode: str, class_map=None):
#     """
#     Convert Pascal VOC annotation (ann_data) into YOLO format and write to out_txt_path.
#     mode: 'single' => single class (chromosome -> class 0)
#           'multi24' => class map provided to map textual labels to class IDs
#     Returns: (n_objects, warnings_list)
#     """
#     warnings = []
#     n_objects = 0

#     # Try to get image width/height; prefer annotation size but if 0 use actual image file.
#     w = ann_data.get("width", 0) or 0
#     h = ann_data.get("height", 0) or 0

#     if (w == 0 or h == 0) and img_path.exists():
#         try:
#             with Image.open(img_path) as im:
#                 w, h = im.size
#         except Exception as e:
#             warnings.append(f"Could not read image {img_path}: {e}")

#     if w == 0 or h == 0:
#         warnings.append("Width/height unknown; skipping normalization")
#         # still attempt but will skip writing normalized coords
#         # We'll write nothing in that case.
#         return 0, warnings

#     lines = []
#     for obj in ann_data.get("objects", []):
#         name = (obj.get("name") or "").strip()
#         xmin = obj["xmin"]
#         ymin = obj["ymin"]
#         xmax = obj["xmax"]
#         ymax = obj["ymax"]

#         # clamp bbox inside image bounds
#         xmin = max(0.0, min(xmin, w - 1))
#         ymin = max(0.0, min(ymin, h - 1))
#         xmax = max(0.0, min(xmax, w - 1))
#         ymax = max(0.0, min(ymax, h - 1))

#         # check degenerate
#         if xmax <= xmin or ymax <= ymin:
#             warnings.append(f"Degenerate bbox for {name}: {(xmin,ymin,xmax,ymax)}")
#             continue

#         x_center = (xmin + xmax) / 2.0 / w
#         y_center = (ymin + ymax) / 2.0 / h
#         width = (xmax - xmin) / w
#         height = (ymax - ymin) / h

#         if mode == "single":
#             cls_id = 0
#         elif mode == "multi24":
#             # map textual name to id
#             if class_map is None:
#                 raise ValueError("class_map required for multi24 mode")
#             # allow things like 'chromosome_1' or '1' or 'chr1'
#             nm = name
#             # try direct mapping
#             if nm in class_map:
#                 cls_id = class_map[nm]
#             else:
#                 # try to extract digits or X/Y
#                 import re
#                 m = re.search(r'([1-9][0-9]?|X|Y)', nm)
#                 if m:
#                     token = m.group(1)
#                     if token in class_map:
#                         cls_id = class_map[token]
#                     else:
#                         warnings.append(f"Unknown class token {token} mapped to -1 for {name}")
#                         continue
#                 else:
#                     warnings.append(f"Unknown class name '{nm}' in multi24 mode; skipping")
#                     continue
#         else:
#             raise ValueError("mode must be 'single' or 'multi24'")

#         lines.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
#         n_objects += 1

#     if lines:
#         out_txt_path.parent.mkdir(parents=True, exist_ok=True)
#         with open(out_txt_path, "w") as f:
#             f.write("\n".join(lines))
#     else:
#         # write empty file to indicate no objects (YOLO expects a file even if empty for some pipelines)
#         out_txt_path.parent.mkdir(parents=True, exist_ok=True)
#         out_txt_path.write_text("")

#     return n_objects, warnings


# def main(args):
#     images_dir = Path(args.images_dir)
#     ann_dir = Path(args.ann_dir)
#     out_labels_dir = Path(args.out_labels_dir)
#     split_file = Path(args.split_file) if args.split_file else None
#     mode = args.mode

#     if mode == "multi24":
#         class_map = CLASS_NAME_TO_ID_24
#         print("Using 24-class mapping:", class_map)
#     else:
#         class_map = None

#     # load split list if provided (one filename per line, may contain extension)
#     allowed_images = None
#     if split_file and split_file.exists():
#         allowed_images = set([line.strip() for line in split_file.read_text().splitlines() if line.strip()])
#         print(f"Loaded {len(allowed_images)} entries from split file {split_file}")

#     report_rows = []
#     xml_files = sorted(list(ann_dir.glob("*.xml")))
#     print(f"Found {len(xml_files)} XML files in {ann_dir}")

#     for xml_path in xml_files:
#         ann = parse_pascal_voc_xml(xml_path)
#         if "error" in ann:
#             report_rows.append({"xml": str(xml_path), "image": None, "n_objects": 0, "warnings": ann["error"]})
#             print(f"[ERROR] {xml_path}: {ann['error']}")
#             continue

#         img_name = ann.get("filename") or (xml_path.stem + ".jpg")
#         img_path = images_dir / img_name
#         if not img_path.exists():
#             # sometimes filename contains absolute path in <path> tag - try to find local file
#             # try xml filename without path
#             alt = images_dir / xml_path.stem
#             found = False
#             for ext in [".jpg", ".jpeg", ".png", ".tif", ".tiff"]:
#                 if (images_dir / (xml_path.stem + ext)).exists():
#                     img_path = images_dir / (xml_path.stem + ext)
#                     found = True
#                     break
#             if not found:
#                 warning = f"Image not found: {img_path}"
#                 report_rows.append({"xml": str(xml_path), "image": str(img_path), "n_objects": 0, "warnings": warning})
#                 print(f"[WARN] {warning}")
#                 continue

#         # check split if provided (accept both base name and "dir/name")
#         if allowed_images is not None:
#             base = img_name
#             if base not in allowed_images and str(img_path) not in allowed_images and img_path.name not in allowed_images:
#                 # skip images not in split
#                 continue

#         out_txt_path = out_labels_dir / (img_path.stem + ".txt")
#         n_objs, warns = convert_and_write_yolo(img_path, ann, out_txt_path, mode, class_map=class_map)
#         report_rows.append({"xml": str(xml_path), "image": str(img_path), "n_objects": n_objs, "warnings": "; ".join(warns)})
#         if warns:
#             print(f"[WARN] {img_path.name}: {warns}")
#         else:
#             print(f"[OK] {img_path.name}: {n_objs} objects -> {out_txt_path}")

#     # write report CSV
#     out_report = out_labels_dir.parent / (out_labels_dir.name + "_index.csv")
#     with open(out_report, "w", newline="") as csvf:
#         writer = csv.DictWriter(csvf, fieldnames=["xml", "image", "n_objects", "warnings"])
#         writer.writeheader()
#         for r in report_rows:
#             writer.writerow(r)

#     print(f"Done. Wrote {len(report_rows)} index rows to {out_report}")
#     print("Sample files in labels dir:", list(out_labels_dir.glob("*.txt"))[:5])


# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--images_dir", required=True, help="Path to images folder")
#     parser.add_argument("--ann_dir", required=True, help="Path to annotations (xml) folder")
#     parser.add_argument("--out_labels_dir", required=True, help="Where to write YOLO .txt files")
#     parser.add_argument("--mode", choices=["single", "multi24"], default="single",
#                         help="'single' for chromosome vs background; 'multi24' for 24-class labels")
#     parser.add_argument("--split_file", help="Optional path to train.txt or test.txt to filter which images to process")
#     args = parser.parse_args()
#     main(args)


"""
convert_24_xml_to_yolo.py

Usage:
  python convert_24_xml_to_yolo.py \
    --images_dir "data/24_chromosomes_object/images" \
    --ann_dir "data/24_chromosomes_object/annotations" \
    --split_file "data/24_chromosomes_object/train.txt" \
    --out_labels_dir "data/labels_yolo/24/train"

  python convert_24_xml_to_yolo.py \
    --images_dir "data/24_chromosomes_object/images" \
    --ann_dir "data/24_chromosomes_object/annotations" \
    --split_file "data/24_chromosomes_object/test.txt" \
    --out_labels_dir "data/labels_yolo/24/test"

This script converts 24-chromosome annotations (1–22, X, Y) from Pascal VOC XML
to YOLO format text files.
"""
"""
xml_to_csv_24.py

Usage:
  python xml_to_csv_24.py --images_dir data/24_chromosomes_object/images \
                          --ann_dir data/24_chromosomes_object/annotations \
                          --out_labels_dir data/labels_yolo/24 \
                          --split_file train.txt
"""

import xml.etree.ElementTree as ET
from pathlib import Path
import argparse
import csv
from PIL import Image
from tqdm import tqdm
import re

# --- CLASS MAPPING (1–22, X, Y) ---
CLASSES = [str(i) for i in range(1, 23)] + ["X", "Y"]
CLASS_NAME_TO_ID = {name: idx for idx, name in enumerate(CLASSES)}


def parse_xml(xml_path: Path):
    """Parse Pascal VOC XML → dict with image info + objects."""
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        filename = root.findtext("filename")
        size_tag = root.find("size")
        if size_tag is not None:
            w = int(size_tag.findtext("width") or 0)
            h = int(size_tag.findtext("height") or 0)
        else:
            w = h = 0

        objects = []
        for obj in root.findall("object"):
            name = obj.findtext("name").strip()
            bbox = obj.find("bndbox")
            xmin = float(bbox.findtext("xmin"))
            ymin = float(bbox.findtext("ymin"))
            xmax = float(bbox.findtext("xmax"))
            ymax = float(bbox.findtext("ymax"))
            objects.append({"name": name, "bbox": [xmin, ymin, xmax, ymax]})
        return {"filename": filename, "width": w, "height": h, "objects": objects, "error": ""}
    except Exception as e:
        return {"filename": None, "width": 0, "height": 0, "objects": [], "error": str(e)}


def map_class_name(raw_name):
    """Normalize raw XML label → standard chromosome name (1–22, X, Y)."""
    nm = raw_name.strip().upper()
    m = re.search(r'([1-9][0-9]?|X|Y)', nm)
    if m:
        token = m.group(1)
        if token in CLASS_NAME_TO_ID:
            return CLASS_NAME_TO_ID[token]
    return None


def convert_to_yolo(obj_list, img_w, img_h):
    """Convert bbox annotations to YOLO format (normalized cx,cy,w,h)."""
    yolo_lines = []
    for obj in obj_list:
        cls_id = map_class_name(obj["name"])
        if cls_id is None:
            continue
        xmin, ymin, xmax, ymax = obj["bbox"]
        xmin = max(0, min(xmin, img_w - 1))
        ymin = max(0, min(ymin, img_h - 1))
        xmax = max(0, min(xmax, img_w - 1))
        ymax = max(0, min(ymax, img_h - 1))
        if xmax <= xmin or ymax <= ymin:
            continue
        x_center = (xmin + xmax) / 2 / img_w
        y_center = (ymin + ymax) / 2 / img_h
        width = (xmax - xmin) / img_w
        height = (ymax - ymin) / img_h
        yolo_lines.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
    return yolo_lines


def main(args):
    images_dir = Path(args.images_dir)
    ann_dir = Path(args.ann_dir)
    out_labels_dir = Path(args.out_labels_dir)
    split_file = Path(args.split_file)

    out_labels_dir.mkdir(parents=True, exist_ok=True)

    allowed = set(line.strip() for line in split_file.read_text().splitlines() if line.strip())

    xml_files = sorted(ann_dir.glob("*.xml"))
    report = []

    for xml_path in tqdm(xml_files, desc=f"Processing {split_file.name}"):
        base_name = xml_path.stem
        if base_name not in allowed:
            continue

        ann = parse_xml(xml_path)
        img_name = ann["filename"] or (base_name + ".jpg")
        img_path = images_dir / img_name

        warning = ann["error"]

        # get image size if missing
        if (ann["width"] == 0 or ann["height"] == 0) and img_path.exists():
            try:
                with Image.open(img_path) as im:
                    ann["width"], ann["height"] = im.size
            except Exception as e:
                warning += f"; Image read error: {e}"

        # convert annotations
        yolo_lines = convert_to_yolo(ann["objects"], ann["width"], ann["height"])

        # write YOLO label file
        out_path = out_labels_dir / f"{img_path.stem}.txt"
        out_path.write_text("\n".join(yolo_lines))

        # record CSV row
        report.append({
            "xml": str(xml_path).replace("/", "\\"),
            "image": str(img_path).replace("/", "\\"),
            "n_objects": len(yolo_lines),
            "warnings": warning
        })

    # summary CSV
    csv_path = out_labels_dir / "index_24.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["xml", "image", "n_objects", "warnings"])
        writer.writeheader()
        writer.writerows(report)

    print(f"✅ Done. YOLO labels written to {out_labels_dir}")
    print(f"🧾 CSV saved at {csv_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--images_dir", required=True)
    parser.add_argument("--ann_dir", required=True)
    parser.add_argument("--out_labels_dir", required=True)
    parser.add_argument("--split_file", required=True)
    args = parser.parse_args()
    main(args)
