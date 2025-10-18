import cv2
from pathlib import Path

img_dir = Path("data/single_chromosomes_object/images")
label_dir = Path("data/labels_yolo/single")
out_dir = Path("data/vis_samples")
out_dir.mkdir(exist_ok=True)

for txt_file in list(label_dir.glob("*.txt"))[:5]:  # visualize first 5
    print("Processing:", txt_file)
    img_path = img_dir / (txt_file.stem + ".jpg")
    if not img_path.exists():
        continue

    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]
    with open(txt_file) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls, x, y, bw, bh = map(float, parts)
            x1 = int((x - bw / 2) * w)
            y1 = int((y - bh / 2) * h)
            x2 = int((x + bw / 2) * w)
            y2 = int((y + bh / 2) * h)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.imwrite(str(out_dir / f"{txt_file.stem}_boxed.jpg"), img)
print("Saved visualization images to:", out_dir)
