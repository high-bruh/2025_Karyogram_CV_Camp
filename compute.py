
import os
import glob
import pandas as pd
from sklearn.metrics import precision_recall_curve, auc
import matplotlib.pyplot as plt
from tqdm import tqdm  # ✅ Progress bar

# --- PATHS ---
pred_dir = "runs/classify/predict/labels"
test_root = "data_24/test"

# --- Step 1: Load all predictions ---
data = []
txt_files = glob.glob(os.path.join(pred_dir, "*.txt"))

print(f"🔍 Found {len(txt_files)} prediction files. Reading...")

for txt_path in tqdm(txt_files, desc="Processing predictions", unit="file"):
    img_name = os.path.basename(txt_path).replace(".txt", "")
    preds = []
    with open(txt_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            try:
                conf = float(parts[0])
                cls = parts[1]
                preds.append((conf, cls))
            except ValueError:
                # skip lines with invalid format
                continue

    if preds:
        # pick line with max confidence
        best_conf, best_cls = max(preds, key=lambda x: x[0])
        data.append({"image": img_name, "pred_class": best_cls, "conf": best_conf})

df = pd.DataFrame(data)

# --- Step 2: Find true labels ---
print("🧩 Matching predictions with ground truth...")
true_labels = {}
for cls_folder in tqdm(os.listdir(test_root), desc="Scanning test folders", unit="folder"):
    folder_path = os.path.join(test_root, cls_folder)
    if not os.path.isdir(folder_path):
        continue
    for img in os.listdir(folder_path):
        name, _ = os.path.splitext(img)
        true_labels[name] = cls_folder

df["true_class"] = df["image"].map(true_labels)

# --- Step 3: One-hot encode & compute AUPRC ---
y_true = pd.get_dummies(df["true_class"])
y_pred = pd.get_dummies(df["pred_class"])
y_pred = y_pred.reindex(columns=y_true.columns, fill_value=0)

# --- Step 4: Compute AUPRC ---
print("📊 Computing AUPRC scores...")
auprc_scores = {}
for c in tqdm(y_true.columns, desc="Calculating AUPRC per class"):
    precision, recall, _ = precision_recall_curve(y_true[c], y_pred[c])
    auprc = auc(recall, precision)
    auprc_scores[c] = auprc

# --- Step 5: Display results ---
print("\n🔍 AUPRC per class:")
for k, v in auprc_scores.items():
    print(f"{k}: {v:.4f}")

print(f"\n🌟 Mean AUPRC: {sum(auprc_scores.values()) / len(auprc_scores):.4f}")

# --- Step 6: Plot ---
plt.bar(auprc_scores.keys(), auprc_scores.values())
plt.title("AUPRC per Class")
plt.xticks(rotation=45)
plt.ylabel("AUPRC")
plt.tight_layout()
plt.show()
