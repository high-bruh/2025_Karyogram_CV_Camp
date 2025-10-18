import torch
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve
from ultralytics import YOLO
from tqdm import tqdm
import matplotlib.pyplot as plt

# ---- CONFIG ----
model_path = "runs/classify/train2/weights/best.pt"   # change path if needed
data_dir = "data_24/test"  # path to your test folder (24 class folders)
device = "cuda" if torch.cuda.is_available() else "cpu"

# ---- LOAD MODEL ----
model = YOLO(model_path)
model.to(device)
model.model.eval()

# ---- GET CLASSES ----
class_names = list(model.names.values())
n_classes = len(class_names)
print(f"Found {n_classes} classes: {class_names}")

# ---- COLLECT PREDICTIONS ----
all_labels = []
all_probs = []

# model.predict returns class probabilities for each image
for result in tqdm(model.predict(source=data_dir, stream=True, device=device, verbose=False)):
    probs = result.probs.data.cpu().numpy()
    label = int(result.names_inv[result.names[result.probs.top1]])  # ground truth folder name is class index
    all_probs.append(probs)
    all_labels.append(label)

# convert to numpy arrays
y_true = np.array(all_labels)
y_score = np.vstack(all_probs)

# ---- Compute macro-average auPRC ----
auprcs = []
for i in range(n_classes):
    y_true_bin = (y_true == i).astype(int)
    ap = average_precision_score(y_true_bin, y_score[:, i])
    auprcs.append(ap)

mean_auprc = np.nanmean(auprcs)
print("\nPer-class AUPRC:")
for c, ap in zip(class_names, auprcs):
    print(f"{c}: {ap:.4f}")
print(f"\n⭐ Mean (macro) AUPRC: {mean_auprc:.4f}")

# ---- Optional: Plot PR curve for one class ----
i = 0  # choose a class index to visualize
precision, recall, _ = precision_recall_curve((y_true == i).astype(int), y_score[:, i])
plt.plot(recall, precision, label=f"{class_names[i]} (AUPRC={auprcs[i]:.3f})")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.legend()
plt.grid()
plt.show()
