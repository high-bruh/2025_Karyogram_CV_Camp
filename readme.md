# Chromosome Segmentation & Classification

**Inter-IIT Tech — Computer Vision Selection Camp (2025)**




 We detect chromosomes in metaphase images, crop them, and classify each chromosome into one of 24 identities (1–22, X, Y). The submission contains code, trained checkpoints, evaluation outputs and plots (per-class AUPRC / PR curves), and a reproducible notebook/workflow.



## Table of contents

1. [Problem & Motivation](#problem--motivation)
2. [Dataset](#dataset)
3. [Overall approach & pipeline](#overall-approach--pipeline)
4. [Environment & dependencies](#environment--dependencies)
5. [Data preparation](#data-preparation)
6. [Segmentation (Phase 1): details & results](#segmentation-phase-1-details--results)
7. [Classification (Phase 2): details & results](#classification-phase-2-details--results)
8. [AUPRC / PR curves & interpretation](#auprc--pr-curves--interpretation)
9. [How to reproduce (commands & scripts)](#how-to-reproduce-commands--scripts)
10. [Deliverables (what to upload)](#deliverables-what-to-upload)
11. [Limitations, observations & next steps](#limitations-observations--next-steps)
12. [Acknowledgements & references](#acknowledgements--references)

---

## Problem & Motivation

Karyotyping is an essential cytogenetics task: technicians identify and pair 23 chromosome pairs from metaphase images. Manual workflows are labour-intensive. This project automates two core steps:

1. **Segment** worm-like chromosome structures from metaphase images (separate from blobs / nuclei).
2. **Classify** the extracted chromosomes into the 24 identity classes: chromosomes 1–22, X, Y.

The goal is practical: build a reproducible pipeline and evaluate classifier performance using AUPRC (area under PR curve) per class and mean AUPRC.

---

## Dataset

* Source: Tseng et al. (2023) collection (dataset used in the camp).
* Two annotation sets provided:

  * `24_chromosomes_object` — **5000** images (each image contains per-chromosome labeled annotations for classes 1–22, X, Y). These are used for training the 24-way classifier.
  * `single_chromosomes_object` — **2000** images (binary annotations: chromosome vs background). These were used to train the segmentation/detector model.
* Image format: JPG (mixed resolutions).
* Train/test split: **25% test / 75% train** (applied to both datasets following provided `train.txt` / `test.txt` lists).

> Note: image sizes vary — all training and inference use resizing (YOLO models take fixed `imgsz` during training/inference).

---

## Overall approach & pipeline

The pipeline has two main phases:

1. **Segmentation / Detection** (Phase 1)

   * Train a YOLOv8 detection model to detect chromosome blobs (single class: chromosome vs background).
   * Output: bounding boxes for each chromosome in a metaphase image.

2. **Classification** (Phase 2)

   * Crop detected chromosomes (or use annotated single-chromosome dataset crops) and form a dataset organized by class folders (1..22, X, Y).
   * Train a YOLOv8 classification model (classification head) to predict among 24 classes.
   * Evaluate on held-out test set and compute per-class AUPRC and mean AUPRC. Also save PR curves and a bar chart.

A small orchestration step glues these two phases when needed: run detection → crop → classify.

---

## Environment & dependencies

This project used **Windows** and Python. Key packages used (install with `pip`):

* `python 3.12` 
* `torch`, `torchvision` (PyTorch)
* `ultralytics` (YOLOv8)
* `pillow` (PIL)
* `opencv-python` (cv2)
* `numpy`, `pandas`
* `scikit-learn` (metrics)
* `matplotlib` (plots)
* `tqdm` (progress bars)

---

## Data preparation

1. **Parse Pascal VOC XMLs**: custom `xml2data.py` / `xml24.py` scripts to convert XMLs into YOLO `.txt` label files. For the 24-class dataset we mapped textual labels to integers `['1','2',...,'22','X','Y']`.

2. **Index CSV**: generated a CSV with rows of the form:

   ```
   xml,image,n_objects,warnings
   data/single_chromosomes_object/annotations/103064.xml,data/single_chromosomes_object/images/103064.jpg,46,
   ...
   ```

   — this helps sanity check how many objects per image and whether images exist.

3. **Make YOLO dataset layout**: created `dataset/` and subfolders:

   ```
   data_24/
     images/
       train/
       val/
       test/
     labels/
       train/
       val/
       test/
   ```

   using `train.txt` / `test.txt` to filter.

4. **Flattening for classification predict**: when running `yolo classify predict`, we flattened test images into `data_24/test_flat/` (all images in one folder) for inference.

---

## Segmentation (Phase 1) — details & results

**Model & train config**

* Model: `yolov8n` (YOLOv8 tiny backbone detection)
* Task: `detect`
* Training config (used / saved as `args.yaml`):

  ```
  model: yolov8n.pt
  data: dataset.yaml
  epochs: 50
  batch: 2
  imgsz: 320
  device: 0
  amp: true
  lr0: 0.01
  optimizer: auto
  augment: false
  ...
  single_cls: false
  nc: 1  # one class (chromosome)
  ```
* Workers: 8, deterministic seed set to 0.

**Training details**

* 50 epochs, batch size 2, image size 320.
* Mixed precision (`amp=True`) enabled.
* Data augmentations: minimal (`fliplr=0.5` set in args; auto augment/randaugment present but `augment: false` per args).

**Training logs / metrics**
A `results.csv` (detector) was saved; the last lines of the epoch summary are shown below (excerpted):

```
epoch, time, train/box_loss, train/cls_loss, train/dfl_loss, metrics/precision(B), metrics/recall(B), metrics/mAP50(B), metrics/mAP50-95(B), val/box_loss, val/cls_loss, val/dfl_loss, lr/pg0
...
50, 2903.44, 1.12366, 0.55643, 0.92071, 0.94324, 0.92647, 0.96131, 0.67263, 1.04338, 0.52016, 0.88879, 5.96e-05
```

Key observations:

* Precision and recall on validation stabilized at **high values (~0.92–0.94)** by the final epochs (see `metrics/precision(B)` and `metrics/recall(B)` columns in `results.csv`).
* mAP50 reached ~**0.96** near the end — indicating the detector is reliably localizing chromosome objects.

**Saved artifacts**

* Detector run directory:
  `runs/detect/train7/` — contains `weights/best.pt`, `weights/last.pt`, `results.png`, and `results.csv`.
* Example images & overlays: placeholder paths in the report (replace with your real sample images, e.g., `runs/detect/train7/predictions/sample1.jpg`).

---

## Classification (Phase 2) — details & results

**Model & train config**

* Model: `yolov8n-cls.pt` (YOLOv8 classification head; pretrained)
* Task: `classify`
* Training config (used / saved as `args.yaml`) includes:

  ```
  model: yolov8n-cls.pt
  data: data_24
  epochs: 50
  batch: 2
  imgsz: 224
  device: 0
  amp: true
  lr0: 0.01
  optimizer: auto
  ...
  names: ['1','2',...,'22','X','Y']
  ```

**Data**

* `data_24` has 5000 images (24-class set). Split: 75% train / 25% test.
* Test images were flattened to `data_24/test_flat/` for prediction step.

**Training logs / metrics**
`results.csv` (classification) epoch snippet (columns: epoch, time, train/loss, metrics/accuracy_top1, metrics/accuracy_top5, val/loss, lr):

```
1,2489.04,2.37585,0.39937,0.78549,2.07012,...
2,4496.31,1.23368,0.52233,0.85669,1.76991,...
...
32,72333.1,0.33292,0.79017,0.9241,1.85159,...
```

Observations:

* Top-1 accuracy rose from ~0.40 → ~0.79 over 32 epochs (training continued to 50 epochs).
* Top-5 accuracy reached ~0.92+.
* Train loss reduced consistently, indicating good learning dynamics.

**Evaluation: AUPRC (main metric)**

Per-class AUPRC computed on the test set (these are the final AUPRC scores you provided):

```
1:  0.8142
2:  0.8554
3:  0.8874
4:  0.8366
5:  0.8315
6:  0.8645
7:  0.8989
8:  0.8245
9:  0.8721
10: 0.8674
11: 0.9025
12: 0.9068
13: 0.8284
14: 0.8725
15: 0.7755
16: 0.8663
17: 0.8107
18: 0.8385
19: 0.8223
20: 0.8452
21: 0.9188
22: 0.6483
X:  0.8568
Y:  0.4960
```

* **Mean AUPRC (macro average): 0.8309**

Key interpretations:

* Most chromosome classes achieve **AUPRC between ~0.82 and 0.92**, which is encouraging for a 24-way fine-grained visual classification task.
* **Class 21 (AUPRC 0.9188)** and classes 11/12 (>0.90) are particularly well recognized.
* **Class 22 (0.6483)** and **Y (0.4960)** are notably lower — possible causes include fewer samples, higher intra-class variance, or confusion with visually similar classes.
* The **Y chromosome** often has low representation or ambiguous morphology in some karyotype images; this likely contributes to the poor AUPRC for `Y`.

**Artifacts saved**

* Classification run: `runs/classify/train2/weights/best.pt` and `last.pt`.
* Predictions saved under: `runs/classify/predict/labels/*.txt` (per-image label/probability files).
* PR curves: `plots/PR_curve_<class>.png` (one per class).
* Bar chart of AUPRC: `plots/AUPRC_bar_chart.png`.

---

## AUPRC / PR curves — what we plotted

For each class `c`:

1. Compute binary true labels `y_true_c` (1 if image belongs to class `c`, else 0).
2. Use predicted probability (or assigned 1.0 if only label was present) for class `c` as the score `y_score_c`.
3. Compute Precision–Recall curve: `(precision, recall, thresholds)` via `sklearn.metrics.precision_recall_curve`.
4. Compute AUPRC via `auc(recall, precision)` (or `average_precision_score`).

Saved plots:

* `plots/PR_curve_<class>.png` — per class curve with AUPRC in legend.
* `plots/AUPRC_bar_chart.png` — bar chart with per class AUPRC and mean reported.

**Interpretation tips (to include in report):**

* PR curve shape indicates how precision trades off with recall for that class. A steep drop means the model struggles to achieve both high recall and precision simultaneously.
* For classes with low AUPRC (e.g., `Y`), the PR curve is near baseline (horizontal), indicating poor separation.

---

## How to reproduce (commands & scripts)

> **Assumption**: your repository root is `2025_Karyogram_CV_Camp/`. Replace paths with your actual paths if different.

### 1. Environment

```bash
python -m venv venv
source venv/bin/activate       # Linux / macOS
venv\Scripts\activate          # Windows PowerShell/CMD
pip install -r requirements.txt
```

`requirements.txt` (example to include):

```
torch>=2.0
torchvision
ultralytics
opencv-python
pillow
numpy
pandas
scikit-learn
matplotlib
tqdm
```

### 2. Convert XML → YOLO labels (single / 24)

```bash
python xml2data.py \
  --images_dir data/single_chromosomes_object/images \
  --ann_dir   data/single_chromosomes_object/annotations \
  --out_labels_dir data/labels_yolo/single \
  --mode single \
  --split_file train.txt

python xml24.py \
  --images_dir data/24_chromosomes_object/images \
  --ann_dir   data/24_chromosomes_object/annotations \
  --out_labels_dir data/labels_yolo/24 \
  --split_file train.txt
```

### 3. Prepare dataset for YOLO (make `dataset.yaml`)

`dataset.yaml` (example):

```yaml
train: data_24/images/train
val:   data_24/images/val
test:  data_24/images/test

nc: 24
names: ['1','2','3','4','5','6','7','8','9','10','11','12','13','14','15','16','17','18','19','20','21','22','X','Y']
```

### 4. Train detector (segmentation/detection)

```bash
yolo detect train data=dataset.yaml model=yolov8n.pt epochs=50 imgsz=320 batch=2 device=0 name=train7
```

### 5. Run detection & save crops (optional)

```bash
yolo detect predict model=runs/detect/train7/weights/best.pt source=data/single_chromosomes_object/images/ save_crop=True save=True
# crops will appear under runs/detect/predict/crops/
```

### 6. Prepare classification folder (organize crops into class folders)

A script organizes crops into:

```
data_24/
  train/  (24 folders)
  val/
  test/
```

### 7. Train classifier (YOLO classify)

```bash
yolo classify train data=data_24 model=yolov8n-cls.pt epochs=50 imgsz=224 batch=2 device=0 name=train2
```

### 8. Predict on test set & save labels

Flatten `data_24/test` into `data_24/test_flat` and run:

```bash
yolo classify predict model=runs/classify/train2/weights/best.pt source=data_24/test_flat save_txt=True
```

Predicted label files are in `runs/classify/predict/labels/*.txt`.

### 9. Compute AUPRC & PR curves

Run the compute script (provided):

```bash
python compute_auprc.py 
```

This will:

* Build a DataFrame of predictions vs ground truth,
* Compute per-class precision/recall and AUPRC,
* Plot & save PR curves `plots/PR_curve_<class>.png` and `plots/AUPRC_bar_chart.png`,
* Save `auprc_results.csv` with per class AUPRC and mean.

---



## Limitations, observations & suggested next steps

**Limitations observed**

* **Class imbalance / low sample classes:** `Y` (AUPRC 0.496) and class `22` (0.648) are underperforming. This can be due to low sample counts or visual ambiguity.
* **Small batch size** (2) imposed by GPU memory limits may have slowed convergence / stability early on.
* **No heavy augmentation** was used during final runs; this may reduce generalization on rare classes.

**Potential improvements / next steps**

1. **Data augmentation & class-aware sampling**

   * Use stronger augmentation (randaugment, mixup), and oversample rare classes or use class-balanced sampling.
2. **Hard negative mining / curriculum**

   * Add hard example mining to reduce false positives between visually similar chromosomes.
3. **Ensemble & multi-view**

   * Combine ResNet style classifier with YOLO classifier outputs or build an ensemble of architectures (EfficientNet + ResNet + YOLO-cls).
4. **Use longer training and larger model**

   * Try `yolov8s-cls` or `resnet50` classifier backbone with longer epochs if GPU allows.
5. **Feature visualization**

   * Use Grad-CAM or feature projection (t-SNE) to inspect what the model uses for distinguishing classes.
6. **Post-processing**

   * Use pairwise constraints (there should be two of each autosome) and sex chromosome rules to correct predictions on per-patient level.

---

## Short analysis of results (high-level)

* The pipeline is functional end-to-end: detector accurately finds chromosomes; classifier achieves **mean AUPRC ≈ 0.8309** across 24 classes — a respectable baseline for such a fine-grained biological task.
* Several classes show strong performance (>0.90 AUPRC), demonstrating that banding and morphology are learnable with the given data and models.
* The weakest results (class 22, Y) indicate targeted attention is needed — collect more examples, augment the data, or adjust model capacity.

---

## Acknowledgements & references

* Dataset & annotation: Tseng et al. (2023). (Provide full citation & link in final README and report.)

  * PMC link: [https://pmc.ncbi.nlm.nih.gov/articles/PMC9950090/](https://pmc.ncbi.nlm.nih.gov/articles/PMC9950090/)
* Course / event: Inter-IIT Tech — Computer Vision Selection Camp 2025.
* Code & models: Ultralytics YOLOv8 library and PyTorch ecosystem.

---

## Appendix — Useful code snippets & pointers

### Parsing XML → YOLO (example)

```bash
python xml24.py \
  --images_dir data/24_chromosomes_object/images \
  --ann_dir   data/24_chromosomes_object/annotations \
  --out_labels_dir data/labels_yolo/24 \
  --split_file train.txt
```

### Train detect

```bash
yolo detect train data=dataset.yaml model=yolov8n.pt epochs=50 imgsz=320 batch=2 device=0 name=train7
```

### Train classify

```bash
yolo classify train data=data_24 model=yolov8n-cls.pt epochs=50 imgsz=224 batch=2 device=0 name=train2
```

### Compute PR & AUPRC (example invocation)

```bash
python compute_auprc.py \
```




