# Stress-Testing of Convolutional Neural Networks - CIFAR-10

A complete pipeline for training ResNet-18 on CIFAR-10 from scratch, analysing high-confidence failure cases, applying three explainability techniques (Grad-CAM, Grad-CAM++, Saliency Maps), and evaluating a single constrained improvement (Label Smoothing).

---

## Group Information

| Member | Roll Number | Email |
|--------|-------------|-------|
| Nilesh Mishra | p25cs0006 | p25cs0006@iitj.ac.in |
| Anik De | p25cs0001 | p25cs0001@iitj.ac.in |
| Juhi Chaudhary | p25cs0005 | p25cs0005@iitj.ac.in |

---

## Key Results

| Metric | Baseline | +Label Smoothing (ε=0.1) | Change |
|--------|----------|--------------------------|--------|
| Best Test Accuracy | **93.62%** | **94.35%** | **+0.73%** |
| Final Test Accuracy | 93.56% | 94.28% | +0.72% |
| Train Accuracy | 99.87% | 99.87% | — |
| Random Seed | 42 | 42 | — |

**High-Confidence Failures Identified (Baseline):**

| # | Ground Truth | Predicted | Confidence |
|---|-------------|-----------|------------|
| 0 | deer | dog | **94.1%** |
| 1 | cat | dog | **92.8%** |
| 2 | bird | dog | **95.9%** |

**Per-Class Improvement (Label Smoothing):**

| Class | Baseline | Improved | Change |
|-------|----------|----------|--------|
| plane | 94.40% | 95.70% | **+1.30%** |
| car | 96.90% | 98.50% | **+1.60%** |
| bird | 91.60% | 91.60% | 0.00% |
| cat | 87.20% | 87.20% | 0.00% |
| deer | 95.40% | 95.40% | 0.00% |
| dog | 89.00% | 91.30% | **+2.30%** |
| frog | 95.80% | 95.90% | +0.10% |
| horse | 94.60% | 94.80% | +0.20% |
| ship | 96.00% | 97.10% | **+1.10%** |
| truck | 94.70% | 95.30% | +0.60% |

---

## Project Structure

```
.
├── main.py                     # Entry point — runs all 6 steps in order
├── model.py                    # ResNet-18 architecture definition
├── train.py                    # Training engine (use_label_smoothing flag)
├── data.py                     # CIFAR-10 data loading, augmentation
├── utils.py                    # Progress bar helpers
├── failure_analysis.py         # Confusion matrix, per-class accuracy, failure mining
├── explainability_analysis.py  # Grad-CAM, Grad-CAM++, Saliency Map (all custom)
├── constraint.py               # Baseline vs. improved model comparison
├── visualization.py            # Loss/accuracy curve plotting
├── README.md
│
├── results/
│   ├── loss_curve.png
│   ├── accuracy_curve.png
│   ├── combined_curves.png
│   ├── training_metrics.txt
│   ├── evaluation.txt
│   ├── confusion_matrix.png
│   ├── per_class_accuracy.png
│   ├── per_class_accuracy.txt
│   ├── constraint_comparison.txt
│   ├── failures/
│   │   ├── failure_0_img.png
│   │   ├── failure_0_annotated.png   ← GT=deer / Pred=dog / 94.1%
│   │   ├── failure_1_img.png
│   │   ├── failure_1_annotated.png   ← GT=cat  / Pred=dog / 92.8%
│   │   ├── failure_2_img.png
│   │   └── failure_2_annotated.png   ← GT=bird / Pred=dog / 95.9%
│   ├── explainability/               ← baseline model XAI
│   │   ├── failure_X_gradcam.png
│   │   ├── failure_X_gradcampp.png
│   │   ├── failure_X_saliency.png
│   │   ├── failure_X_comparison_panel.png
│   │   ├── all_failures_summary.png
│   │   └── explainability_report.txt
│   ├── explainability_improved/      ← improved model, same failures
│   └── improved/
│       ├── loss_curve.png
│       ├── accuracy_curve.png
│       └── training_metrics.txt
│
└── checkpoint/
    ├── ckpt_baseline.pth
    └── ckpt_improved.pth
```

---

## Requirements

Python 3.8+ required. Install dependencies:

```bash
pip install torch torchvision numpy matplotlib seaborn scikit-learn scipy
```

> **Note:** All explainability methods (Grad-CAM, Grad-CAM++, Saliency Maps)
> are implemented **from scratch** in `explainability_analysis.py`.
> No external XAI library is needed.

---

## Reproduce All Results

### One command — full pipeline

```bash
python main.py --model resnet18 --lr 0.1
```

Runs all 6 steps and saves every output to `results/` and `checkpoint/`.

### Optional flags

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | `resnet18` | Architecture: `resnet18` / `resnet34` / `lenet` |
| `--lr` | `0.1` | Initial learning rate |
| `--resume` | off | Resume baseline from `checkpoint/ckpt_baseline.pth` |

---

## Pipeline — Step by Step

### Step 1 — Train Baseline ResNet-18

Trains ResNet-18 from scratch on the **official CIFAR-10 train set (50,000 images)**.
Standard `CrossEntropyLoss` — no label smoothing, no dropout.

```
Optimizer  : SGD  |  momentum=0.9  |  weight_decay=5e-4
LR schedule: CosineAnnealingLR (T_max=50)
Epochs     : 50 (assignment maximum)
Loss       : CrossEntropyLoss (standard)
Seed       : 42
Checkpoint : checkpoint/ckpt_baseline.pth
```

**Result: 93.62% best test accuracy**

### Step 2 — Evaluate Baseline

Evaluates on official 10,000-image test set.
Saves overall accuracy + per-class precision / recall / F1 to `results/evaluation.txt`.

### Step 3 — Failure Case Discovery

Finds predictions that are **wrong AND softmax confidence > 85%**.

**Three failures found:**

| # | GT | Predicted | Confidence | Pattern |
|---|----|-----------|------------|---------|
| 0 | deer | dog | 94.1% | Quadruped body confusion |
| 1 | cat | dog | 92.8% | Fur texture shortcut |
| 2 | bird | dog | 95.9% | Dog template dominance |

Notable pattern: all three failures predicted **dog** — the model has an overconfident "dog template" that fires on similar quadrupeds and textured animals.

### Step 4 — Explainability Analysis

Three techniques applied to every failure case. Target layer: `layer4.1.conv2` (auto-detected).

| Technique | Mechanism |
|-----------|-----------|
| **Grad-CAM** | Global-avg-pooled gradients weight activation maps |
| **Grad-CAM++** | Second-order gradients — finer localisation |
| **Saliency Map** | `\|∂score/∂pixel\|` in input space |

Per failure, saves:
- `failure_X_gradcam.png`
- `failure_X_gradcampp.png`
- `failure_X_saliency.png`
- `failure_X_comparison_panel.png` ← **4-column panel (best for report)**
- `all_failures_summary.png` ← all 3 cases in one figure

Same analysis repeated on improved model → `results/explainability_improved/`

### Step 5 — Constrained Improvement

**Single modification only:** `CrossEntropyLoss(label_smoothing=0.1)`

Label smoothing replaces hard one-hot targets with soft targets:
- Correct class target: `1 − ε = 0.9`
- Each wrong class target: `ε / (K−1) ≈ 0.011`

This prevents the model from becoming overconfident on training samples,
directly addressing the high-confidence failure pattern observed in Step 3.

```python
# train.py — ONLY this line changes between baseline and improved
# Baseline:
self.criterion = nn.CrossEntropyLoss()

# Improved (single modification):
self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
```

No changes to architecture, optimizer, learning rate, or epochs.
Improved model retrained from scratch with same seed = 42.

**Result: 94.35% best test accuracy (+0.73% vs baseline)**

### Step 6 — Compare Baseline vs Improved

Full per-class breakdown saved to `results/constraint_comparison.txt`.

---

## Model Details

### ResNet-18 — CIFAR-10 Adaptations

| Change from standard ResNet-18 | Reason |
|--------------------------------|--------|
| Initial conv: 3×3, stride=1 (not 7×7, stride=2) | Preserve spatial info for 32×32 input |
| No initial MaxPool | Avoid excessive downsampling |
| Global Average Pooling before classifier | Implicit regularisation |
| BatchNorm after every conv | Training stability |

**Parameters: ~11.17M**

### Constrained Improvement — Label Smoothing

```python
# In train.py CIFAR10Engine.__init__()
if use_label_smoothing:
    self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)  # improved
else:
    self.criterion = nn.CrossEntropyLoss()                     # baseline
```

Label smoothing is applied **only at the loss level** — no changes to model architecture,
optimizer, learning rate schedule, or number of epochs.

---

## Dataset Details

| Property | Value |
|----------|-------|
| Dataset | CIFAR-10 |
| Train split | 50,000 (official — full set used) |
| Test split | 10,000 (official) |
| Validation split | None — not used |
| Classes | 10 |
| Image size | 32×32 RGB |
| Train augmentation | RandomCrop(32, pad=4), RandomHorizontalFlip |
| Normalization mean | (0.4914, 0.4822, 0.4465) |
| Normalization std | (0.2023, 0.1994, 0.2010) |

> No external data, no pretrained weights — per assignment rules.

---

## Reproducibility

- Seed `42` applied to `torch.manual_seed`, `numpy.random.seed`, `torch.cuda.manual_seed_all`
- `torch.backends.cudnn.deterministic = True` enabled
- Improved model seed reset to `42` before retraining (fair comparison)
- Expected runtime: ~25 min per model on a single GPU

---

## Troubleshooting

**DataLoader worker warning**
```
UserWarning: This DataLoader will create 2 worker processes...
```
Not an error. To suppress: change `num_workers=2` → `num_workers=1` in `data.py`.

**CUDA out of memory**
Reduce batch size in `data.py`:
```python
self.batch_size_train = 64    # default: 128
```

**No high-confidence failures found**
Lower the threshold in `failure_analysis.py`:
```python
run_failure_analysis(..., confidence_threshold=0.70)
```
