# Stress-Testing of Convolutional Neural Networks — CIFAR-10

A complete pipeline for training ResNet-18 on CIFAR-10 from scratch, analysing high-confidence failure cases, applying three explainability techniques (Grad-CAM, Grad-CAM++, Saliency Maps), and evaluating a single constrained improvement (Dropout).

---

## Group Information

| Member | Roll Number | Email |
|--------|-------------|-------|
| Nilesh Mishra | p25cs0006 | p25cs0006@iitj.ac.in |
| Anik De | p25cs0001 | p25cs0001@iitj.ac.in |
| Juhi Chaudhary | p25cs0005 | p25cs0005@iitj.ac.in |

---

## Key Results

| Metric | Baseline | +Dropout (p=0.3) |
|--------|----------|-----------------|
| Test Accuracy | **94.22%** | 93.50% |
| Train Accuracy | 99.83% | 99.78% |
| Train-Test Gap | 5.61% | 6.28% |
| Random Seed | 42 | 42 |

**High-Confidence Failures Identified:**

| # | Ground Truth | Predicted | Confidence |
|---|-------------|-----------|------------|
| 0 | bird | frog | **98.2%** |
| 1 | dog | cat | **99.6%** |
| 2 | ship | airplane | **89.5%** |

---

## Project Structure

```
.
├── main.py                     # Entry point — runs all 6 steps in order
├── model.py                    # ResNet-18 (baseline + dropout variant)
├── train.py                    # Training and evaluation engine (model-agnostic)
├── data.py                     # CIFAR-10 data loading, augmentation, denormalization
├── utils.py                    # Progress bar and time formatting helpers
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
│   │   ├── failure_0_annotated.png   ← GT=bird / Pred=frog / 98.2%
│   │   ├── failure_1_img.png
│   │   ├── failure_1_annotated.png   ← GT=dog / Pred=cat / 99.6%
│   │   ├── failure_2_img.png
│   │   └── failure_2_annotated.png   ← GT=ship / Pred=airplane / 89.5%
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
> No external XAI library (e.g. `grad-cam`, `captum`) is needed.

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

### Resume from existing checkpoint

```bash
python main.py --resume
```

---

## Pipeline — Step by Step

### Step 1 — Train Baseline ResNet-18

Trains ResNet-18 from scratch on the **official CIFAR-10 train set (50,000 images)**.
Official test set (10,000 images) used for evaluation only — no validation split.

```
Optimizer  : SGD  |  momentum=0.9  |  weight_decay=5e-4
LR schedule: CosineAnnealingLR (T_max=50)
Epochs     : 50 (assignment maximum)
Seed       : 42
Checkpoint : checkpoint/ckpt_baseline.pth
```

### Step 2 — Evaluate Baseline

Evaluates on official 10,000-image test set.
Saves precision / recall / F1 per class to `results/evaluation.txt`.

**Achieved: 94.22% test accuracy**

### Step 3 — Failure Case Discovery

Finds predictions that are **wrong AND confidence > 85%**.
Three failures saved with annotated labels and confidence scores.
Also generates confusion matrix and per-class accuracy bar chart.

### Step 4 — Explainability Analysis

Three techniques applied to every failure case. Target layer: `layer4.1.conv2`
(last Conv2d in ResNet-18, auto-detected).

| Technique | Mechanism |
|-----------|-----------|
| **Grad-CAM** | Global-avg-pooled gradients weight activation maps |
| **Grad-CAM++** | Second-order gradients — finer localisation |
| **Saliency Map** | `|∂score/∂pixel|` in input space |

Per failure, saves:
- `failure_X_gradcam.png` — Grad-CAM heatmap
- `failure_X_gradcampp.png` — Grad-CAM++ heatmap
- `failure_X_saliency.png` — pixel saliency
- `failure_X_comparison_panel.png` — 4-column side-by-side **(best for report)**
- `all_failures_summary.png` — all 3 cases in one figure

Same analysis repeated on the improved model → `results/explainability_improved/`

### Step 5 — Constrained Improvement

**Single modification only:** `nn.Dropout(p=0.3)` before the final linear layer.

No other changes to architecture, optimizer, or schedule.
Improved model retrained from scratch with same seed = 42.

**Result: 93.50% test accuracy (−0.72%)**

### Step 6 — Compare Baseline vs Improved

Full per-class breakdown printed and saved to `results/constraint_comparison.txt`.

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

### Constrained Improvement — Dropout Location

```python
# ResNet.forward() — active only when use_dropout=True
out = F.avg_pool2d(out, 4)
out = out.view(out.size(0), -1)
out = self.dropout(out)    # nn.Dropout(p=0.3) — SINGLE MODIFICATION
out = self.linear(out)
```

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