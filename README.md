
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

## Performance Metrics (Test Set)

| Metric | Baseline Model | Improved Model (+Dropout) |
| :--- | :---: | :---: |
| **Test Accuracy** | *~86%* | *~89%* |
| **Early Stopping Epoch** | *e.g., 32* | *e.g., 35* |
| **Trainable Params** | 11,173,962 | 11,173,962 |
| **Training Time** | ~25 mins | ~25 mins |

---

## Project Structure

```
.
├── main.py                     # Entry point — runs all 6 steps in order
├── model.py                    # ResNet-18 (baseline + dropout variant)
├── train.py                    # Training and evaluation engine (model-agnostic)
├── data.py                     # CIFAR-10 data loading, augmentation (SeedWorker determinism)
├── utils.py                    # Progress bar and EarlyStopping logic
├── failure_analysis.py         # Confusion matrix, per-class accuracy, failure mining
├── explainability_analysis.py  # Grad-CAM, Grad-CAM++, Saliency Map (all custom)
├── constraint.py               # Baseline vs. improved model comparison
├── inspect_model.py            # Utility to inspect model architecture & params
├── visualization.py            # Loss/accuracy curve plotting
├── README.md
│
├── results/
│   ├── loss_curve.png
│   ├── accuracy_curve.png
│   ├── evaluation.txt
│   ├── confusion_matrix.png
│   ├── per_class_accuracy.png
│   ├── constraint_comparison.txt
│   ├── failures/               ← failure case images
│   ├── explainability/         ← baseline model XAI
│   └── explainability_improved/← improved model XAI
│
└── checkpoint/
    ├── ckpt_baseline.pth
    ├── ckpt_baseline_early.pth
    ├── ckpt_improved.pth
    └── ckpt_improved_early.pth
```

---

## Requirements

Python 3.8+ required. Install dependencies:

```bash
pip install torch torchvision numpy matplotlib seaborn scikit-learn scipy
```

---

## Reproduce All Results

### One command — full pipeline

```bash
python main.py --model resnet18 --lr 0.0001
```

Runs all 6 steps and saves every output to `results/` and `checkpoint/`.

### Optional flags

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | `resnet18` | Architecture: `resnet18` / `resnet34` / `lenet` |
| `--lr` | `0.0001` | Initial learning rate (Adam) |
| `--resume` | off | Resume baseline from `checkpoint/ckpt_baseline.pth` |

---

## Pipeline — Step by Step

### Step 1 — Train Baseline ResNet-18

Trains ResNet-18 from scratch on a **90/10 split** of the official CIFAR-10 training set (45k Train / 5k Validation).

*   **Optimizer**: Adam
*   **Learning Rate**: 0.0001 (cosine annealing schedule)
*   **Epochs**: 50 (max)
*   **Early Stopping**: P=5. Monitors validation loss.
*   **Checkpoint**: Best validation model saved to `checkpoint/ckpt_baseline_early.pth`.

### Step 2 — Evaluate Baseline

Evaluates the **best early-stopped model** on the official 10,000-image Test Set.

### Step 3 — Failure Case Discovery

Finds predictions that are **wrong AND confidence > 85%**.
Three failures saved with annotated labels and confidence scores.

### Step 4 — Explainability Analysis

Three techniques applied to every failure case. Target layer: `layer4.1.conv2`
(last Conv2d in ResNet-18).

*   **Grad-CAM**: Global-avg-pooled gradients weight activation maps.
*   **Grad-CAM++**: Second-order gradients for finer localisation.
*   **Saliency Map**: Pixel-space gradients.

### Step 5 — Constrained Improvement

**Single modification only:** `nn.Dropout(p=0.3)` before the final linear layer.

*   Improved model retrained from scratch (same seed=42).
*   Uses same **Early Stopping** logic (P=5).
*   Saves best model to `checkpoint/ckpt_improved_early.pth`.

### Step 6 — Compare Baseline vs Improved

Full per-class breakdown on the **TEST SET** printed and saved to `results/constraint_comparison.txt`.

**Final Report includes:**
*   Test Accuracy for both models.
*   Epoch at which Early Stopping triggered for both.

---

## Model Inspection

To verify the architecture and parameter count (~11.17M), run:

```bash
python inspect_model.py
```
This script inspects both the Baseline and Improved (dropout) architectures.


---

## Inference on Random Images

To pick random images from the Test Set and visualize predictions:

```bash
python inference.py --num_images 5 --save --improved
```

*   `--num_images`: Number of images to test.
*   `--improved`: Use the Improved model (+Dropout). Omit to use Baseline.
*   `--save`: Save the output plot to `inference_results.png`.

---

## Reproducibility

*   **Seed `42`** applied to `torch`, `numpy`, and `random`.
*   **Deterministic Data Loading**: `seed_worker` init function used for all DataLoaders.
*   `torch.backends.cudnn.deterministic = True` enabled.