
# Stress-Testing of Convolutional Neural Networks (CIFAR-10)

This repository contains the codebase for the assignment "Stress-Testing of Convolutional Neural Networks".
It implements a complete pipeline for training a ResNet-18 baseline on CIFAR-10, analyzing failure cases, applying explainability techniques (Grad-CAM, Saliency), and evaluating a constrained improvement (Dropout).

## Group Information
*   Member 1: [Name]
*   Member 2: [Name]
*   Member 3: [Name]
*   Member 4: [Name]

## Project Structure

```
.
├── main.py                     # Main entry point for the entire pipeline
├── model.py                    # ResNet-18 architecture definition (Baseline & Improved)
├── train.py                    # Training and testing loop logic
├── data.py                     # CIFAR-10 data loading and preprocessing
├── utils.py                    # Helper functions (Progress bar, Early Stopping)
├── failure_analysis.py         # Logic to identify high-confidence failure cases
├── explainability_analysis.py  # Grad-CAM, Grad-CAM++, and Saliency Map implementation
├── constraint.py               # Logic for comparing Baseline vs. Improved models
├── visualization.py            # Plotting utilities for loss/accuracy curves
└── requirements.txt            # Python dependencies
```

## Requirements

Ensure you have Python 3.x installed. Install the required dependencies:

```bash
pip install -r requirements.txt
```

*Key dependencies:* `torch`, `torchvision`, `numpy`, `matplotlib`, `Pillow`, `grad-cam`.

## Usage

To run the complete experiment pipeline (Steps 1-6), simply execute:

```bash
python main.py --model resnet18
```

### Pipeline Steps explain:

1.  **Step 1: Train Baseline**: Trains a standard ResNet-18 on CIFAR-10 (45k Train / 5k Val split). Saves best model to `checkpoint/ckpt_baseline.pth`.
2.  **Step 2: Evaluate Baseline**: Reports final accuracy on the official Test Set (10k images).
3.  **Step 3: Failure Case Discovery**: Identifies top-3 high-confidence failure cases.
4.  **Step 4: Explainability Analysis**: Generates Grad-CAM and Saliency maps for the identified failures.
5.  **Step 5: Constrained Improvement**: Trains an improved ResNet-18 with Dropout (p=0.3) added before the final layer.
6.  **Step 6: Compare**: systematically compares the Baseline vs. Improved model on the test set.

## Results

All outputs are saved in the `results/` directory:

*   **Metrics**:
    *   `results/accuracy_curve.png`, `results/loss_curve.png`: Training/Validation curves.
    *   `results/evaluation.txt`: Final test metrics.
    *   `results/constraint_comparison.txt`: Detailed comparison report (Baseline vs. Improved).
*   **Failures & Analysis**:
    *   `results/failures/`: Images of the identified failure cases.
    *   `results/explainability/`: Visualization of explanations (Grad-CAM/Saliency).
    *   `results/explainability_improved/`: Explanations for the same cases using the improved model.

## Model Details

*   **Architecture**: ResNet-18 (Custom implementation in `model.py`)
*   **Dataset**: CIFAR-10 (Official Train/Test splits used; 5k val split derived from train)
*   **Input**: 32x32 RGB
*   **Optimizer**: SGD (lr=0.1, momentum=0.9, weight_decay=5e-4) with Cosine Annealing.
*   **Epochs**: 50
*   **Seed**: Fixed (42) for reproducibility.
