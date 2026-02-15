"""
Main entry point — CIFAR-10 CNN Stress-Testing Assignment
Runs every required experiment in order:
  1. Baseline training  (ResNet-18, 50 epochs, standard CrossEntropyLoss)
  2. Evaluation         (accuracy, precision, recall, F1)
  3. Failure case discovery  (3 high-confidence wrong predictions)
  4. Explainability analysis (Grad-CAM, Grad-CAM++, Saliency Maps)
  5. Constrained improvement — ONE change: Label Smoothing (0.1), retrained
  6. Comparison: baseline vs improved
"""

import torch
import argparse
import numpy as np
import os

from data                    import CIFAR10Data
from model                   import CIFARModel
from train                   import CIFAR10Engine
from evaluation              import quick_evaluate
from failure_analysis        import run_failure_analysis
from explainability_analysis import run_explainability_analysis
from constraint              import ConstraintComparator


# ======================================================================
SEED    = 42
EPOCHS  = 50
CLASSES = ['plane', 'car', 'bird', 'cat', 'deer',
           'dog',   'frog', 'horse', 'ship', 'truck']
# ======================================================================


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


def main():
    parser = argparse.ArgumentParser(description='CIFAR-10 CNN Stress-Testing')
    parser.add_argument('--lr',    default=0.1,       type=float)
    parser.add_argument('--model', default='resnet18', type=str,
                        choices=['resnet18', 'resnet34', 'resnet50', 'lenet'])
    parser.add_argument('--resume', '-r', action='store_true',
                        help='Resume baseline from checkpoint/ckpt_baseline.pth')
    args = parser.parse_args()

    set_seed(SEED)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs('results',    exist_ok=True)
    os.makedirs('checkpoint', exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  CIFAR-10 CNN Stress-Testing")
    print(f"  Model  : {args.model}")
    print(f"  Seed   : {SEED}")
    print(f"  Device : {device}")
    print(f"{'='*60}\n")

    # ------------------------------------------------------------------
    # DATA
    # ------------------------------------------------------------------
    data_module = CIFAR10Data()
    trainloader, testloader = data_module.get_loaders()

    # ------------------------------------------------------------------
    # STEP 1 — BASELINE TRAINING
    # Standard CrossEntropyLoss, no dropout, no label smoothing
    # ------------------------------------------------------------------
    print("=" * 60)
    print(f"STEP 1 — Train Baseline ({args.model})")
    print("=" * 60)

    baseline_module = CIFARModel(model_type=args.model, device=device)
    net = baseline_module.get_model()

    engine = CIFAR10Engine(
        net, device, lr=args.lr,
        use_label_smoothing=False,   # baseline: standard loss
        save_dir="results"
    )

    start_epoch = 0
    if args.resume:
        ckpt = torch.load('./checkpoint/ckpt_baseline.pth', map_location=device)
        net.load_state_dict(ckpt['net'])
        engine.best_acc = ckpt['acc']
        start_epoch     = ckpt['epoch']
        print(f"  Resumed from epoch {start_epoch}, acc {engine.best_acc:.2f}%")

    for epoch in range(start_epoch, start_epoch + EPOCHS):
        engine.train(epoch, trainloader)
        engine.test(epoch, testloader, ckpt_name='ckpt_baseline.pth')
        engine.scheduler.step()

    engine.visualizer.plot()
    engine.visualizer.save_metrics()

    # ------------------------------------------------------------------
    # STEP 2 — EVALUATE BASELINE
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 2 — Evaluate Baseline")
    print("=" * 60)
    quick_evaluate(net, testloader, device, save_dir="results")

    # ------------------------------------------------------------------
    # STEP 3 — FAILURE CASE DISCOVERY
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 3 — Failure Case Discovery")
    print("=" * 60)
    failures = run_failure_analysis(
        net, testloader, device, data_module,
        save_dir="results/failures", num_failures=3
    )

    # ------------------------------------------------------------------
    # STEP 4 — EXPLAINABILITY (baseline model)
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 4 — Explainability Analysis")
    print("  (Grad-CAM | Grad-CAM++ | Saliency Maps)")
    print("=" * 60)

    if failures:
        run_explainability_analysis(
            net, failures, data_module, device,
            save_dir="results/explainability"
        )
    else:
        print("  No failures found — explainability skipped.")

    # ------------------------------------------------------------------
    # STEP 5 — CONSTRAINED IMPROVEMENT
    # SINGLE modification: Label Smoothing (epsilon=0.1)
    # Same architecture, same optimizer, same LR schedule
    # Only the loss function changes
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 5 — Constrained Improvement (Label Smoothing = 0.1)")
    print("=" * 60)

    set_seed(SEED)   # same seed → fair comparison

    improved_module = CIFARModel(model_type=args.model, device=device)
    improved_net = improved_module.get_model()

    improved_engine = CIFAR10Engine(
        improved_net, device, lr=args.lr,
        use_label_smoothing=True,    # ONLY change: label_smoothing=0.1
        save_dir="results/improved"
    )

    for epoch in range(EPOCHS):
        improved_engine.train(epoch, trainloader)
        improved_engine.test(epoch, testloader, ckpt_name='ckpt_improved.pth')
        improved_engine.scheduler.step()

    improved_engine.visualizer.plot()
    improved_engine.visualizer.save_metrics()

    # Explainability on improved model — same failures for comparison
    if failures:
        print("\n  Running explainability on improved model (same failures)...")
        run_explainability_analysis(
            improved_net, failures, data_module, device,
            save_dir="results/explainability_improved"
        )

    # ------------------------------------------------------------------
    # STEP 6 — COMPARE BASELINE vs IMPROVED
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 6 — Compare Baseline vs Improved")
    print("=" * 60)

    comparator = ConstraintComparator(net, improved_net, device)
    comparison = comparator.compare_on_testset(testloader, classes=CLASSES)
    comparator.save_comparison(
        comparison,
        classes=CLASSES,
        save_path="results/constraint_comparison.txt"
    )

    # ------------------------------------------------------------------
    # SUMMARY
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("ALL EXPERIMENTS COMPLETE")
    print("=" * 60)
    print(f"  Seed                : {SEED}")
    print(f"  Architecture        : {args.model}")
    print(f"  Modification        : Label Smoothing (epsilon=0.1)")
    print(f"  Baseline best acc   : {engine.best_acc:.2f}%")
    print(f"  Improved best acc   : {improved_engine.best_acc:.2f}%")
    print(f"\n  Key output files:")
    print(f"    results/loss_curve.png")
    print(f"    results/accuracy_curve.png")
    print(f"    results/evaluation.txt")
    print(f"    results/confusion_matrix.png")
    print(f"    results/per_class_accuracy.png")
    print(f"    results/failures/              ← failure case images")
    print(f"    results/explainability/        ← GradCAM / GradCAM++ / Saliency")
    print(f"    results/explainability_improved/ ← same on improved model")
    print(f"    results/constraint_comparison.txt")
    print(f"    checkpoint/ckpt_baseline.pth")
    print(f"    checkpoint/ckpt_improved.pth")
    print("=" * 60)


if __name__ == '__main__':
    main()