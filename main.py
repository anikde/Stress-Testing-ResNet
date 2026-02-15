import torch
import argparse
import numpy as np
import os


from data                    import CIFAR10Data
from model                   import CIFARModel
from train                   import CIFAR10Engine
from utils                   import EarlyStopping
from evaluation              import quick_evaluate
from failure_analysis        import run_failure_analysis
from explainability_analysis import run_explainability_analysis
from constraint              import ConstraintComparator


SEED    = 42
EPOCHS  = 50       
CLASSES = ['plane', 'car', 'bird', 'cat', 'deer',
           'dog',   'frog', 'horse', 'ship', 'truck']

def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


def main():
    parser = argparse.ArgumentParser(description='CIFAR-10 CNN Stress-Testing')
    parser.add_argument('--lr',     default=0.1,       type=float)
    parser.add_argument('--model',  default='resnet18', type=str,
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

    data_module = CIFAR10Data()
    trainloader, valloader, testloader = data_module.get_loaders()

    print("=" * 60)
    print(f"STEP 1 — Train Baseline ({args.model})")
    print("=" * 60)
    
    baseline_module = CIFARModel(model_type=args.model, device=device,
                                 use_dropout=False)
    net = baseline_module.get_model()

    engine = CIFAR10Engine(net, device, lr=args.lr, save_dir="results")

    start_epoch = 0
    if args.resume:
        ckpt = torch.load('./checkpoint/ckpt_baseline.pth', map_location=device)
        net.load_state_dict(ckpt['net'])
        engine.best_acc = ckpt['acc']
        start_epoch     = ckpt['epoch']
        print(f"  Resumed from epoch {start_epoch}, best acc {engine.best_acc:.2f}%")


    early_stopping = EarlyStopping(patience=5, delta=0.01, verbose=True, path='./checkpoint/ckpt_baseline_early.pth')


    baseline_stopped_epoch = 0
    for epoch in range(start_epoch, start_epoch + EPOCHS):
        engine.train(epoch, trainloader)
        val_loss, val_acc = engine.test(epoch, valloader, ckpt_name='ckpt_baseline.pth')
        engine.scheduler.step()
        baseline_stopped_epoch = epoch

        early_stopping(val_loss, net)
        if early_stopping.early_stop:
            print("Early stopping")
            break
            
    # Load the best model saved by early stopping
    net.load_state_dict(torch.load('./checkpoint/ckpt_baseline_early.pth'))

    engine.visualizer.plot()
    engine.visualizer.save_metrics()

    print("\n" + "=" * 60)
    print("STEP 2 — Evaluate Baseline (Final Test Set)")
    print("=" * 60)
    quick_evaluate(net, testloader, device, save_dir="results")

    print("\n" + "=" * 60)
    print("STEP 3 — Failure Case Discovery")
    print("=" * 60)
    failures = run_failure_analysis(
        net, testloader, device, data_module,
        save_dir="results/failures", num_failures=3
    )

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

    print("\n" + "=" * 60)
    print("STEP 5 — Constrained Improvement (Dropout p=0.3)")
    print("=" * 60)

    set_seed(SEED)         

    improved_module = CIFARModel(model_type=args.model, device=device,
                                 use_dropout=True)
    improved_net = improved_module.get_model()

    improved_engine = CIFAR10Engine(improved_net, device, lr=args.lr,
                                    save_dir="results/improved")


    early_stopping_improved = EarlyStopping(patience=5, verbose=True, path='./checkpoint/ckpt_improved_early.pth')


    improved_stopped_epoch = 0
    for epoch in range(EPOCHS):
        improved_engine.train(epoch, trainloader)
        val_loss, val_acc = improved_engine.test(epoch, valloader, ckpt_name='ckpt_improved.pth')
        improved_engine.scheduler.step()
        improved_stopped_epoch = epoch

        early_stopping_improved(val_loss, improved_net)
        if early_stopping_improved.early_stop:
            print("Early stopping")
            break

    # Load best improved model
    improved_net.load_state_dict(torch.load('./checkpoint/ckpt_improved_early.pth'))

    improved_engine.visualizer.plot()
    improved_engine.visualizer.save_metrics()

    if failures:
        print("\n  Running explainability on improved model (same failures)...")
        run_explainability_analysis(
            improved_net, failures, data_module, device,
            save_dir="results/explainability_improved"
        )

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

    print("\n" + "=" * 60)
    print("ALL EXPERIMENTS COMPLETE")
    print("=" * 60)
    print(f"  Seed                : {SEED}")
    print(f"  Architecture        : {args.model}")


    print(f"  Baseline Test Acc   : {comparison['baseline_accuracy']:.2f}% (Stopped at epoch {baseline_stopped_epoch})")
    print(f"  Improved Test Acc   : {comparison['improved_accuracy']:.2f}% (Stopped at epoch {improved_stopped_epoch})")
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