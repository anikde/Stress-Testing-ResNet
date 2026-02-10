import torch
import argparse
import numpy as np
import copy

from data import CIFAR10Data
from model import CIFARModel
from train import CIFAR10Engine

from failure_analysis import run_failure_analysis          # Nilesh added
from evaluation import quick_evaluate                      # Nilesh added
from constraint import ConstraintModifier, ConstraintComparator  # Nilesh added


def main():
    parser = argparse.ArgumentParser(description='PyTorch CIFAR10 Training - Nilesh')
    parser.add_argument('--lr', default=0.1, type=float, help='learning rate')
    parser.add_argument('--resume', '-r', action='store_true', help='resume from checkpoint')
    args = parser.parse_args()

    # ----------------- Nilesh: Fixed Seed -----------------
    torch.manual_seed(42)
    np.random.seed(42)
    torch.cuda.manual_seed_all(42)
    # ------------------------------------------------------

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # 1. Prepare Data
    data_module = CIFAR10Data()
    trainloader, testloader = data_module.get_loaders()

    # 2. Build Model
    model_module = CIFARModel(device=device)
    net = model_module.get_model()

    # 3. Initialize Engine
    engine = CIFAR10Engine(net, device, lr=args.lr)

    start_epoch = 0
    if args.resume:
        print('==> Resuming from checkpoint..')
        checkpoint = torch.load('./checkpoint/ckpt.pth', map_location=device)
        net.load_state_dict(checkpoint['net'])
        engine.best_acc = checkpoint['acc']
        start_epoch = checkpoint['epoch']

    # 4. Training Loop → MAX 50 epochs (assignment constraint)
    for epoch in range(start_epoch, start_epoch + 50):
        engine.train(epoch, trainloader)
        engine.test(epoch, testloader)
        engine.scheduler.step()

    # ----------------- Nilesh: Visualization -----------------
    engine.visualizer.plot()
    print(" Training curves saved in results/ folder (by Nilesh)")

    # ----------------- Nilesh: Baseline Evaluation -----------------
    print("\n Running baseline evaluation on test set (by Nilesh)...")
    quick_evaluate(net, testloader, device)

    # ----------------- Nilesh: Failure Cases + Grad-CAM -----------------
    run_failure_analysis(net, testloader, device, data_module)
    print(" Failure cases + Grad-CAM saved in results/failures/ (by Nilesh)")

    # ================= CONSTRAINED IMPROVEMENT =================
    # EXACTLY ONE modification: Dropout
    print("\n Applying constrained improvement: Dropout (p=0.3)")

    baseline_model = copy.deepcopy(net)

    improved_model = ConstraintModifier.add_dropout(
        baseline_model,
        dropout_rate=0.3,
        target_layer='before_classifier'
    )
    improved_model = improved_model.to(device)

    # ----------------- Nilesh: Baseline vs Improved Comparison -----------------
    print("\n Comparing baseline vs constrained model (by Nilesh)...")

    comparator = ConstraintComparator(
        baseline_model,
        improved_model,
        device
    )

    comparison = comparator.compare_on_testset(testloader)

    comparator.save_comparison(
        comparison,
        ['plane', 'car', 'bird', 'cat', 'deer',
         'dog', 'frog', 'horse', 'ship', 'truck']
    )

    print("\n All experiments completed successfully ✔")


if __name__ == '__main__':
    main()
