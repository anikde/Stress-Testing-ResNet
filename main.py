import torch
import argparse
import numpy as np
from data import CIFAR10Data
from model import CIFARModel
from train import CIFAR10Engine
from failure_analysis import run_failure_analysis   # Nilesh added
from utils import EarlyStopping 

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
    
    # 1. Prepare Data
    data_module = CIFAR10Data()
    trainloader, testloader = data_module.get_loaders()

    # 2. Build Model
    model_module = CIFARModel(model_type='lenet', device=device)
    net = model_module.get_model()

    # print(net)
    # 3. Initialize Engine
    engine = CIFAR10Engine(net, device, lr=args.lr)
    
    # Initilize Early Stopping
    early_stopper = EarlyStopping(patience=5, min_delta=0.1, mode='min')

    start_epoch = 0
    if args.resume:
        print('==> Resuming from checkpoint..')
        checkpoint = torch.load('./checkpoint/ckpt.pth', map_location=device)
        net.load_state_dict(checkpoint['net'])
        engine.best_acc = checkpoint['acc']
        start_epoch = checkpoint['epoch']

    # 4. Run Loop → max 50 epochs (according to assignment)
    for epoch in range(start_epoch, start_epoch + 50):
        engine.train(epoch, trainloader)
        avg_loss, avg_acc = engine.test(epoch, testloader)
        engine.scheduler.step()

        # Check for Early Stopping
        early_stopper(avg_loss)  # Using validation loss for early stopping
        if early_stopper.early_stop:
            print(f"Early stopping triggered at epoch {epoch}. Best Val Loss: {early_stopper.best_score:.2f}")
            break

    # ----------------- Nilesh: Visualization -----------------
    engine.visualizer.plot()
    print("Training curves saved in results/ folder (by Nilesh)")

    # ----------------- Nilesh: Failure Cases + Grad-CAM -----------------
    # run_failure_analysis(net, testloader, device, data_module)
    # print("Failure cases + Grad-CAM saved in results/failures/ (by Nilesh)")

if __name__ == '__main__':
    main()
