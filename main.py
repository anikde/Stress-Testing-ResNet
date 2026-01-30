import torch
import argparse
from data import CIFAR10Data
from model import CIFARModel
from train import CIFAR10Engine

def main():
    parser = argparse.ArgumentParser(description='PyTorch CIFAR10 Training')
    parser.add_argument('--lr', default=0.1, type=float, help='learning rate')
    parser.add_argument('--resume', '-r', action='store_true', help='resume from checkpoint')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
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
        checkpoint = torch.load('./checkpoint/ckpt.pth')
        net.load_state_dict(checkpoint['net'])
        engine.best_acc = checkpoint['acc']
        start_epoch = checkpoint['epoch']

    # 4. Run Loop
    for epoch in range(start_epoch, start_epoch + 200):
        engine.train(epoch, trainloader)
        engine.test(epoch, testloader)
        engine.scheduler.step()

if __name__ == '__main__':
    main()