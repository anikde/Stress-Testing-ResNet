import torch
import torch.nn as nn
import torch.optim as optim
import os
from utils import progress_bar
from visualization import Visualizer

class CIFAR10Engine:

    def __init__(self, net, device, lr=0.1, momentum=0.9, weight_decay=5e-4,
                 use_label_smoothing=False, save_dir="results"):
        """
        Args:
            use_label_smoothing : False → baseline (standard CrossEntropyLoss)
                                  True  → improved (label_smoothing=0.1)
                                  This is the SINGLE constrained modification.
            save_dir            : where to save curves and metrics
        """
        self.net = net
        self.device = device

        if use_label_smoothing:
            self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
            print("  Loss : CrossEntropyLoss (label_smoothing=0.1)")
        else:
            self.criterion = nn.CrossEntropyLoss()
            print("  Loss : CrossEntropyLoss (standard)")
        
        self.optimizer = optim.SGD(
            self.net.parameters(), 
            lr=lr, 
            momentum=momentum, 
            weight_decay=weight_decay
        )
        
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=50
        )
        
        self.best_acc  = 0
        self.visualizer = Visualizer(save_dir=save_dir)

    def train(self, epoch, trainloader):
        print(f'\nEpoch: {epoch}')
        self.net.train()
        
        train_loss = 0
        correct = 0
        total = 0
        
        for batch_idx, (inputs, targets) in enumerate(trainloader):
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.net(inputs)
            loss = self.criterion(outputs, targets)
            
            loss.backward()
            self.optimizer.step()

            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

            progress_bar(
                batch_idx, len(trainloader), 
                'Loss: %.3f | Acc: %.3f%% (%d/%d)'
                % (train_loss/(batch_idx+1), 100.*correct/total, correct, total)
            )

        avg_loss = train_loss / len(trainloader)
        avg_acc = 100. * correct / total
        
        self.visualizer.update(avg_loss, avg_acc, None, None)
        
        return avg_loss, avg_acc

    def test(self, epoch, testloader, save_checkpoint=True,
             ckpt_name='ckpt.pth'):
        self.net.eval()

        test_loss = 0
        correct   = 0
        total     = 0

        with torch.no_grad():
            for batch_idx, (inputs, targets) in enumerate(testloader):
                inputs, targets = inputs.to(self.device), targets.to(self.device)

                outputs = self.net(inputs)
                loss    = self.criterion(outputs, targets)

                test_loss += loss.item()
                _, predicted = outputs.max(1)
                total   += targets.size(0)
                correct += predicted.eq(targets).sum().item()

                progress_bar(
                    batch_idx, len(testloader),
                    'Loss: %.3f | Acc: %.3f%% (%d/%d)'
                    % (test_loss/(batch_idx+1),
                       100.*correct/total, correct, total)
                )

        avg_loss = test_loss / len(testloader)
        avg_acc  = 100. * correct / total

        self.visualizer.update(None, None, avg_loss, avg_acc)

        if save_checkpoint and avg_acc > self.best_acc:
            print('Saving..')
            state = {
                'net':   self.net.state_dict(),
                'acc':   avg_acc,
                'epoch': epoch,
            }
            if not os.path.isdir('checkpoint'):
                os.mkdir('checkpoint')
            torch.save(state, f'./checkpoint/{ckpt_name}')
            self.best_acc = avg_acc

        return avg_loss, avg_acc

    def get_current_lr(self):
        return self.optimizer.param_groups[0]['lr']

    def step_scheduler(self):
        self.scheduler.step()

    def save_training_results(self):
        self.visualizer.plot()
        self.visualizer.save_metrics()
        print(f"Training results saved in results/ folder")