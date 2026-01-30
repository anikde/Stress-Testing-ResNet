import torch
import torchvision
import torchvision.transforms as transforms

class CIFAR10Data:
    def __init__(self, root='./data', batch_size_train=128, batch_size_test=100):
        self.root = root
        self.batch_size_train = batch_size_train
        self.batch_size_test = batch_size_test
        
        self.transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])

        self.transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])

    def get_loaders(self):
        trainset = torchvision.datasets.CIFAR10(
            root=self.root, train=True, download=True, transform=self.transform_train)
        trainloader = torch.utils.data.DataLoader(
            trainset, batch_size=self.batch_size_train, shuffle=True, num_workers=2)

        testset = torchvision.datasets.CIFAR10(
            root=self.root, train=False, download=True, transform=self.transform_test)
        testloader = torch.utils.data.DataLoader(
            testset, batch_size=self.batch_size_test, shuffle=False, num_workers=2)

        return trainloader, testloader