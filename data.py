
import csv
from fileinput import filename
import json
from typing import Counter
from pathlib import Path
import torch

import torchvision
import torchvision.transforms as transforms
from torch.utils.data import random_split


import random
import numpy as np

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

class CIFAR10Data:
    def __init__(self, root='./data', batch_size_train=128, batch_size_test=100):
        self.root = root
        self.batch_size_train = batch_size_train
        self.batch_size_test = batch_size_test
        self.output_dir = Path("dataset_analysis")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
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
        # Generator for consistent random split and loader shuffling
        g = torch.Generator()
        g.manual_seed(42)

        trainset = torchvision.datasets.CIFAR10(
            root=self.root, train=True, download=True, transform=self.transform_train)
        
        # Split trainset into train (45k) and validation (5k)
        train_size = int(0.9 * len(trainset))
        val_size = len(trainset) - train_size
        train_subset, val_subset = random_split(trainset, [train_size, val_size], 
                                                generator=g)

        trainloader = torch.utils.data.DataLoader(
            train_subset, batch_size=self.batch_size_train, shuffle=True, num_workers=2,
            worker_init_fn=seed_worker, generator=g)
        
        valloader = torch.utils.data.DataLoader(
            val_subset, batch_size=self.batch_size_test, shuffle=False, num_workers=2,
            worker_init_fn=seed_worker, generator=g)

        testset = torchvision.datasets.CIFAR10(
            root=self.root, train=False, download=True, transform=self.transform_test)
        testloader = torch.utils.data.DataLoader(
            testset, batch_size=self.batch_size_test, shuffle=False, num_workers=2,
            worker_init_fn=seed_worker, generator=g)

        return trainloader, valloader, testloader
    
    def calculate_mean_std(self,dataset):
        g = torch.Generator()
        g.manual_seed(42)
        loader = torch.utils.data.DataLoader(dataset, batch_size=500, shuffle=False, num_workers=2,
                                             worker_init_fn=seed_worker, generator=g)
        
        mean=0
        std=0
        total_samples = 0
        for img,_ in loader:
            batch_samples = img.size(0)
            img = img.view(batch_samples, img.size(1), -1)
            mean += img.mean(2).sum(0)  #Mean and Std of pixel values across dataset
            std += img.std(2).sum(0)
            total_samples += batch_samples
        mean /= total_samples
        std /= total_samples
        
        return mean.tolist(), std.tolist()
    
    def denormalize(self, img):
        mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
        std = torch.tensor([0.2023, 0.1994, 0.2010]).view(3, 1, 1)
        return img * std + mean
    
    def sample_data(self, loader,filename="sample_grid.png", num_samples=5):
        img,_ = next(iter(loader))
        img = img[:num_samples]
        img = self.denormalize(img)
        grid = torchvision.utils.make_grid(img, nrow=num_samples)
        torchvision.utils.save_image(grid, self.output_dir / filename)

    def save_statistics(self, mean,std,class_count,class_names, train_size, test_size):
                
        summary= {
            "Dataset": "CIFAR-10",
            "Training Samples": train_size,
            "Test Samples": test_size,
            "Number of Classes": len(class_names),
            "Class Names": class_names,
            "Mean": mean,
            "Std": std
        }

        with open(self.output_dir / 'data_analysis.txt', 'w') as f:
            json.dump(summary, f, indent=4)
        
        with open(self.output_dir / 'class_distribution.txt', 'w',newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["class_id","Class Name", "Count"])
            for class_id, count in class_count.items():
                writer.writerow([class_id, class_names[class_id], count])
    
    def generate_statistics(self):
        trainloader, testloader = self.get_loaders()
        raw_transform= transforms.ToTensor()
        raw_trainset = torchvision.datasets.CIFAR10(
            root=self.root, train=True, download=True, transform=raw_transform)
        
        raw_testset = torchvision.datasets.CIFAR10(
            root=self.root, train=False, download=True, transform=raw_transform)
        
        print("Computing dataset statistics...")
        mean, std = self.calculate_mean_std(raw_trainset)
        labels = [label for _, label in raw_trainset]
        class_count = Counter(labels)

        self.save_statistics(mean,std,class_count,raw_trainset.classes,len(raw_trainset),len(raw_testset))

        print("Sampling data grid...")
        self.sample_data(trainloader,filename="train_sample_grid.png", num_samples=5)
        self.sample_data(testloader,filename="test_sample_grid.png", num_samples=5)

if __name__ == "__main__":
    data = CIFAR10Data()
    data.generate_statistics()
