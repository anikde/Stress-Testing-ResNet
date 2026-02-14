
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
from torchvision.utils import save_image
from sklearn.metrics import confusion_matrix

CLASSES = ['plane', 'car', 'bird', 'cat', 'deer',
           'dog',   'frog', 'horse', 'ship', 'truck']


def generate_confusion_matrix(model, testloader, device, classes, save_dir):
    model.eval()
    all_preds, all_labels = [], []

    print("\n  Generating confusion matrix...")
    with torch.no_grad():
        for images, labels in testloader:
            images, labels = images.to(device), labels.to(device)
            _, preds = model(images).max(1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    cm = confusion_matrix(all_labels, all_preds)

    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes,
                cbar_kws={'label': 'Count'})
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold', pad=20)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/confusion_matrix.png", dpi=150, bbox_inches='tight')
    plt.close()

    print(f"  Confusion matrix -> {save_dir}/confusion_matrix.png")
    return cm

def calculate_per_class_accuracy(cm, classes, save_dir):
    per_class_acc = cm.diagonal() / cm.sum(axis=1) * 100

    with open(f"{save_dir}/per_class_accuracy.txt", 'w') as f:
        f.write("PER-CLASS ACCURACY\n" + "=" * 50 + "\n\n")
        for i, (cls, acc) in enumerate(zip(classes, per_class_acc)):
            f.write(f"{cls:<12} {acc:6.2f}%  ({cm[i,i]:4d}/{cm[i].sum():4d})\n")
        overall = cm.diagonal().sum() / cm.sum() * 100
        f.write(f"\nOverall Accuracy: {overall:.2f}%\n")

    colors = ['coral' if a < per_class_acc.mean() - per_class_acc.std()
              else 'steelblue' for a in per_class_acc]
    plt.figure(figsize=(12, 6))
    plt.bar(classes, per_class_acc, color=colors, edgecolor='black')
    plt.axhline(y=per_class_acc.mean(), color='red', linestyle='--',
                linewidth=2, label=f'Mean: {per_class_acc.mean():.2f}%')
    plt.title('Per-Class Accuracy', fontsize=14, fontweight='bold')
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.ylim(0, 100)
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/per_class_accuracy.png", dpi=150, bbox_inches='tight')
    plt.close()

    print(f"  Per-class accuracy -> {save_dir}/per_class_accuracy.txt")
    return per_class_acc


def run_failure_analysis(model, testloader, device, data_module,
                         save_dir="results/failures",
                         num_failures=3,
                         confidence_threshold=0.85):
    os.makedirs(save_dir, exist_ok=True)

    net = model.module if hasattr(model, 'module') else model
    net.eval()

    parent_dir = os.path.dirname(save_dir) or "results"
    os.makedirs(parent_dir, exist_ok=True)

    cm = generate_confusion_matrix(model, testloader, device, CLASSES, parent_dir)
    calculate_per_class_accuracy(cm, CLASSES, parent_dir)

    print(f"\n  Searching for {num_failures} failures "
          f"(confidence > {confidence_threshold:.0%})...")
    count    = 0
    failures = []

    with torch.no_grad():
        for images, labels in testloader:
            images, labels = images.to(device), labels.to(device)
            probs = F.softmax(net(images), dim=1)
            conf, preds = probs.max(1)

            for i in range(len(labels)):
                if preds[i] != labels[i] and conf[i] > confidence_threshold:

                    img_cpu    = images[i].cpu()
                    img_denorm = data_module.denormalize(
                        img_cpu.unsqueeze(0)).squeeze(0)
                    img_np = np.clip(img_denorm.numpy().transpose(1, 2, 0), 0, 1)

                    # Raw image file
                    save_image(img_denorm,
                               f"{save_dir}/failure_{count}_img.png")

                    # Annotated image file
                    plt.figure(figsize=(5, 5))
                    plt.imshow(img_np)
                    plt.title(
                        f"Failure {count}\n"
                        f"GT: {CLASSES[labels[i]]}\n"
                        f"Pred: {CLASSES[preds[i]]}  ({conf[i]:.1%})",
                        color='red', fontsize=11, fontweight='bold'
                    )
                    plt.axis('off')
                    plt.tight_layout()
                    plt.savefig(f"{save_dir}/failure_{count}_annotated.png",
                                dpi=150)
                    plt.close()

                    print(f"    [{count}] GT={CLASSES[labels[i]]:<8} "
                          f"Pred={CLASSES[preds[i]]:<8} "
                          f"Conf={conf[i]:.1%}")

                    failures.append((
                        img_cpu,
                        labels[i].item(),
                        preds[i].item(),
                        conf[i].item()
                    ))
                    count += 1
                    if count >= num_failures:
                        break

            if count >= num_failures:
                break

    if count == 0:
        print(f"  No failures found with confidence > {confidence_threshold:.0%}.")
        return []

    print(f"\n  {count} failure cases saved -> {save_dir}/")
<<<<<<< HEAD
    return failures   
=======
    return failures   
>>>>>>> 43d344349096f43013d5a591f369da785db9560d
