import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from torchvision.utils import save_image
from sklearn.metrics import confusion_matrix

class GradCAM:
    def __init__(self, model, target_layer=None):
        self.model = model
        self.activations = None
        self.gradients = None
        
        if target_layer is None:
            target_layer = self._auto_detect_layer()
        
        self.target_layer_name = target_layer
        self._register_hooks()
        print(f"  Grad-CAM using layer: {self.target_layer_name}")

    def _auto_detect_layer(self):
        if hasattr(self.model, 'module'):
            model = self.model.module
        else:
            model = self.model
        
        conv_layers = []
        for name, module in model.named_modules():
            if isinstance(module, nn.Conv2d):
                conv_layers.append(name)
        
        if not conv_layers:
            raise ValueError("No Conv2d layers found!")
        
        return conv_layers[-1]

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        if hasattr(self.model, 'module'):
            modules_dict = dict(self.model.module.named_modules())
        else:
            modules_dict = dict(self.model.named_modules())
        
        if self.target_layer_name in modules_dict:
            target_layer = modules_dict[self.target_layer_name]
            target_layer.register_forward_hook(forward_hook)
            target_layer.register_full_backward_hook(backward_hook)

    def generate(self, input_tensor, target_class):
        self.model.eval()
        input_tensor.requires_grad_(True)
        output = self.model(input_tensor)
        self.model.zero_grad()
        output[0, target_class].backward(retain_graph=True)
        
        if self.gradients is None or self.activations is None:
            return np.zeros((input_tensor.shape[2], input_tensor.shape[3]))
        
        weights = torch.mean(self.gradients, dim=[2, 3], keepdim=True)
        cam = torch.relu(torch.sum(weights * self.activations, dim=1)).squeeze(0)
        cam = cam.cpu().numpy()
        
        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        
        return cam


def generate_confusion_matrix(model, testloader, device, classes, save_dir="results"):
    model.eval()
    all_preds = []
    all_labels = []
    
    print("\nGenerating confusion matrix...")
    with torch.no_grad():
        for images, labels in testloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, preds = outputs.max(1)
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
    
    print(f"✓ Confusion matrix saved")
    return cm


def calculate_per_class_accuracy(cm, classes, save_dir="results"):
    per_class_acc = cm.diagonal() / cm.sum(axis=1) * 100
    
    with open(f"{save_dir}/per_class_accuracy.txt", 'w') as f:
        f.write("PER-CLASS ACCURACY\n" + "="*60 + "\n\n")
        for i, (cls, acc) in enumerate(zip(classes, per_class_acc)):
            f.write(f"{cls:<12} {acc:6.2f}%  ({cm[i,i]:4d}/{cm[i].sum():4d})\n")
        f.write(f"\nOverall: {cm.diagonal().sum() / cm.sum() * 100:.2f}%\n")
    
    plt.figure(figsize=(12, 6))
    plt.bar(classes, per_class_acc, color='steelblue', edgecolor='black')
    plt.axhline(y=per_class_acc.mean(), color='red', linestyle='--', 
                label=f'Mean: {per_class_acc.mean():.2f}%')
    plt.title('Per-Class Accuracy', fontsize=14, fontweight='bold')
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.ylim(0, 100)
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/per_class_accuracy.png", dpi=150)
    plt.close()
    
    print(f"Per-class accuracy saved")
    return per_class_acc


def run_failure_analysis(model, testloader, device, data_module,  save_dir="results/failures", num_failures=3):
    os.makedirs(save_dir, exist_ok=True)
    
    if hasattr(model, 'module'):
        net = model.module
    else:
        net = model
    
    net.eval()
    classes = ['plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
    
    parent_dir = os.path.dirname(save_dir) if os.path.dirname(save_dir) else "results"
    os.makedirs(parent_dir, exist_ok=True)
    cm = generate_confusion_matrix(model, testloader, device, classes, parent_dir)
    per_class_acc = calculate_per_class_accuracy(cm, classes, parent_dir)
    
    print(f"\nSearching for {num_failures} high-confidence failures...")
    count = 0
    failures = []

    with torch.no_grad():
        for images, labels in testloader:
            images, labels = images.to(device), labels.to(device)
            outputs = net(images)
            probs = F.softmax(outputs, dim=1)
            conf, preds = probs.max(1)

            for i in range(len(labels)):
                if preds[i] != labels[i] and conf[i] > 0.85:
                    img_denorm = data_module.denormalize(images[i].cpu().unsqueeze(0)).squeeze(0)
                    save_image(img_denorm, f"{save_dir}/failure_{count}_img.png")
                    
                    plt.figure(figsize=(6, 6))
                    img_np = np.transpose(img_denorm.numpy(), (1, 2, 0))
                    img_np = np.clip(img_np, 0, 1)
                    plt.imshow(img_np)
                    plt.title(
                        f"Failure {count}\nGT: {classes[labels[i]]}\n"
                        f"Pred: {classes[preds[i]]} ({conf[i]:.2%})",
                        color='red', fontsize=11, fontweight='bold'
                    )
                    plt.axis('off')
                    plt.tight_layout()
                    plt.savefig(f"{save_dir}/failure_{count}_annotated.png", dpi=150)
                    plt.close()

                    print(f"  {count}: GT={classes[labels[i]]} | Pred={classes[preds[i]]} | Conf={conf[i]:.2%}")
                    failures.append((images[i].cpu(), labels[i].item(), preds[i].item(), conf[i].item()))
                    count += 1
                    if count >= num_failures:
                        break
            if count >= num_failures:
                break

    if count == 0:
        print(" No high-confidence failures found")
        return

    print("\nGenerating Grad-CAM...")
    try:
        gradcam = GradCAM(net)
        
        for idx, (img_tensor, gt, pred, conf) in enumerate(failures):
            input_tensor = img_tensor.to(device).unsqueeze(0)
            input_tensor.requires_grad_(True)
            cam = gradcam.generate(input_tensor, pred)
            
            from scipy.ndimage import zoom
            h, w = input_tensor.shape[2], input_tensor.shape[3]
            if cam.shape[0] != h or cam.shape[1] != w:
                cam = zoom(cam, (h/cam.shape[0], w/cam.shape[1]), order=1)
            
            img_denorm = data_module.denormalize(input_tensor.detach().cpu().squeeze(0))
            img_np = np.clip(img_denorm.numpy().transpose(1, 2, 0), 0, 1)
            
            plt.figure(figsize=(7, 7))
            plt.imshow(img_np)
            plt.imshow(cam, cmap='jet', alpha=0.5)
            plt.title(f"Grad-CAM {idx}\nFocuses: {classes[pred]} | Should be: {classes[gt]}", 
                     fontsize=11, fontweight='bold')
            plt.axis('off')
            plt.colorbar(label='Activation', fraction=0.046)
            plt.tight_layout()
            plt.savefig(f"{save_dir}/failure_{idx}_gradcam.png", dpi=150)
            plt.close()
    except Exception as e:
        print(f"Grad-CAM failed: {e}")

    print(f"\nFailure analysis complete! Saved to {save_dir}/")