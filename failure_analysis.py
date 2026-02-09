import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import os
from torchvision.utils import save_image

class GradCAM:
    def __init__(self, model, target_layer_name="conv2"):
        self.model = model
        self.target_layer_name = target_layer_name
        self.activations = None
        self.gradients = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        target_layer = dict(self.model.named_modules())[self.target_layer_name]
        target_layer.register_forward_hook(forward_hook)
        target_layer.register_backward_hook(backward_hook)

    def generate(self, input_tensor, target_class):
        self.model.eval()
        input_tensor.requires_grad_(True)
        output = self.model(input_tensor)
        
        self.model.zero_grad()
        output[0, target_class].backward(retain_graph=True)
        
        weights = torch.mean(self.gradients, dim=[2, 3], keepdim=True)
        cam = torch.relu(torch.sum(weights * self.activations, dim=1)).squeeze(0)
        cam = cam.cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam

def run_failure_analysis(model, testloader, device, data_module, save_dir="results/failures"):
    os.makedirs(save_dir, exist_ok=True)
    
    # Handle DataParallel
    if hasattr(model, 'module'):
        net = model.module
    else:
        net = model
    
    net.eval()
    classes = ['plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
    count = 0
    failures = []

    # Step 1: High-confidence failures collect karo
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
                    
                    plt.figure(figsize=(5,5))
                    plt.imshow(np.transpose(img_denorm.numpy(), (1,2,0)))
                    plt.title(f"GT: {classes[labels[i]]}\nPred: {classes[preds[i]]}\nConf: {conf[i]:.2f}", color='red')
                    plt.axis('off')
                    plt.savefig(f"{save_dir}/failure_{count}_annotated.png")
                    plt.close()

                    print(f"Failure {count}: GT={classes[labels[i]]} | Pred={classes[preds[i]]} | Conf={conf[i]:.2f}")
                    
                    failures.append((images[i].cpu(), labels[i].item(), preds[i].item(), conf[i].item()))
                    count += 1
                    if count >= 3:
                        break
            if count >= 3:
                break

    # Step 2: Grad-CAM generate karo
    gradcam = GradCAM(net, target_layer_name="conv2")
    
    for idx, (img_tensor, gt, pred, conf) in enumerate(failures):
        input_tensor = img_tensor.to(device).unsqueeze(0).requires_grad_(True)
        cam = gradcam.generate(input_tensor, pred)
        
        img_denorm = data_module.denormalize(input_tensor.detach().cpu().squeeze(0)).numpy().transpose(1, 2, 0)
        
        plt.figure(figsize=(5,5))
        plt.imshow(img_denorm)
        plt.imshow(cam, cmap='jet', alpha=0.6)
        plt.title(f"Grad-CAM - Failure {idx} (Nilesh)")
        plt.axis('off')
        plt.savefig(f"{save_dir}/failure_{idx}_gradcam.png")
        plt.close()

    print(f"\nNilesh: {count} failure cases + Grad-CAM maps saved successfully in results/failures/")