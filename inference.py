
import os
import argparse
import random
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from data import CIFAR10Data
from model import CIFARModel

# Define Classes explicitly or import if available (main.py defines them)
CLASSES = ['plane', 'car', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck']

def load_model(model_type, checkpoint_path, use_dropout=False, device='cpu'):
    print(f"Loading {model_type} model from {checkpoint_path}...")
    
    # Initialize model wrapper
    model_wrapper = CIFARModel(model_type=model_type, device=device, use_dropout=use_dropout)
    model = model_wrapper.get_model()
    
    # Load weights
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")
        
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Handle DataParallel state dict if necessary
    state_dict = checkpoint
    if 'net' in checkpoint:
        state_dict = checkpoint['net']
    elif isinstance(checkpoint, dict):
         state_dict = checkpoint # Assuming it's the state dict itself if 'net' key missing
         

    # If the model was saved with DataParallel, keys might have 'module.' prefix
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
            
    # Load into the underlying model (unwrap DataParallel if needed)
    if isinstance(model, torch.nn.DataParallel):
        model.module.load_state_dict(new_state_dict)
    else:
        model.load_state_dict(new_state_dict)
        
    model.eval()
    return model

def run_inference(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # 1. Load Data
    data_module = CIFAR10Data()
    _, _, testloader = data_module.get_loaders()
    testset = testloader.dataset
    
    # 2. Select Model Configuration
    if args.improved:
        ckpt_path = './checkpoint/ckpt_improved_early.pth'
        use_dropout = True
        model_name = "Improved (Dropout)"
    else:
        ckpt_path = './checkpoint/ckpt_baseline_early.pth'
        use_dropout = False
        model_name = "Baseline"
        
    # Fallback to non-early checkpoint if early one doesn't exist
    if not os.path.exists(ckpt_path):
        fallback = ckpt_path.replace('_early.pth', '.pth')
        if os.path.exists(fallback):
            print(f"Warning: {ckpt_path} not found. Using {fallback} instead.")
            ckpt_path = fallback
            
    # 3. Load Model
    try:
        model = load_model(args.model_type, ckpt_path, use_dropout, device)
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # 4. Pick Random Images
    indices = random.sample(range(len(testset)), args.num_images)
    
    print("\n" + "="*60)
    print(f"INFERENCE RESULTS — {model_name}")
    print("="*60)
    
    fig, axes = plt.subplots(1, args.num_images, figsize=(15, 3))
    if args.num_images == 1:
        axes = [axes]
        
    for i, idx in enumerate(indices):
        image, label = testset[idx]
        image_input = image.unsqueeze(0).to(device)
        
        # Inference
        with torch.no_grad():
            output = model(image_input)
            probs = F.softmax(output, dim=1)
            conf, pred = probs.max(1)
            
        pred_idx = pred.item()
        conf_score = conf.item()
        gt_class = CLASSES[label]
        pred_class = CLASSES[pred_idx]
        
        # Text Output
        status = "✅" if pred_idx == label else "❌"
        print(f"Image {idx}: GT={gt_class:<10} Pred={pred_class:<10} Conf={conf_score:.2%} {status}")
        
        # Visualization
        img_denorm = data_module.denormalize(image.unsqueeze(0)).squeeze(0)
        img_np = np.clip(img_denorm.permute(1, 2, 0).numpy(), 0, 1)
        
        ax = axes[i]
        ax.imshow(img_np)
        color = 'green' if pred_idx == label else 'red'
        ax.set_title(f"GT: {gt_class}\nPred: {pred_class}\n({conf_score:.1%})", 
                     color=color, fontsize=10, fontweight='bold')
        ax.axis('off')

    plt.tight_layout()
    
    if args.save:
        save_path = "inference_results.png"
        plt.savefig(save_path)
        print(f"\nPlot saved to {save_path}")
    else:
        print("\nPlot not saved (use --save to save)")
        # If running in a notebook or supportive environment, plt.show() would work
        # plt.show() 

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Random Inference Script')
    parser.add_argument('--model_type', type=str, default='resnet18', 
                        choices=['resnet18', 'resnet34', 'lenet'], help='Model architecture')
    parser.add_argument('--improved', action='store_true', 
                        help='Use the improved model (with dropout) instead of baseline')
    parser.add_argument('--num_images', type=int, default=5, 
                        help='Number of images to infer')
    parser.add_argument('--save', action='store_true', 
                        help='Save the output plot to inference_results.png')
    
    args = parser.parse_args()
    run_inference(args)
