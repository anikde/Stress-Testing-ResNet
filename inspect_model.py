

import torch
import torch.nn as nn
from model import CIFARModel

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def inspect_single_model(model_type, use_dropout, name):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Initialize model
    model_wrapper = CIFARModel(model_type=model_type, device=device, use_dropout=use_dropout)
    model = model_wrapper.get_model()
    
    print(f"\n{'='*90}")
    print(f"Model Architecture: {name} ({model_type.upper()})")
    print(f"{'='*90}")
    print(f"{'Layer Name':<40} {'Input Shape':<20} {'Output Shape':<20} {'Param #':<10}")
    print("-" * 90)
    
    total_params = 0
    hooks = []
    layer_info = []
    
    def hook_fn(module, input, output):
        class_name = str(module.__class__.__name__)
        
        # Calculate parameters for this layer
        params = 0
        if hasattr(module, "weight") and hasattr(module.weight, "numel"):
            params += module.weight.numel()
        if hasattr(module, "bias") and hasattr(module.bias, "numel") and module.bias is not None:
            params += module.bias.numel()
            
        layer_info.append({
            "name": class_name,
            "input_shape": tuple(input[0].shape),
            "output_shape": tuple(output.shape),
            "params": params
        })

    # Register hooks on leaf modules (Conv, Linear, BN, Pool, Dropout)
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear, nn.BatchNorm2d, 
                               nn.MaxPool2d, nn.AdaptiveAvgPool2d, nn.AvgPool2d, nn.Dropout)):
            hooks.append(module.register_forward_hook(hook_fn))
            
    # Dummy forward pass
    dummy_input = torch.zeros(1, 3, 32, 32).to(device)
    try:
        model(dummy_input)
    except Exception as e:
        print(f"Error during forward pass: {e}")
    finally:
        for h in hooks:
            h.remove()
            
    # Print table
    for info in layer_info:
        input_shape_str = str(list(info['input_shape']))
        output_shape_str = str(list(info['output_shape']))
        print(f"{info['name']:<40} {input_shape_str:<20} {output_shape_str:<20} {info['params']:<10}")
        total_params += info['params']
        
    print("-" * 90)
    print(f"Total Trainable Params (Calculated via hooks): {total_params:,}")
    print(f"Total Trainable Params (verified via model.parameters()): {count_parameters(model):,}")
    print("=" * 90)

def inspect_model(model_type='resnet18'):
    print(f"Inspecting architectures for base type: {model_type}")
    
    # Check Baseline
    inspect_single_model(model_type, use_dropout=False, name="Baseline Model")

    # Check Improved
    inspect_single_model(model_type, use_dropout=True,  name="Improved Model (+Dropout)")

if __name__ == "__main__":
    inspect_model()
