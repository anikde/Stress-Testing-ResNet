import torch
import torch.nn as nn
import copy
import os


class ConstraintModifier:
  
    
    @staticmethod
    def add_dropout(model, dropout_rate=0.3, target_layer='before_classifier'):
       
        modified_model = copy.deepcopy(model)
        
        if hasattr(modified_model, 'module'):
            base_model = modified_model.module
        else:
            base_model = modified_model
        
        if target_layer == 'before_classifier':
            for name, module in base_model.named_children():
                if isinstance(module, nn.Linear):
                    setattr(base_model, name, 
                           nn.Sequential(
                               nn.Dropout(p=dropout_rate),
                               module
                           ))
                    print(f"✓ Added Dropout (p={dropout_rate}) before layer: {name}")
                    break
        
        return modified_model

    @staticmethod
    def increase_weight_decay(optimizer, new_weight_decay=1e-3):
    
        for param_group in optimizer.param_groups:
            param_group['weight_decay'] = new_weight_decay
        
        print(f" Weight decay increased to {new_weight_decay}")
        return optimizer

    @staticmethod
    def add_label_smoothing(criterion, smoothing=0.1):
     
        class LabelSmoothingCrossEntropy(nn.Module):
            def __init__(self, smoothing=0.1):
                super().__init__()
                self.smoothing = smoothing
                self.confidence = 1.0 - smoothing

            def forward(self, pred, target):
                pred = pred.log_softmax(dim=-1)
                with torch.no_grad():
                    true_dist = torch.zeros_like(pred)
                    true_dist.fill_(self.smoothing / (pred.size(-1) - 1))
                    true_dist.scatter_(1, target.data.unsqueeze(1), self.confidence)
                return torch.mean(torch.sum(-true_dist * pred, dim=-1))
        
        new_criterion = LabelSmoothingCrossEntropy(smoothing=smoothing)
        print(f"✓ Label smoothing added (ε={smoothing})")
        return new_criterion


class ConstraintComparator:

    
    def __init__(self, baseline_model, improved_model, device):
   
        self.baseline = baseline_model
        self.improved = improved_model
        self.device = device

    def compare_on_testset(self, testloader, classes=None):
    
        if classes is None:
            classes = ['plane', 'car', 'bird', 'cat', 'deer', 
                      'dog', 'frog', 'horse', 'ship', 'truck']
        
        print("\n" + "="*70)
        print("COMPARING BASELINE vs IMPROVED MODEL")
        print("="*70)
        
        print("\n[1/2] Evaluating Baseline Model...")
        baseline_results = self._evaluate_model(self.baseline, testloader)
        
        print("\n[2/2] Evaluating Improved Model...")
        improved_results = self._evaluate_model(self.improved, testloader)
        
        comparison = {
            'baseline_accuracy': baseline_results['accuracy'],
            'improved_accuracy': improved_results['accuracy'],
            'accuracy_change': improved_results['accuracy'] - baseline_results['accuracy'],
            'baseline_per_class': baseline_results['per_class_acc'],
            'improved_per_class': improved_results['per_class_acc'],
            'per_class_changes': improved_results['per_class_acc'] - baseline_results['per_class_acc']
        }
        
        self._print_comparison(comparison, classes)
        
        return comparison

    def _evaluate_model(self, model, testloader):
        model.eval()
        correct = 0
        total = 0
        class_correct = [0] * 10
        class_total = [0] * 10
        
        with torch.no_grad():
            for images, labels in testloader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = model(images)
                _, predicted = outputs.max(1)
                
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
                for i in range(len(labels)):
                    label = labels[i].item()
                    class_correct[label] += (predicted[i] == labels[i]).item()
                    class_total[label] += 1
        
        import numpy as np
        accuracy = 100. * correct / total
        per_class_acc = np.array([100. * class_correct[i] / class_total[i] for i in range(10)])
        
        return {
            'accuracy': accuracy,
            'per_class_acc': per_class_acc
        }

    def _print_comparison(self, comp, classes):
        print("\n" + "="*70)
        print("COMPARISON RESULTS")
        print("="*70)
        
        print(f"\nOverall Accuracy:")
        print(f"  Baseline:  {comp['baseline_accuracy']:.2f}%")
        print(f"  Improved:  {comp['improved_accuracy']:.2f}%")
        print(f"  Change:    {comp['accuracy_change']:+.2f}%")
        
        print(f"\nPer-Class Changes:")
        print(f"{'Class':<12} {'Baseline':<10} {'Improved':<10} {'Change'}")
        print("-"*70)
        
        for i, cls in enumerate(classes):
            print(f"{cls:<12} {comp['baseline_per_class'][i]:>6.2f}%   "
                  f"{comp['improved_per_class'][i]:>6.2f}%   "
                  f"{comp['per_class_changes'][i]:>+6.2f}%")
        
        print("\n" + "="*70)

    def save_comparison(self, comparison, classes, save_path="results/constraint_comparison.txt"):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        with open(save_path, 'w') as f:
            f.write("="*70 + "\n")
            f.write("CONSTRAINED IMPROVEMENT COMPARISON\n")
            f.write("="*70 + "\n\n")
            
            f.write("MODIFICATION: Single Dropout Layer (p=0.3)\n\n")
            
            f.write("OVERALL ACCURACY:\n")
            f.write(f"  Baseline:  {comparison['baseline_accuracy']:.2f}%\n")
            f.write(f"  Improved:  {comparison['improved_accuracy']:.2f}%\n")
            f.write(f"  Change:    {comparison['accuracy_change']:+.2f}%\n\n")
            
            f.write("PER-CLASS COMPARISON:\n")
            f.write(f"{'Class':<12} {'Baseline':<10} {'Improved':<10} {'Change'}\n")
            f.write("-"*70 + "\n")
            
            for i, cls in enumerate(classes):
                f.write(f"{cls:<12} {comparison['baseline_per_class'][i]:>6.2f}%   "
                       f"{comparison['improved_per_class'][i]:>6.2f}%   "
                       f"{comparison['per_class_changes'][i]:>+6.2f}%\n")
            
            f.write("\n" + "="*70 + "\n")
            
            # Analysis
            f.write("ANALYSIS:\n")
            f.write("-"*70 + "\n")
            
            if comparison['accuracy_change'] > 0:
                f.write(" Improvement successful - accuracy increased\n")
                f.write("  Regularization reduced overfitting\n")
            elif comparison['accuracy_change'] < 0:
                f.write(" Trade-off observed - accuracy decreased\n")
                f.write("  Possible causes:\n")
                f.write("  - Dropout rate too high\n")
                f.write("  - Model was not overfitting significantly\n")
                f.write("  - Increased robustness at cost of accuracy\n")
            else:
                f.write("→ Minimal impact on overall accuracy\n")
            
            f.write("\n" + "="*70 + "\n")
        
        print(f"\n Comparison saved to {save_path}")


# ==================== QUICK USAGE EXAMPLES ====================

def example_dropout_improvement(baseline_model):
    improved_model = ConstraintModifier.add_dropout(
        baseline_model, 
        dropout_rate=0.3,
        target_layer='before_classifier'
    )
    return improved_model


def example_compare_models(baseline_model, improved_model, testloader, device):
    comparator = ConstraintComparator(baseline_model, improved_model, device)
    comparison = comparator.compare_on_testset(testloader)
    comparator.save_comparison(comparison, 
                               ['plane', 'car', 'bird', 'cat', 'deer', 
                                'dog', 'frog', 'horse', 'ship', 'truck'])
    return comparison