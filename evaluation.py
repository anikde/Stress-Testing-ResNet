import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import classification_report, accuracy_score, precision_recall_fscore_support
import os

class ModelEvaluator:
    def __init__(self, model, device, classes=None):
        self.model = model
        self.device = device
        
        if classes is None:
            self.classes = ['plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
        else:
            self.classes = classes
        
        self.num_classes = len(self.classes)

    def evaluate(self, testloader, verbose=True):
      
        self.model.eval()
        
        all_preds = []
        all_labels = []
        all_probs = []
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in testloader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                probs = F.softmax(outputs, dim=1)
                _, predicted = outputs.max(1)
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
                
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)
        
        accuracy = 100. * correct / total
        
        precision, recall, f1, support = precision_recall_fscore_support(
            all_labels, all_preds, average=None, labels=range(self.num_classes)
        )
        
        macro_prec, macro_rec, macro_f1, _ = precision_recall_fscore_support(
            all_labels, all_preds, average='macro'
        )
        weighted_prec, weighted_rec, weighted_f1, _ = precision_recall_fscore_support(
            all_labels, all_preds, average='weighted'
        )
        
        results = {
            'accuracy': accuracy,
            'per_class_precision': precision,
            'per_class_recall': recall,
            'per_class_f1': f1,
            'per_class_support': support,
            'macro_precision': macro_prec,
            'macro_recall': macro_rec,
            'macro_f1': macro_f1,
            'weighted_precision': weighted_prec,
            'weighted_recall': weighted_rec,
            'weighted_f1': weighted_f1,
            'predictions': all_preds,
            'labels': all_labels,
            'probabilities': all_probs
        }
        
        if verbose:
            self._print_results(results)
        
        return results

    def _print_results(self, results):
        print("\n" + "="*70)
        print("MODEL EVALUATION RESULTS")
        print("="*70)
        
        print(f"\nOverall Accuracy: {results['accuracy']:.2f}%")
        print(f"\nMacro Metrics:")
        print(f"  Precision: {results['macro_precision']:.4f}")
        print(f"  Recall:    {results['macro_recall']:.4f}")
        print(f"  F1-Score:  {results['macro_f1']:.4f}")
        
        print(f"\nWeighted Metrics:")
        print(f"  Precision: {results['weighted_precision']:.4f}")
        print(f"  Recall:    {results['weighted_recall']:.4f}")
        print(f"  F1-Score:  {results['weighted_f1']:.4f}")
        
        print(f"\nPer-Class Metrics:")
        print(f"{'Class':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Support'}")
        print("-"*70)
        
        for i, cls in enumerate(self.classes):
            print(f"{cls:<12} {results['per_class_precision'][i]:>8.4f}    "
                  f"{results['per_class_recall'][i]:>8.4f}    "
                  f"{results['per_class_f1'][i]:>8.4f}    "
                  f"{results['per_class_support'][i]:>6d}")
        
        print("="*70)

    def save_results(self, results, save_path="results/evaluation.txt"):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        with open(save_path, 'w') as f:
            f.write("="*70 + "\n")
            f.write("MODEL EVALUATION REPORT\n")
            f.write("="*70 + "\n\n")
            
            f.write(f"Overall Accuracy: {results['accuracy']:.2f}%\n\n")
            
            f.write("MACRO AVERAGE METRICS:\n")
            f.write("-"*70 + "\n")
            f.write(f"  Precision: {results['macro_precision']:.4f}\n")
            f.write(f"  Recall:    {results['macro_recall']:.4f}\n")
            f.write(f"  F1-Score:  {results['macro_f1']:.4f}\n\n")
            
            f.write("WEIGHTED AVERAGE METRICS:\n")
            f.write("-"*70 + "\n")
            f.write(f"  Precision: {results['weighted_precision']:.4f}\n")
            f.write(f"  Recall:    {results['weighted_recall']:.4f}\n")
            f.write(f"  F1-Score:  {results['weighted_f1']:.4f}\n\n")
            
            f.write("PER-CLASS METRICS:\n")
            f.write("-"*70 + "\n")
            f.write(f"{'Class':<12} {'Prec':<8} {'Rec':<8} {'F1':<8} {'Support'}\n")
            f.write("-"*70 + "\n")
            
            for i, cls in enumerate(self.classes):
                f.write(f"{cls:<12} {results['per_class_precision'][i]:>6.4f}  "
                       f"{results['per_class_recall'][i]:>6.4f}  "
                       f"{results['per_class_f1'][i]:>6.4f}  "
                       f"{results['per_class_support'][i]:>6d}\n")
            
            f.write("\n" + "="*70 + "\n")
        
        print(f" Evaluation results saved to {save_path}")

    def find_misclassified_samples(self, testloader, num_samples=10, confidence_threshold=None):
       
        self.model.eval()
        misclassified = []
        
        with torch.no_grad():
            for images, labels in testloader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                probs = F.softmax(outputs, dim=1)
                conf, preds = probs.max(1)
                
                for i in range(len(labels)):
                    if preds[i] != labels[i]:
                        if confidence_threshold is None or conf[i] > confidence_threshold:
                            misclassified.append((
                                images[i].cpu(),
                                labels[i].item(),
                                preds[i].item(),
                                conf[i].item()
                            ))
                            
                            if len(misclassified) >= num_samples:
                                return misclassified
        
        return misclassified

    def calculate_confidence_stats(self, testloader):
 
        self.model.eval()
        
        correct_confidences = []
        incorrect_confidences = []
        
        with torch.no_grad():
            for images, labels in testloader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                probs = F.softmax(outputs, dim=1)
                conf, preds = probs.max(1)
                
                for i in range(len(labels)):
                    if preds[i] == labels[i]:
                        correct_confidences.append(conf[i].item())
                    else:
                        incorrect_confidences.append(conf[i].item())
        
        correct_conf = np.array(correct_confidences)
        incorrect_conf = np.array(incorrect_confidences)
        
        return {
            'correct_mean': correct_conf.mean(),
            'correct_std': correct_conf.std(),
            'incorrect_mean': incorrect_conf.mean(),
            'incorrect_std': incorrect_conf.std(),
            'correct_confidences': correct_conf,
            'incorrect_confidences': incorrect_conf
        }


def quick_evaluate(model, testloader, device, save_dir="results"):
    evaluator = ModelEvaluator(model, device)
    results = evaluator.evaluate(testloader, verbose=True)
    evaluator.save_results(results, f"{save_dir}/evaluation.txt")
    return results