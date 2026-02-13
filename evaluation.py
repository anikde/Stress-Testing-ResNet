import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import precision_recall_fscore_support
import os


class ModelEvaluator:

    def __init__(self, model, device, classes=None):
        self.model  = model
        self.device = device
        self.classes = (classes if classes is not None
                        else ['plane', 'car', 'bird', 'cat', 'deer',
                              'dog', 'frog', 'horse', 'ship', 'truck'])
        self.num_classes = len(self.classes)

    def evaluate(self, testloader, verbose=True):
        self.model.eval()

        all_preds, all_labels, all_probs = [], [], []
        correct = total = 0

        with torch.no_grad():
            for images, labels in testloader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                probs   = F.softmax(outputs, dim=1)
                _, predicted = outputs.max(1)

                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())

                total   += labels.size(0)
                correct += predicted.eq(labels).sum().item()

        all_preds  = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_probs  = np.array(all_probs)

        accuracy = 100. * correct / total

        prec, rec, f1, sup = precision_recall_fscore_support(
            all_labels, all_preds,
            average=None, labels=range(self.num_classes)
        )
        m_prec, m_rec, m_f1, _ = precision_recall_fscore_support(
            all_labels, all_preds, average='macro'
        )
        w_prec, w_rec, w_f1, _ = precision_recall_fscore_support(
            all_labels, all_preds, average='weighted'
        )

        results = dict(
            accuracy=accuracy,
            per_class_precision=prec,
            per_class_recall=rec,
            per_class_f1=f1,
            per_class_support=sup,
            macro_precision=m_prec, macro_recall=m_rec, macro_f1=m_f1,
            weighted_precision=w_prec, weighted_recall=w_rec, weighted_f1=w_f1,
            predictions=all_preds,
            labels=all_labels,
            probabilities=all_probs,
        )

        if verbose:
            self._print_results(results)

        return results

    def _print_results(self, r):
        print("\n" + "=" * 70)
        print("MODEL EVALUATION RESULTS")
        print("=" * 70)
        print(f"\nOverall Accuracy : {r['accuracy']:.2f}%")
        print(f"\nMacro   → P: {r['macro_precision']:.4f}  "
              f"R: {r['macro_recall']:.4f}  F1: {r['macro_f1']:.4f}")
        print(f"Weighted→ P: {r['weighted_precision']:.4f}  "
              f"R: {r['weighted_recall']:.4f}  F1: {r['weighted_f1']:.4f}")
        print(f"\n{'Class':<12} {'Prec':>8} {'Rec':>8} {'F1':>8} {'Support':>8}")
        print("-" * 50)
        for i, cls in enumerate(self.classes):
            print(f"{cls:<12} {r['per_class_precision'][i]:>8.4f} "
                  f"{r['per_class_recall'][i]:>8.4f} "
                  f"{r['per_class_f1'][i]:>8.4f} "
                  f"{r['per_class_support'][i]:>8d}")
        print("=" * 70)

    def save_results(self, results, save_path="results/evaluation.txt"):
        parent = os.path.dirname(save_path)
        if parent:
            os.makedirs(parent, exist_ok=True)

        with open(save_path, 'w') as f:
            r = results
            f.write("=" * 70 + "\n")
            f.write("MODEL EVALUATION REPORT\n")
            f.write("=" * 70 + "\n\n")
            f.write(f"Overall Accuracy: {r['accuracy']:.2f}%\n\n")

            f.write("MACRO AVERAGES:\n")
            f.write(f"  Precision : {r['macro_precision']:.4f}\n")
            f.write(f"  Recall    : {r['macro_recall']:.4f}\n")
            f.write(f"  F1-Score  : {r['macro_f1']:.4f}\n\n")

            f.write("WEIGHTED AVERAGES:\n")
            f.write(f"  Precision : {r['weighted_precision']:.4f}\n")
            f.write(f"  Recall    : {r['weighted_recall']:.4f}\n")
            f.write(f"  F1-Score  : {r['weighted_f1']:.4f}\n\n")

            f.write("PER-CLASS:\n")
            f.write(f"{'Class':<12} {'Prec':>8} {'Rec':>8} {'F1':>8} {'Support':>8}\n")
            f.write("-" * 50 + "\n")
            for i, cls in enumerate(self.classes):
                f.write(f"{cls:<12} {r['per_class_precision'][i]:>8.4f} "
                        f"{r['per_class_recall'][i]:>8.4f} "
                        f"{r['per_class_f1'][i]:>8.4f} "
                        f"{r['per_class_support'][i]:>8d}\n")
            f.write("\n" + "=" * 70 + "\n")

        print(f"Evaluation saved → {save_path}")

    def find_misclassified_samples(self, testloader,
                                   num_samples=10,
                                   confidence_threshold=None):
        self.model.eval()
        misclassified = []

        with torch.no_grad():
            for images, labels in testloader:
                images, labels = images.to(self.device), labels.to(self.device)
                probs = F.softmax(self.model(images), dim=1)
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
        corr_conf, incorr_conf = [], []

        with torch.no_grad():
            for images, labels in testloader:
                images, labels = images.to(self.device), labels.to(self.device)
                probs = F.softmax(self.model(images), dim=1)
                conf, preds = probs.max(1)
                for i in range(len(labels)):
                    (corr_conf if preds[i] == labels[i] else incorr_conf).append(conf[i].item())

        c = np.array(corr_conf)
        w = np.array(incorr_conf)
        return dict(correct_mean=c.mean(),   correct_std=c.std(),
                    incorrect_mean=w.mean(), incorrect_std=w.std(),
                    correct_confidences=c,   incorrect_confidences=w)


def quick_evaluate(model, testloader, device, save_dir="results"):
    evaluator = ModelEvaluator(model, device)
    results   = evaluator.evaluate(testloader, verbose=True)
    evaluator.save_results(results, os.path.join(save_dir, "evaluation.txt"))
    return results