import torch
import torch.nn as nn
import numpy as np
import os


class ConstraintModifier:

    @staticmethod
    def increase_weight_decay(optimizer, new_weight_decay=1e-3):
        for pg in optimizer.param_groups:
            pg['weight_decay'] = new_weight_decay
        print(f"Weight decay set to {new_weight_decay}")
        return optimizer

    @staticmethod
    def add_label_smoothing(smoothing=0.1):
        class LabelSmoothingCE(nn.Module):
            def __init__(self, eps):
                super().__init__()
                self.eps = eps

            def forward(self, pred, target):
                n = pred.size(-1)
                log_p = pred.log_softmax(dim=-1)
                with torch.no_grad():
                    dist = torch.zeros_like(log_p).fill_(self.eps / (n - 1))
                    dist.scatter_(1, target.unsqueeze(1), 1.0 - self.eps)
                return (-dist * log_p).sum(dim=-1).mean()

        criterion = LabelSmoothingCE(smoothing)
        print(f"Label smoothing criterion created (eps={smoothing})")
        return criterion

class ConstraintComparator:

    def __init__(self, baseline_model, improved_model, device):

        self.baseline = baseline_model
        self.improved = improved_model
        self.device   = device

    def compare_on_testset(self, testloader, classes=None):

        if classes is None:
            classes = ['plane', 'car', 'bird', 'cat', 'deer',
                       'dog', 'frog', 'horse', 'ship', 'truck']

        print("\n" + "=" * 70)
        print("CONSTRAINED IMPROVEMENT — COMPARISON")
        print("Modification: Dropout (p=0.3) before final Linear layer")
        print("=" * 70)

        print("\n[1/2] Baseline model ...")
        base_res = self._eval_model(self.baseline, testloader)

        print("[2/2] Improved model (+ Dropout) ...")
        impr_res = self._eval_model(self.improved, testloader)

        comp = {
            'baseline_accuracy'  : base_res['accuracy'],
            'improved_accuracy'  : impr_res['accuracy'],
            'accuracy_change'    : impr_res['accuracy'] - base_res['accuracy'],
            'baseline_per_class' : base_res['per_class_acc'],
            'improved_per_class' : impr_res['per_class_acc'],
            'per_class_changes'  : impr_res['per_class_acc'] - base_res['per_class_acc'],
            'classes'            : classes,
        }

        self._print_comparison(comp, classes)
        return comp

    def _eval_model(self, model, testloader):
        model.eval()
        correct       = 0
        total         = 0
        class_correct = [0] * 10
        class_total   = [0] * 10

        with torch.no_grad():
            for images, labels in testloader:
                images, labels = images.to(self.device), labels.to(self.device)
                _, predicted = model(images).max(1)

                total   += labels.size(0)
                correct += predicted.eq(labels).sum().item()

                for i in range(len(labels)):
                    lbl = labels[i].item()
                    class_correct[lbl] += (predicted[i] == labels[i]).item()
                    class_total[lbl]   += 1

        accuracy      = 100. * correct / total
        per_class_acc = np.array([
            100. * class_correct[i] / class_total[i] for i in range(10)
        ])
        print(f"  Accuracy: {accuracy:.2f}%")
        return {'accuracy': accuracy, 'per_class_acc': per_class_acc}

    def _print_comparison(self, comp, classes):
        print("\n" + "=" * 70)
        print("RESULTS")
        print("=" * 70)
        print(f"\n  Baseline Accuracy : {comp['baseline_accuracy']:.2f}%")
        print(f"  Improved Accuracy : {comp['improved_accuracy']:.2f}%")
        print(f"  Change            : {comp['accuracy_change']:+.2f}%\n")

        print(f"  {'Class':<12} {'Baseline':>10} {'Improved':>10} {'Change':>10}")
        print("  " + "-" * 50)
        for i, cls in enumerate(classes):
            print(f"  {cls:<12} {comp['baseline_per_class'][i]:>8.2f}%  "
                  f"{comp['improved_per_class'][i]:>8.2f}%  "
                  f"{comp['per_class_changes'][i]:>+8.2f}%")
        print("=" * 70)

    def save_comparison(self, comparison, classes=None,
                        save_path="results/constraint_comparison.txt"):
        if classes is None:
            classes = comparison.get('classes',
                      ['plane', 'car', 'bird', 'cat', 'deer',
                       'dog', 'frog', 'horse', 'ship', 'truck'])

        parent = os.path.dirname(save_path)
        if parent:
            os.makedirs(parent, exist_ok=True)

        with open(save_path, 'w') as f:
            f.write("=" * 70 + "\n")
            f.write("CONSTRAINED IMPROVEMENT — COMPARISON REPORT\n")
            f.write("=" * 70 + "\n\n")

            f.write("MODIFICATION (single change only):\n")
            f.write("  Dropout (p=0.3) inserted before the final Linear layer\n\n")

            f.write("OVERALL ACCURACY:\n")
            f.write(f"  Baseline : {comparison['baseline_accuracy']:.2f}%\n")
            f.write(f"  Improved : {comparison['improved_accuracy']:.2f}%\n")
            f.write(f"  Change   : {comparison['accuracy_change']:+.2f}%\n\n")

            f.write("PER-CLASS:\n")
            f.write(f"  {'Class':<12} {'Baseline':>10} {'Improved':>10} {'Change':>10}\n")
            f.write("  " + "-" * 50 + "\n")
            for i, cls in enumerate(classes):
                f.write(f"  {cls:<12} {comparison['baseline_per_class'][i]:>8.2f}%  "
                        f"{comparison['improved_per_class'][i]:>8.2f}%  "
                        f"{comparison['per_class_changes'][i]:>+8.2f}%\n")

            f.write("\nANALYSIS:\n")
            chg = comparison['accuracy_change']
            if chg > 0:
                f.write("  + Dropout reduced overfitting → overall accuracy improved.\n")
            elif chg < 0:
                f.write("  - Trade-off observed: accuracy dropped slightly.\n")
                f.write("    Possible reasons: dropout rate too high, or the\n")
                f.write("    baseline was already well-regularised.\n")
            else:
                f.write("  Dropout had negligible effect on overall accuracy.\n")

            f.write("\n" + "=" * 70 + "\n")

        print(f"Comparison saved → {save_path}")