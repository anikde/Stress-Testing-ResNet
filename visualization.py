import matplotlib.pyplot as plt
import os


class Visualizer:
    def __init__(self, save_dir="results"):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

        self.train_loss = []
        self.test_loss  = []
        self.train_acc  = []
        self.test_acc   = []

    def update(self, tr_loss, tr_acc, te_loss, te_acc):
        if tr_loss is not None:
            self.train_loss.append(tr_loss)
            self.train_acc.append(tr_acc)
        if te_loss is not None:
            self.test_loss.append(te_loss)
            self.test_acc.append(te_acc)

    def plot(self):
        if len(self.train_loss) == 0:
            print("Warning: nothing to plot yet.")
            return

        epochs = range(1, len(self.train_loss) + 1)

        # ---------- Loss curve (separate file) ----------
        plt.figure(figsize=(10, 6))
        plt.plot(epochs, self.train_loss, 'b-o', label="Train Loss",
                 linewidth=2, markersize=4)
        plt.plot(epochs, self.test_loss,  'r-s', label="Test Loss",
                 linewidth=2, markersize=4)
        plt.title("Training and Test Loss Curves", fontsize=14, fontweight='bold')
        plt.xlabel("Epochs", fontsize=12)
        plt.ylabel("Loss",   fontsize=12)
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3, linestyle='--')
        plt.tight_layout()
        plt.savefig(f"{self.save_dir}/loss_curve.png", dpi=150, bbox_inches='tight')
        plt.close()       

        # ---------- Accuracy curve (separate file) ----------
        plt.figure(figsize=(10, 6))
        plt.plot(epochs, self.train_acc, 'b-o', label="Train Accuracy",
                 linewidth=2, markersize=4)
        plt.plot(epochs, self.test_acc,  'r-s', label="Test Accuracy",
                 linewidth=2, markersize=4)
        plt.title("Training and Test Accuracy Curves", fontsize=14, fontweight='bold')
        plt.xlabel("Epochs",       fontsize=12)
        plt.ylabel("Accuracy (%)", fontsize=12)
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3, linestyle='--')
        plt.ylim(0, 100)
        plt.tight_layout()
        plt.savefig(f"{self.save_dir}/accuracy_curve.png", dpi=150, bbox_inches='tight')
        plt.close()

        # ---------- Combined subplot (single PNG) ----------
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

        ax1.plot(epochs, self.train_loss, 'b-o', label="Train Loss",
                 linewidth=2, markersize=4)
        ax1.plot(epochs, self.test_loss,  'r-s', label="Test Loss",
                 linewidth=2, markersize=4)
        ax1.set_title("Loss Curves",  fontsize=12, fontweight='bold')
        ax1.set_xlabel("Epochs"); ax1.set_ylabel("Loss")
        ax1.legend(); ax1.grid(True, alpha=0.3, linestyle='--')

        ax2.plot(epochs, self.train_acc, 'b-o', label="Train Accuracy",
                 linewidth=2, markersize=4)
        ax2.plot(epochs, self.test_acc,  'r-s', label="Test Accuracy",
                 linewidth=2, markersize=4)
        ax2.set_title("Accuracy Curves", fontsize=12, fontweight='bold')
        ax2.set_xlabel("Epochs"); ax2.set_ylabel("Accuracy (%)")
        ax2.legend(); ax2.grid(True, alpha=0.3, linestyle='--')
        ax2.set_ylim(0, 100)

        plt.tight_layout()
        plt.savefig(f"{self.save_dir}/combined_curves.png", dpi=150, bbox_inches='tight')
        plt.close()

        print(f"Curves saved → {self.save_dir}/loss_curve.png  "
              f"| accuracy_curve.png  | combined_curves.png")

    def save_metrics(self):
        if len(self.train_loss) == 0:
            return

        best_acc   = max(self.test_acc)
        best_epoch = self.test_acc.index(best_acc) + 1
        gap        = self.train_acc[-1] - self.test_acc[-1]

        with open(f"{self.save_dir}/training_metrics.txt", 'w') as f:
            f.write("=" * 60 + "\n")
            f.write("TRAINING METRICS SUMMARY\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Total epochs trained : {len(self.train_loss)}\n\n")

            f.write("FINAL EPOCH:\n")
            f.write(f"  Train Loss : {self.train_loss[-1]:.4f}\n")
            f.write(f"  Test  Loss : {self.test_loss[-1]:.4f}\n")
            f.write(f"  Train Acc  : {self.train_acc[-1]:.2f}%\n")
            f.write(f"  Test  Acc  : {self.test_acc[-1]:.2f}%\n\n")

            f.write("BEST TEST PERFORMANCE:\n")
            f.write(f"  Best Test Acc : {best_acc:.2f}%\n")
            f.write(f"  At Epoch      : {best_epoch}\n\n")

            f.write("OVERFITTING CHECK:\n")
            f.write(f"  Train-Test Gap : {gap:.2f}%\n")
            if gap > 10:
                f.write("  Status : Possible overfitting\n")
            elif gap > 5:
                f.write("  Status : Slight overfitting\n")
            else:
                f.write("  Status : Well-generalized\n")
            f.write("\n" + "=" * 60 + "\n")

        print(f"Metrics saved → {self.save_dir}/training_metrics.txt")

    def get_best_accuracy(self):
        return max(self.test_acc) if self.test_acc else 0.0

    def get_final_metrics(self):
        if not self.train_loss:
            return None
        return {
            'train_loss'   : self.train_loss[-1],
            'test_loss'    : self.test_loss[-1],
            'train_acc'    : self.train_acc[-1],
            'test_acc'     : self.test_acc[-1],
            'best_test_acc': max(self.test_acc),
            'total_epochs' : len(self.train_loss),
        }
