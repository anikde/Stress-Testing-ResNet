import matplotlib.pyplot as plt
import os

class Visualizer:

    def __init__(self, save_dir="results"):

        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

        self.train_loss = []
        self.test_loss = []
        self.train_acc = []
        self.test_acc = []

    def update(self, tr_loss, tr_acc, te_loss, te_acc):
        if tr_loss is not None:
            self.train_loss.append(tr_loss)
            self.train_acc.append(tr_acc)
        
        if te_loss is not None:
            self.test_loss.append(te_loss)
            self.test_acc.append(te_acc)

    def plot(self):
        if len(self.train_loss) == 0:
            print("Warning: No training data to plot!")
            return
        
        epochs = range(1, len(self.train_loss) + 1)

        # ==================== LOSS CURVE ====================
        plt.figure(figsize=(10, 6))
        plt.plot(epochs, self.train_loss, 'b-', label="Train Loss", linewidth=2, marker='o', markersize=4)
        plt.plot(epochs, self.test_loss, 'r-', label="Test Loss", linewidth=2, marker='s', markersize=4)
        plt.title("Training and Test Loss Curves", fontsize=14, fontweight='bold')
        plt.xlabel("Epochs", fontsize=12)
        plt.ylabel("Loss", fontsize=12)
        plt.legend(fontsize=11, loc='best')
        plt.grid(True, alpha=0.3, linestyle='--')
        plt.tight_layout()
        plt.savefig(f"{self.save_dir}/loss_curve.png", dpi=150, bbox_inches='tight')
        plt.close()

        # ==================== ACCURACY CURVE ====================
        plt.figure(figsize=(10, 6))
        plt.plot(epochs, self.train_acc, 'b-', label="Train Accuracy", linewidth=2, marker='o', markersize=4)
        plt.plot(epochs, self.test_acc, 'r-', label="Test Accuracy", linewidth=2, marker='s', markersize=4)
        plt.title("Training and Test Accuracy Curves", fontsize=14, fontweight='bold')
        plt.xlabel("Epochs", fontsize=12)
        plt.ylabel("Accuracy (%)", fontsize=12)
        plt.legend(fontsize=11, loc='best')
        plt.grid(True, alpha=0.3, linestyle='--')
        plt.ylim(0, 100)
        plt.tight_layout()
        plt.savefig(f"{self.save_dir}/accuracy_curve.png", dpi=150, bbox_inches='tight')
        plt.close()

        # ==================== COMBINED PLOT ====================
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        ax1.plot(epochs, self.train_loss, 'b-', label="Train Loss", linewidth=2, marker='o', markersize=4)
        ax1.plot(epochs, self.test_loss, 'r-', label="Test Loss", linewidth=2, marker='s', markersize=4)
        ax1.set_title("Loss Curves", fontsize=12, fontweight='bold')
        ax1.set_xlabel("Epochs", fontsize=10)
        ax1.set_ylabel("Loss", fontsize=10)
        ax1.legend(fontsize=9)
        ax1.grid(True, alpha=0.3, linestyle='--')

        ax2.plot(epochs, self.train_acc, 'b-', label="Train Accuracy", linewidth=2, marker='o', markersize=4)
        ax2.plot(epochs, self.test_acc, 'r-', label="Test Accuracy", linewidth=2, marker='s', markersize=4)
        ax2.set_title("Accuracy Curves", fontsize=12, fontweight='bold')
        ax2.set_xlabel("Epochs", fontsize=10)
        ax2.set_ylabel("Accuracy (%)", fontsize=10)
        ax2.legend(fontsize=9)
        ax2.grid(True, alpha=0.3, linestyle='--')
        ax2.set_ylim(0, 100)

        plt.tight_layout()
        plt.savefig(f"{self.save_dir}/combined_curves.png", dpi=150, bbox_inches='tight')
        plt.close()

        print(f"✓ Training curves saved:")
        print(f"  - {self.save_dir}/loss_curve.png")
        print(f"  - {self.save_dir}/accuracy_curve.png")
        print(f"  - {self.save_dir}/combined_curves.png")

    def save_metrics(self):
        if len(self.train_loss) == 0:
            print("Warning: No metrics to save!")
            return
        
        with open(f"{self.save_dir}/training_metrics.txt", 'w') as f:
            f.write("="*60 + "\n")
            f.write("TRAINING METRICS SUMMARY\n")
            f.write("="*60 + "\n\n")
            
            f.write(f"Total Epochs Trained: {len(self.train_loss)}\n\n")
            
            f.write("FINAL EPOCH METRICS:\n")
            f.write("-"*60 + "\n")
            f.write(f"  Train Loss:     {self.train_loss[-1]:.4f}\n")
            f.write(f"  Test Loss:      {self.test_loss[-1]:.4f}\n")
            f.write(f"  Train Accuracy: {self.train_acc[-1]:.2f}%\n")
            f.write(f"  Test Accuracy:  {self.test_acc[-1]:.2f}%\n\n")
            
            best_test_acc = max(self.test_acc)
            best_epoch = self.test_acc.index(best_test_acc) + 1
            f.write("BEST TEST PERFORMANCE:\n")
            f.write("-"*60 + "\n")
            f.write(f"  Best Test Accuracy: {best_test_acc:.2f}%\n")
            f.write(f"  Achieved at Epoch:  {best_epoch}\n\n")
            
            f.write("TRAINING STATISTICS:\n")
            f.write("-"*60 + "\n")
            f.write(f"  Min Train Loss:  {min(self.train_loss):.4f}\n")
            f.write(f"  Min Test Loss:   {min(self.test_loss):.4f}\n")
            f.write(f"  Max Train Acc:   {max(self.train_acc):.2f}%\n")
            f.write(f"  Max Test Acc:    {max(self.test_acc):.2f}%\n\n")
            
            train_test_gap = self.train_acc[-1] - self.test_acc[-1]
            f.write("OVERFITTING ANALYSIS:\n")
            f.write("-"*60 + "\n")
            f.write(f"  Final Train-Test Gap: {train_test_gap:.2f}%\n")
            if train_test_gap > 10:
                f.write("  Status: Possible overfitting detected\n")
            elif train_test_gap > 5:
                f.write("  Status: Slight overfitting\n")
            else:
                f.write("  Status: Well-generalized model\n")
            
            f.write("\n" + "="*60 + "\n")
        
        print(f"✓ Metrics saved to {self.save_dir}/training_metrics.txt")

    def get_best_accuracy(self):
        if len(self.test_acc) == 0:
            return 0.0
        return max(self.test_acc)

    def get_final_metrics(self):

        if len(self.train_loss) == 0:
            return None
        
        return {
            'train_loss': self.train_loss[-1],
            'test_loss': self.test_loss[-1],
            'train_acc': self.train_acc[-1],
            'test_acc': self.test_acc[-1],
            'best_test_acc': max(self.test_acc),
            'total_epochs': len(self.train_loss)
        }