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
        epochs = range(1, len(self.train_loss) + 1)

        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.plot(epochs, self.train_loss, label="Train Loss")
        plt.plot(epochs, self.test_loss, label="Test Loss")
        plt.title("Loss Curves (Nilesh)")
        plt.xlabel("Epochs")
        plt.ylabel("Loss")
        plt.legend()

        plt.subplot(1, 2, 2)
        plt.plot(epochs, self.train_acc, label="Train Accuracy")
        plt.plot(epochs, self.test_acc, label="Test Accuracy")
        plt.title("Accuracy Curves (Nilesh)")
        plt.xlabel("Epochs")
        plt.ylabel("Accuracy (%)")
        plt.legend()

        plt.savefig(f"{self.save_dir}/loss_curve.png")
        plt.savefig(f"{self.save_dir}/accuracy_curve.png")
        plt.close()
        print("Curves saved in results/ (by Nilesh)")