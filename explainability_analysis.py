import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.ndimage import zoom as scipy_zoom

CLASSES = ['plane', 'car', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck']

def _unwrap(model):
    return model.module if hasattr(model, 'module') else model


def _last_conv_name(model):
    conv_layers = [
        name for name, m in model.named_modules()
        if isinstance(m, nn.Conv2d)
    ]
    if not conv_layers:
        raise ValueError("No Conv2d layer found in model.")
    return conv_layers[-1]


def _resize_cam(cam, target_h, target_w):
    if cam.shape == (target_h, target_w):
        return cam
    return scipy_zoom(cam,
                      (target_h / cam.shape[0], target_w / cam.shape[1]),
                      order=1)


def _normalise(arr):
    mn, mx = arr.min(), arr.max()
    if mx > mn:
        return (arr - mn) / (mx - mn + 1e-8)
    return np.zeros_like(arr)

class GradCAM:
    def __init__(self, model, target_layer_name=None):
        self.model      = model         
        self.activations = None
        self.gradients   = None

        if target_layer_name is None:
            target_layer_name = _last_conv_name(model)
        self.layer_name = target_layer_name

        layer = dict(model.named_modules())[self.layer_name]
        layer.register_forward_hook(
            lambda m, i, o: setattr(self, 'activations', o.detach())
        )
        layer.register_full_backward_hook(
            lambda m, gi, go: setattr(self, 'gradients', go[0].detach())
        )
        print(f"  [GradCAM]   target layer → {self.layer_name}")

    def generate(self, input_tensor, target_class):
        self.model.eval()
        self.activations = self.gradients = None

        x = input_tensor.detach().clone().requires_grad_(True)
        output = self.model(x)
        self.model.zero_grad()
        output[0, target_class].backward(retain_graph=True)

        if self.gradients is None:
            h, w = input_tensor.shape[2], input_tensor.shape[3]
            return np.zeros((h, w))

        weights = self.gradients.mean(dim=[2, 3], keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1)).squeeze(0)
        cam = _normalise(cam.cpu().numpy())
        return _resize_cam(cam, input_tensor.shape[2], input_tensor.shape[3])

class GradCAMPlusPlus:
    def __init__(self, model, target_layer_name=None):
        self.model       = model
        self.activations = None
        self.gradients   = None

        if target_layer_name is None:
            target_layer_name = _last_conv_name(model)
        self.layer_name = target_layer_name

        layer = dict(model.named_modules())[self.layer_name]
        layer.register_forward_hook(
            lambda m, i, o: setattr(self, 'activations', o.detach())
        )
        layer.register_full_backward_hook(
            lambda m, gi, go: setattr(self, 'gradients', go[0].detach())
        )
        print(f"  [GradCAM++] target layer → {self.layer_name}")

    def generate(self, input_tensor, target_class):
        self.model.eval()
        self.activations = self.gradients = None

        x = input_tensor.detach().clone().requires_grad_(True)
        output = self.model(x)
        self.model.zero_grad()
        score = output[0, target_class]
        score.backward(retain_graph=True)

        if self.gradients is None:
            h, w = input_tensor.shape[2], input_tensor.shape[3]
            return np.zeros((h, w))

        grads = self.gradients          
        acts  = self.activations       

        grads_sq  = grads ** 2
        grads_cu  = grads ** 3
        denom = 2.0 * grads_sq + (acts * grads_cu).sum(dim=[2, 3], keepdim=True)
        denom = torch.where(denom != 0, denom,
                            torch.ones_like(denom))          
        alpha  = grads_sq / denom                           
        weight = (F.relu(score.item() * grads) * alpha).sum(dim=[2, 3], keepdim=True)

        cam = F.relu((weight * acts).sum(dim=1)).squeeze(0)
        cam = _normalise(cam.cpu().numpy())
        return _resize_cam(cam, input_tensor.shape[2], input_tensor.shape[3])

class SaliencyMap:
    def __init__(self, model):
        self.model = model
        print(f"  [Saliency]  gradient w.r.t. input pixels")

    def generate(self, input_tensor, target_class):
        self.model.eval()

        x = input_tensor.detach().clone().requires_grad_(True)
        output = self.model(x)
        self.model.zero_grad()
        output[0, target_class].backward(retain_graph=True)

        # |grad| across colour channels → (H, W)
        saliency = x.grad.data.abs().squeeze(0)          
        saliency, _ = saliency.max(dim=0)               
        return _normalise(saliency.cpu().numpy())

def _visualise_failure(idx, img_cpu, gt, pred, conf,
                       cam_gc, cam_gcpp, sal,
                       data_module, save_dir):

    img_denorm = data_module.denormalize(img_cpu.unsqueeze(0)).squeeze(0)
    img_np = np.clip(img_denorm.numpy().transpose(1, 2, 0), 0, 1)

    gt_name   = CLASSES[gt]
    pred_name = CLASSES[pred]

    plt.figure(figsize=(5, 5))
    plt.imshow(img_np)
    plt.imshow(cam_gc, cmap='jet', alpha=0.5)
    plt.title(f"Grad-CAM\nPred:{pred_name}({conf:.0%}) | GT:{gt_name}",
              fontsize=10, fontweight='bold')
    plt.axis('off')
    plt.colorbar(label='Activation', fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/failure_{idx}_gradcam.png", dpi=100)
    plt.close()

    plt.figure(figsize=(5, 5))
    plt.imshow(img_np)
    plt.imshow(cam_gcpp, cmap='jet', alpha=0.5)
    plt.title(f"Grad-CAM++\nPred:{pred_name}({conf:.0%}) | GT:{gt_name}",
              fontsize=10, fontweight='bold')
    plt.axis('off')
    plt.colorbar(label='Activation', fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/failure_{idx}_gradcampp.png", dpi=100)
    plt.close()

    plt.figure(figsize=(5, 5))
    plt.imshow(sal, cmap='hot')
    plt.title(f"Saliency Map\nPred:{pred_name}({conf:.0%}) | GT:{gt_name}",
              fontsize=10, fontweight='bold')
    plt.axis('off')
    plt.colorbar(label='|Gradient|', fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/failure_{idx}_saliency.png", dpi=100)
    plt.close()

    fig = plt.figure(figsize=(20, 5))
    fig.suptitle(
        f"Explainability — Failure {idx} | "
        f"GT: {gt_name}  →  Predicted: {pred_name}  (conf {conf:.1%})",
        fontsize=13, fontweight='bold', color='darkred'
    )
    gs = gridspec.GridSpec(1, 4, figure=fig, wspace=0.05)

    ax0 = fig.add_subplot(gs[0])
    ax0.imshow(img_np)
    ax0.set_title("Original Image", fontsize=11, fontweight='bold')
    ax0.axis('off')

    ax1 = fig.add_subplot(gs[1])
    ax1.imshow(img_np)
    im1 = ax1.imshow(cam_gc, cmap='jet', alpha=0.55)
    ax1.set_title("Grad-CAM", fontsize=11, fontweight='bold')
    ax1.axis('off')
    plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    ax2 = fig.add_subplot(gs[2])
    ax2.imshow(img_np)
    im2 = ax2.imshow(cam_gcpp, cmap='jet', alpha=0.55)
    ax2.set_title("Grad-CAM++", fontsize=11, fontweight='bold')
    ax2.axis('off')
    plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

    ax3 = fig.add_subplot(gs[3])
    im3 = ax3.imshow(sal, cmap='hot')
    ax3.set_title("Saliency Map", fontsize=11, fontweight='bold')
    ax3.axis('off')
    plt.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(f"{save_dir}/failure_{idx}_comparison_panel.png",
                dpi=100, bbox_inches='tight')
    plt.close()
    print(f"  [Failure {idx}] panel + 3 individual maps saved.")

def _save_summary_grid(all_panels, save_dir):

    import matplotlib.image as mpimg

    panel_paths = [
        f"{save_dir}/failure_{i}_comparison_panel.png"
        for i in range(len(all_panels))
        if os.path.exists(f"{save_dir}/failure_{i}_comparison_panel.png")
    ]

    if not panel_paths:
        return

    panels = [mpimg.imread(p) for p in panel_paths]
    n = len(panels)

    fig, axes = plt.subplots(n, 1, figsize=(20, 5 * n))
    if n == 1:
        axes = [axes]

    for ax, img in zip(axes, panels):
        ax.imshow(img)
        ax.axis('off')

    plt.suptitle("All Failure Cases — Explainability Summary",
                 fontsize=15, fontweight='bold', y=1.002)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/all_failures_summary.png",
                dpi=100, bbox_inches='tight')
    plt.close()
    print(f"  Summary grid saved → {save_dir}/all_failures_summary.png")

def run_explainability_analysis(model, failures, data_module,
                                device, save_dir="results/explainability"):
    if not failures:
        print("  No failures provided — skipping explainability analysis.")
        return

    os.makedirs(save_dir, exist_ok=True)

    # Work with bare model (no DataParallel)
    net = _unwrap(model)
    net.eval()

    print("\n" + "=" * 65)
    print("EXPLAINABILITY ANALYSIS")
    print("  Techniques: Grad-CAM | Grad-CAM++ | Saliency Map")
    print("=" * 65)

    target_layer = _last_conv_name(net)
    gradcam   = GradCAM(net,       target_layer_name=target_layer)
    gradcampp = GradCAMPlusPlus(net, target_layer_name=target_layer)
    saliency  = SaliencyMap(net)

    all_panels = []  

    for idx, (img_cpu, gt, pred, conf) in enumerate(failures):
        print(f"\n  Processing failure {idx}: "
              f"GT={CLASSES[gt]}  Pred={CLASSES[pred]}  Conf={conf:.1%}")

        input_tensor = img_cpu.unsqueeze(0).to(device)

        try:
            cam_gc = gradcam.generate(input_tensor, pred)
        except Exception as e:
            print(f"    Grad-CAM error: {e}")
            cam_gc = np.zeros((img_cpu.shape[1], img_cpu.shape[2]))

        try:
            cam_gcpp = gradcampp.generate(input_tensor, pred)
        except Exception as e:
            print(f"    Grad-CAM++ error: {e}")
            cam_gcpp = np.zeros_like(cam_gc)

        try:
            sal = saliency.generate(input_tensor, pred)
        except Exception as e:
            print(f"    Saliency error: {e}")
            sal = np.zeros_like(cam_gc)

        _visualise_failure(idx, img_cpu, gt, pred, conf,
                           cam_gc, cam_gcpp, sal,
                           data_module, save_dir)
        all_panels.append(idx)

    _save_summary_grid(all_panels, save_dir)

    _save_text_report(failures, save_dir)

    print("\n" + "=" * 65)
    print(f"  Explainability analysis complete!")
    print(f"  All outputs saved → {save_dir}/")
    print("  Files per failure:")
    print("    failure_X_gradcam.png          ← Grad-CAM overlay")
    print("    failure_X_gradcampp.png        ← Grad-CAM++ overlay")
    print("    failure_X_saliency.png         ← Saliency map")
    print("    failure_X_comparison_panel.png ← Side-by-side (use in report)")
    print("  all_failures_summary.png         ← All cases in one figure")
    print("  explainability_report.txt        ← Written analysis")
    print("=" * 65)

def _save_text_report(failures, save_dir):
    path = f"{save_dir}/explainability_report.txt"

    with open(path, 'w') as f:
        f.write("=" * 70 + "\n")
        f.write("EXPLAINABILITY ANALYSIS REPORT\n")
        f.write("=" * 70 + "\n\n")

        f.write("TECHNIQUES APPLIED:\n")
        f.write("-" * 70 + "\n")
        f.write("1. Grad-CAM\n")
        f.write("   Weights each feature map by the global-average-pooled\n")
        f.write("   gradient of the target class score. Highlights the\n")
        f.write("   spatial regions that most influenced the prediction.\n\n")

        f.write("2. Grad-CAM++\n")
        f.write("   Extension of Grad-CAM using second-order gradients\n")
        f.write("   as weights. Provides better object localisation and\n")
        f.write("   handles multiple instances more faithfully.\n\n")

        f.write("3. Vanilla Saliency Map\n")
        f.write("   Computes |∂score/∂pixel|. Shows which input pixels\n")
        f.write("   produce the largest change in the class score.\n")
        f.write("   Unlike CAM methods, operates directly in input space.\n\n")

        f.write("=" * 70 + "\n")
        f.write("FAILURE CASES ANALYSED:\n")
        f.write("-" * 70 + "\n\n")

        for idx, (_, gt, pred, conf) in enumerate(failures):
            f.write(f"Failure {idx}:\n")
            f.write(f"  Ground Truth : {CLASSES[gt]}\n")
            f.write(f"  Predicted    : {CLASSES[pred]}\n")
            f.write(f"  Confidence   : {conf:.2%}\n")
            f.write(f"  Output files :\n")
            f.write(f"    failure_{idx}_gradcam.png\n")
            f.write(f"    failure_{idx}_gradcampp.png\n")
            f.write(f"    failure_{idx}_saliency.png\n")
            f.write(f"    failure_{idx}_comparison_panel.png\n\n")

        f.write("=" * 70 + "\n")
        f.write("WHAT TO LOOK FOR IN REPORT:\n")
        f.write("-" * 70 + "\n")
        f.write("- Does the model focus on the object or the background?\n")
        f.write("- Do Grad-CAM and Grad-CAM++ agree on the region?\n")
        f.write("- Are saliency hotspots meaningful or scattered noise?\n")
        f.write("- Would a human make the same mistake given the highlighted region?\n")
        f.write("- Does the improved model (dropout) show better localisation?\n")
        f.write("=" * 70 + "\n")

    print(f"  Report saved → {path}")