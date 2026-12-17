import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path


class GradientMonitor:
    """Tracks per-layer weight stats, weight gradients, and tanh activation gradients."""

    def __init__(self, model: nn.Module):
        self.model = model
        self.layer_names = []
        self.activation_stats = {}
        self.hooks = []

        for name, module in model.named_modules():
            if isinstance(module, nn.Tanh):
                self.layer_names.append(name)
                self.hooks.append(module.register_forward_hook(self._make_hook(name)))

    def _make_hook(self, name):
        def hook(module, inp, out):
            # out = tanh(z), so d(tanh(z))/dz = 1 - out^2
            a = out.detach()
            act_grad = 1.0 - a.pow(2)
            # Fraction of neurons saturated (|tanh(z)| > 0.95 -> grad < 0.1)
            sat_frac = (a.abs() > 0.95).float().mean().item()
            self.activation_stats[name] = {
                "act_grad_mean": act_grad.mean().item(),
                "act_grad_min": act_grad.min().item(),
                "sat_frac": sat_frac,
                "out_values": a.cpu().numpy().ravel(),
            }
        return hook

    def snapshot(self):
        """Call AFTER loss.backward() and BEFORE optimizer.step()."""
        w_stats = {}
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Linear) and module.weight.grad is not None:
                w = module.weight.detach()
                g = module.weight.grad.detach()
                w_stats[name] = {
                    "weight_std": w.std().item(),
                    "weight_norm": w.norm().item(),
                    "grad_norm": g.norm().item(),
                    "grad_mean_abs": g.abs().mean().item(),
                    "grad_values": g.cpu().numpy().ravel(),
                }
        return {
            "weights": w_stats,
            "activations": {k: dict(v) for k, v in self.activation_stats.items()},
        }

    def close(self):
        for h in self.hooks:
            h.remove()

    @staticmethod
    def plot_gradient_diagnostics(history, save_path=None, title="Gradient & Activation Diagnostics"):
        """
        history: dict mapping epoch (int) -> snapshot dict from GradientMonitor.snapshot()
        """
        epochs = sorted(history.keys())
        sample_snap = history[epochs[0]]
        w_layers = list(sample_snap["weights"].keys())
        a_layers = list(sample_snap["activations"].keys())

        fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
        fig.suptitle(title, fontweight="bold")

        # 1. Weight gradient norms over epochs (log scale)
        ax = axes[0]
        for layer in w_layers:
            vals = [history[e]["weights"][layer]["grad_norm"] for e in epochs]
            ax.plot(epochs, vals, marker="o", markersize=3, label=layer)
        ax.set_yscale("log")
        ax.set_title("Weight Gradient Norm ||∇W L||")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("L2 Norm (log)")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

        # 2. Mean tanh activation gradient (1 - tanh²(z)) over epochs
        ax = axes[1]
        for layer in a_layers:
            vals = [history[e]["activations"][layer]["act_grad_mean"] for e in epochs]
            ax.plot(epochs, vals, marker="o", markersize=3, label=layer)
        ax.set_ylim(0, 1.05)
        ax.set_title("Mean Tanh Derivative (1 - tanh²(z))")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Mean Gradient")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

        # 3. Final-epoch saturation histogram across layers
        ax = axes[2]
        final_snap = history[epochs[-1]]
        all_acts = np.concatenate([v["out_values"] for v in final_snap["activations"].values()])
        sat_pct = 100.0 * np.mean(np.abs(all_acts) > 0.95)
        ax.hist(all_acts, bins=50, range=(-1, 1), color="tab:blue", alpha=0.75, edgecolor="white")
        ax.axvline(-0.95, color="tab:red", linestyle="--", linewidth=1)
        ax.axvline(0.95, color="tab:red", linestyle="--", linewidth=1, label=f"Saturated: {sat_pct:.1f}%")
        ax.set_title(f"Tanh Output Dist. (Epoch {epochs[-1]})")
        ax.set_xlabel("tanh(z)")
        ax.set_ylabel("Count")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        if save_path is not None:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path)
            print(f"Gradient diagnostics saved @ {save_path}")
        plt.show()