import matplotlib.pyplot as plt
import numpy as np
import json
import torch
from pathlib import Path

def wrap_to_pi(angles):
    """Wraps angles into [-pi, pi] for plotting against Steger et al. Fig. 1."""
    return (angles + np.pi) % (2 * np.pi) - np.pi


def plot_rk_45 (file_dir, configs) :
    path = Path(file_dir)
    rk_method = configs['rk_method']
    if path.is_dir():
        path = path / f"{rk_method}_ref.json"

    with open(path, "r") as f:
        data = json.load(f)

    timestep = np.asarray(data["t"]).squeeze()
    theta1 = np.asarray(data["theta_1"]).squeeze()
    theta2 = np.asarray(data["theta_2"]).squeeze()
    w1 = np.asarray(data["w_1"]).squeeze()
    w2 = np.asarray(data["w_2"]).squeeze()

    theta1 = wrap_to_pi(theta1)
    theta2 = wrap_to_pi(theta2)

    init_cond = configs["y0"]
    init_cond = "_".join(f"{round(float(x), 4):g}" for x in init_cond)

    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)

    axes[0].set_title(f"Initial Condition : [{init_cond}]", fontweight ="bold")
    axes[0].plot(timestep, theta1, c="tab:blue", label=r"$\theta_1$ (RK45)")
    axes[0].plot(timestep, theta2, c="tab:red", label=r"$\theta_1$ (RK45)")
    axes[0].set_ylabel(r"$\theta_1$ [rad], $\theta_2$ [rad]")
    axes[0].legend()

    axes[1].plot(timestep, w1, c="tab:blue", label=r"$\omega_1$ (RK45)")
    axes[1].plot(timestep, w2, c="tab:red", label=r"$\omega_2$ (RK45)")    
    axes[1].set_xlabel("Time $t$ [s]")
    axes[1].set_ylabel(r"$\omega_1$, $\omega_2$")
    axes[1].legend()

    plt.tight_layout()
    plt.show()


def plot_raw_normalize (t_domain, t_sample, state, model):
            
        # Keep BOTH in physical time [0, 5]
        t_sample = model.data_loader.sample_collocation()
        t_sample_np = t_sample.detach().numpy().flatten()
    
        # Normalized versions (only to inspect what the hidden layers see)
        t_domain_norm = model.normalization(torch.tensor(t_domain, dtype=torch.float32)).numpy()
        t_sample_norm = model.normalization(t_sample).detach().numpy().flatten()
    
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6))
    
        # Top: Physical time [0, 5]
        ax1.plot(t_domain, state[:, 0], label=r"RK45 $\theta_1(t)$", color="blue")
        ax1.scatter(t_sample_np, np.zeros_like(t_sample_np),
                    color="red", s=10, alpha=0.6, label="Collocation points (t_sample)")
        ax1.set_title("Physical Time Domain (Input to model)")
        ax1.set_xlabel("t (seconds)")
        ax1.set_ylabel(r"$\theta_1$ (rad)")
        ax1.legend()
    
        # Bottom: Normalized time (what the first Linear layer actually sees)
        ax2.plot(t_domain_norm, state[:, 0], label=r"RK45 $\theta_1(t_{\mathrm{norm}})$", color="blue")
        ax2.scatter(t_sample_norm, np.zeros_like(t_sample_norm),
                    color="red", s=10, alpha=0.6, label="Normalized collocation points")
        ax2.set_title("Normalized Domain (Inside model.forward)")
        ax2.set_xlabel(r"$t_{\mathrm{norm}}$")
        ax2.set_ylabel(r"$\theta_1$ (rad)")
        ax2.legend()
    
        plt.tight_layout()
        plt.show()


def plot_pinn_results (pinn_log, rk45_dir = None):

    if isinstance(pinn_log, (str, Path)):
        with open(pinn_log, "r") as f:
            log = json.load(f)
    else:
        log = pinn_log

    init_cond = "_".join(map(str, log["y0"]))

    # get rk45 as reference data
    if rk45_dir is None:
        
        rk45_path = Path("logs") / "rk45" / init_cond / "rk45_ref.json"

    else:
        rk45_path = Path(rk45_dir)

        if rk45_path.is_dir():
            rk45_path = rk45_path / "rk45_ref.json"

    with open (rk45_path, "r") as f:

        rk45_data = json.load(f)

        t_true = np.asarray(rk45_data["t"]).squeeze()
        theta1_true = np.asarray(rk45_data["theta_1"]).squeeze()
        theta2_true = np.asarray(rk45_data["theta_2"]).squeeze()

        t_pred = np.asarray(log["x_line"]).squeeze()
        y_pred = np.asarray(log["y_pred"])
        theta1_pred = y_pred[:, 0]
        theta2_pred = y_pred[:, 1]

        theta1_true = wrap_to_pi(theta1_true)
        theta2_true = wrap_to_pi(theta2_true)

        theta1_pred = wrap_to_pi(theta1_pred)
        theta2_pred = wrap_to_pi(theta2_pred)

        init_cond = rk45_data["y0"]
        rk_method = rk45_data["rk_method"]

        plt.figure(figsize=(10,5))
        plt.title(f"True and Prediction Value, Init Condition {init_cond}", fontweight ="bold")
        plt.plot(t_pred, theta1_pred, c="tab:blue", linestyle = "--", label=r"$\theta_1 Pred$")
        plt.plot(t_pred, theta2_pred, c="tab:red",linestyle = "--", label=r"$\theta_2 Pred$")

        plt.plot(t_true, theta1_true, c="tab:blue", label=r"$\theta_1 True$")
        plt.plot(t_true, theta2_true, c="tab:red", label=r"$\theta_2 True$")

        plt.xlabel("Time $t$ [s]")
        plt.ylabel("Angle [rad]")
        plt.legend()
        plt.tight_layout()
        
        output_path = Path("plots") / {rk_method} / init_cond / {rk_method} + "_ref.pdf"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path)   

        plt.show()







     
