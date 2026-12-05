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
        print(f"Loaded data from {path}")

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
    axes[0].plot(timestep, theta2, c="tab:red", label=r"$\theta_2$ (RK45)")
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


def plot_train_pinn_results(train_log, config, save_dir = "plots"):

    if isinstance(train_log, (str, Path)):
        with open(train_log, "r") as f:
            train_log = json.load(f)

    else:
        train_log = train_log

    init_cond = config["y0"]
    rk_method = config["rk_method"].strip().upper()
    n_epochs = config["n_epochs"]
    t_min, t_max = config["x_domain"]
    init_cond_str = "_".join(f"{round(float(x), 4):g}" for x in init_cond)

    
    timesteps = np.array(train_log["t_train"]).squeeze()
    y_pred = np.array(train_log["y_pred_train"])
    y_true = np.array(train_log["y_true_train"])

    if y_pred.ndim == 3:
        y_pred = y_pred[-1]
    if y_true.ndim == 3:
        y_true = y_true[-1]

    theta1_true = wrap_to_pi(y_true[:, 0])
    theta2_true = wrap_to_pi(y_true[:, 1])

    theta1_pred = wrap_to_pi(y_pred[:, 0])
    theta2_pred = wrap_to_pi(y_pred[:, 1])
    

    plt.figure(figsize=(10, 5))
    plt.title(f"Training Domain [{t_min}, {t_max}s ] | Epoch: {n_epochs} |Init {init_cond_str}", fontweight="bold")
    plt.plot(timesteps, theta1_pred, c="tab:blue", linestyle="--", label=r"$\theta_1$ Pred")
    plt.plot(timesteps, theta2_pred, c="tab:red", linestyle="--", label=r"$\theta_2$ Pred")

    plt.plot(timesteps, theta1_true, c="tab:blue", label=r"$\theta_1$ True")
    plt.plot(timesteps, theta2_true, c="tab:red", label=r"$\theta_2$ True")

    plt.xlabel("Time $t$ [s]")
    plt.ylabel("Angle [rad]")
    plt.legend()
    plt.tight_layout()

    output_path = Path(save_dir) / rk_method / init_cond_str / str(n_epochs) /f"{rk_method}_train_t_{t_min:g}_{t_max:g}.pdf"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)

    plt.show()



def plot_pinn_results (pinn_log, save_dir = "plots"):
     
    if isinstance(pinn_log, (str, Path)):
        with open(pinn_log, "r") as f:
            log = json.load(f)
    else:
        log = pinn_log

    t_all = np.asarray(log["x_line"]).squeeze()
    y_pred = np.asarray(log["y_pred_val"])
    y_true_val = np.asarray(log["y_true_val"])

    # If x_line/y_pred span [0, T+2], slice them to match the validation window [T, T+2]
    val_min, val_max = log["val_domain"]
    if len(t_all) != len(y_true_val):
        val_mask = (t_all >= val_min) & (t_all <= val_max)
        timesteps = t_all[val_mask]
        y_pred_val = y_pred[val_mask]
    else:
        timesteps = t_all
        y_pred_val = y_pred

    theta1_true = wrap_to_pi(y_true_val[:, 0])
    theta2_true = wrap_to_pi(y_true_val[:, 1])

    theta1_pred = wrap_to_pi(y_pred_val[:, 0])
    theta2_pred = wrap_to_pi(y_pred_val[:, 1])

    init_cond = log["y0"]
    init_cond_str = "_".join(f"{round(float(x), 4):g}" for x in init_cond)
    rk_method = log["rk_method"].strip().upper()

    plt.figure(figsize=(10, 5))
    plt.title(f"Validation [{val_min}, {val_max}s] True vs Pred | Init {init_cond_str}", fontweight="bold")
    plt.plot(timesteps, theta1_pred, c="tab:blue", linestyle="--", label=r"$\theta_1$ Pred")
    plt.plot(timesteps, theta2_pred, c="tab:red", linestyle="--", label=r"$\theta_2$ Pred")

    plt.plot(timesteps, theta1_true, c="tab:blue", label=r"$\theta_1$ True")
    plt.plot(timesteps, theta2_true, c="tab:red", label=r"$\theta_2$ True")

    plt.xlabel("Time $t$ [s]")
    plt.ylabel("Angle [rad]")
    plt.legend()
    plt.tight_layout()


    #  Eg: 
    #   plots/RK4/{init_cond}/RK4_val_t_8_10
    output_path = Path(save_dir) / rk_method / init_cond_str / f"{rk_method}_val_t_{val_min:g}_{val_max:g}.pdf"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)

    plt.show()

