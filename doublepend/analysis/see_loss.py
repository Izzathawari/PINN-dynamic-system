import matplotlib.pyplot as plt
import numpy as np
import torch
import json
import torch.nn as nn
from pathlib import Path
from utils.write_log_helper import return_log_path


def plot_L_paramloss(config):

    file_dir, file_name = return_log_path(config, is_log=True)

    log_path = (
        Path("logs")
        / config.get("version", "default")
        / file_dir
        / file_name
        )

    if not log_path.exists():
        raise FileNotFoundError(f"Training log not found: {log_path}")
    
    print(f"{log_path}") 
    # Ex:
    #   logs/default/2.618,2.618,0,0/t_[2, 8]_norm_[-1, 1]/6x30/n_epochs_30000/continuous/SD_0_SP_3.json

    # Check if data available
    if log_path.exists():
        print(f"Succesfully loaded data from {log_path} ")
        with open(log_path, "r") as f:
            data = json.load(f)

    epochs = np.arange(len(data["l1_pred"])) * config["freq_log"]

    plt.figure(figsize=(9, 5))
    plt.plot(epochs, data["l1_pred"], label=r"$L_1$")
    plt.plot(epochs, data["l2_pred"], label=r"$L_2$")
    plt.axhline(config["l1"],  color="black", label="True L1")
    plt.axhline(config["l2"],  color="gray", label="True L2")
    plt.xlabel("Epoch")
    plt.ylabel("Estimated parameter")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    # Save plot data
    file_dir, file_name = return_log_path(config, is_plot=True)

    savefig_path = (
            Path("plots")
            / "analysis"
            / file_dir
            / file_name
            )
    
    savefig_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Saved plot @ {savefig_path}")
    plt.savefig(savefig_path)



if __name__ == "__main__":

    from configs.config_loader import load_config, print_config

    theta = 150*np.pi/180
    y0 = [theta, theta, 0, 0] 
    config_file = "configs/default.yaml"
    config_update = {

                    'y0': y0,
                    'n_epochs': 30000,
                    "rk_method": "RK4",
                    "x_domain": [0, 8],
                    "val_domain": [8, 10],
                    "preprocessing_domain": [-1,1],
                    "learning_rate": 0.01,
                    "n_hidden": 6,
                    "n_neurons": 30,
                    "activation": 'tanh', 
                    "seed_pinn": 2,
                    "exp_type": "continuous"

                    }


    config = load_config(config_file, config_update)
    plot_L_paramloss(config)

     

