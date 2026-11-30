import numpy as np
import torch 
import json

from pathlib import Path
from numpy.random import random
from utils import rk_solve
from utils.write_log_helper import return_log_path

class DataLoader():
    
    def __init__(self, config):

        np.random.seed(config['seed_data'])
        
        # read system settings
        x_domain = config['x_domain']
        self.x_min, self.x_max = min(x_domain), max(x_domain)
        self.x_range = self.x_max - self.x_min
        
        # read data settings
        self.n_col = config['n_col']
        
        
    def x_line(self, N=1000):
        
        x_line = np.linspace(self.x_min, self.x_max, N)
        x_line = np.expand_dims(x_line, axis=1)
       
        return torch.tensor(x_line, dtype=torch.float32)
    
    def sample_collocation(self):
        
        x_col = self.x_min + self.x_range * random(self.n_col)
        x_col = np.expand_dims(x_col, axis=1)

        return torch.tensor(x_col, dtype=torch.float32)
    
    
    def rk45_ref (self):

        L1,L2,m1,m2,g = self.config["l1"], self.config["l2"], self.config["m1"], self.config["m2"], self.config["g"]
        theta1, theta2, w1, w2 = self.config["y0"]
        t_eval = [0,5]

        y0 = [theta1, theta2, w1, w2]
        t_min, t_max = self.config["x_domain"]
        t_eval = np.linspace(t_min, t_max, 1000)

        doublepend = rk_solve.DoublePendulumLagrangian(g,m1,m2,theta1,theta2, w1, w2, L1, L2)
        t_domain, state_true = doublepend.exact_rk (y0, t_eval)

        if self.flag_save_data:
            log_dir = Path(return_log_path(self.config))
            log_dir.mkdir(parents=True, exist_ok=True)

            save_path = log_dir / "rk45_ref.json"
            print(save_path)

            data = {
                "t": t_domain.tolist(),
                "theta_1": state_true[:, 0].tolist(),
                "theta_2": state_true[:, 1].tolist(),
                "w_1": state_true[:, 2].tolist(),
                "w_2": state_true[:, 3].tolist(),
            }

            with open(save_path, "w") as f:
                json.dump(data, f, indent=4)

if __name__ == "__main__":

    from pinn.loss_functions import Loss
    from configs.config_loader import load_config, print_config

    config_file = "configs/default.yaml"
    config = load_config(config_file)

    data_loader = DataLoader(config)
    col_points = data_loader.sample_collocation()

    # 1. Inspect shape, range, and sample values in terminal
    print("Collocation Points Shape:", col_points.shape)
    print(f"Min: {col_points.min().item():.4f}, Max: {col_points.max().item():.4f}")
    print("First 10 points:\n", col_points[:10].squeeze())