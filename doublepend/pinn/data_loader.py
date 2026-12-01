import numpy as np
import torch 
import json

from pathlib import Path
from numpy.random import random
from utils import rk_solve
from utils.write_log_helper import return_log_path

class DataLoader():
    
    def __init__(self, config, flag_save_rk_data = True):

        np.random.seed(config['seed_data'])
        
        # read system settings
        train_domain = config['x_domain']
        val_domain = config["val_domain"]

        self.x_min, self.x_max = min(train_domain), max(val_domain)
        self.x_range = self.x_max - self.x_min
        
        # read data settings
        self.n_col = config['n_col']
        self.init_cond = config['y0']
        self.config = config
        self.flag_save_rk_data = flag_save_rk_data
        
        
    def x_line(self, N=1000):
        
        x_line = np.linspace(self.x_min, self.x_max, N)
        x_line = np.expand_dims(x_line, axis=1)
       
        return torch.tensor(x_line, dtype=torch.float32)
    
    def sample_collocation(self):
        
        x_col = self.x_min + self.x_range * random(self.n_col)
        x_col = np.expand_dims(x_col, axis=1)

        return torch.tensor(x_col, dtype=torch.float32)
    
    
    def get_RK_data (self,method: str, N: int = 1000):

        """
        Arguments
        ----------
        method
            Choose between RK4 or RK45 method for double pendulum simulation
        
        N
            Run the simulation for N steps if no files are created

        """

        # log_dir : logs/ "method"
        method_name = method.strip().upper()   # "RK45" or "RK4"
        init_cond = "_".join(f"{round(float(x), 4):g}" for x in self.init_cond)        
        log_dir = Path("logs") / method_name / init_cond
        save_path = log_dir / f"{method_name}_ref.json"

        # Check if data available
        if save_path.exists():
            print(f"Succesfully loaded RK data from {save_path} ")
            with open(save_path, "r") as f:
                data = json.load(f)

        # If not available, run RK simulation
        else:

            L1, L2 = self.config["l1"], self.config["l2"]
            m1, m2, g = self.config["m1"], self.config["m2"], self.config["g"]
            theta1, theta2, w1, w2 = self.config["y0"]

            y0 = [theta1, theta2, w1, w2]            

            t_eval = np.linspace(self.x_min, self.x_max, N)
            doublepend = rk_solve.DoublePendulumLagrangian(
                g, m1, m2, theta1, theta2, w1, w2, L1, L2)
            
            t_domain, state_true = doublepend.exact_rk(y0, t_eval, method=method)

            data = {
                "t": t_domain.tolist(),
                "theta_1": state_true[:, 0].tolist(),
                "theta_2": state_true[:, 1].tolist(),
                "w_1": state_true[:, 2].tolist(),
                "w_2": state_true[:, 3].tolist(),
            }

            if self.flag_save_rk_data:
                    log_dir.mkdir(parents=True, exist_ok=True)
                    with open(save_path, "w") as f:
                        json.dump(data, f, indent=4)
                    print(f"Saved {method_name} reference data to: {save_path}")

        t_col = torch.tensor(data["t"], dtype=torch.float32).view(-1, 1)
        return t_col, data

if __name__ == "__main__":

    pass