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
        self.train_min, self.train_max = config['x_domain']
        self.val_min, self.val_max = config['val_domain']

        self.x_min = min(self.train_min, self.val_min)
        self.x_max = max(self.train_max, self.val_max)
        self.x_range = self.x_max - self.x_min
        
        # read data settings
        self.n_col = config['n_col']
        self.init_cond = config['y0']
        self.rk_method = config['rk_method']
        self.sparse_points = config["n_col"]
        self.config = config
        self.flag_save_rk_data = flag_save_rk_data

        # standardized folder naming
        self.method_name = self.rk_method.strip().upper()
        self.init_cond_str = "_".join(f"{round(float(x), 4):g}" for x in self.init_cond)
        self.dataset_dir = Path("logs") / "dataset" / self.method_name / self.init_cond_str

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
       
        
        
    def x_line(self, N=1000):
        
        x_line = np.linspace(self.x_min, self.x_max, N)
        x_line = np.expand_dims(x_line, axis=1)
       
        return torch.tensor(x_line, dtype=torch.float32)
    
    def sample_collocation(self):
        
        x_col = self.x_min + self.x_range * random(self.n_col)
        x_col = np.expand_dims(x_col, axis=1)

        return torch.tensor(x_col, dtype=torch.float32)
    
    
    def get_RK_data (self):

        """
        Arguments
        ----------
        method
            Choose between RK4 or RK45 method for double pendulum simulation
        
        N
            Run the simulation for N steps if no files are created

        """

        # log_dir : logs/ "method"
        method_name = self.rk_method.strip().upper()   # "RK45" or "RK4"
        save_path = self.dataset_dir / f"{method_name}_ref.json"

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
            t_span = [self.x_min, self.x_max]

            doublepend = rk_solve.DoublePendulumLagrangian(
                g, m1, m2, theta1, theta2, w1, w2, L1, L2, self.config)
            
            t_domain, state_true = doublepend.exact_rk(y0, t_span, dt=0.005)

            data = {
                "t": t_domain.tolist(),
                "theta_1": state_true[:, 0].tolist(),
                "theta_2": state_true[:, 1].tolist(),
                "w_1": state_true[:, 2].tolist(),
                "w_2": state_true[:, 3].tolist(),
            }

            if self.flag_save_rk_data:
                    self.dataset_dir.mkdir(parents=True, exist_ok=True)
                    with open(save_path, "w") as f:
                        json.dump(data, f, indent=4)
                    print(f"Saved {method_name} reference data to: {save_path}")

        t_col = torch.tensor(data["t"], dtype=torch.float32).view(-1, 1)
        return t_col, data

    def get_RK_sparse_data (self):

            """
            Take a sample of sparse collocation points for training

            Arguments
            ----------
            
            Returns
            ---------


            """

            # log_dir : logs/ "method"
            method_name = self.rk_method.strip().upper()   # "RK45" or "RK4"
            ref_path = self.dataset_dir / f"{method_name}_ref.json"
            print(f"Reference Path : {ref_path}")

            # Check if data available
            if not ref_path.exists():
                raise FileNotFoundError(f"{ref_path}: Path is Not Found")

            
            with open(ref_path, "r") as f:
                print(f"Successfully loaded RK data from {ref_path}")
                raw_data = json.load(f)

            

            t_all = np.asarray(raw_data["t"], dtype=np.float64)
            mask = (t_all >= self.x_min) & (t_all <= self.x_max)

            t_domain = t_all[mask]
            th1 = np.asarray(raw_data["theta_1"], dtype=np.float64)[mask]
            th2 = np.asarray(raw_data["theta_2"], dtype=np.float64)[mask]
            w1 = np.asarray(raw_data["w_1"], dtype=np.float64)[mask]
            w2 = np.asarray(raw_data["w_2"], dtype=np.float64)[mask]

            n_samples = min(self.n_col, len(t_domain))
            idx = np.sort(np.random.choice(len(t_domain), size=n_samples, replace=False))

            t_sparse = torch.tensor(t_domain[idx], dtype=torch.float32).unsqueeze(1)
            y_sparse = torch.tensor(
                np.column_stack([th1[idx], th2[idx], w1[idx], w2[idx]]),
                dtype=torch.float32,
                )
            
            data = {
                    "t": t_domain[idx].tolist(),
                    "theta_1": th1[idx].tolist(),
                    "theta_2": th2[idx].tolist(),
                    "w_1": w1[idx].tolist(),
                    "w_2": w2[idx].tolist(),
                }

            if self.flag_save_rk_data:
                sparse_dir = self.dataset_dir / "sparse"
                sparse_dir.mkdir(parents=True, exist_ok=True)
                sparse_ref_path = sparse_dir / f"{method_name}_sparse_ref.json"
                with open(sparse_ref_path, "w") as f:
                    json.dump(data, f, indent=4)
                print(f"Saved sparse reference data to: {sparse_ref_path}")
            
            return t_sparse, data


    def split_train_val(self, data, data_method: str):

        """
        Arguments
        ---------
        data
            RKを用いたシミュレーションデータ
        
        data_method
            "continuous" ->  連続的に時間発展とともにデータを収集 \\
            "sparse" -> ランダム的にデータを収集
        """
        t_arr = np.asarray(data["t"], dtype=np.float64)

        train_mask = (t_arr >= self.train_min) & (t_arr <= self.train_max)
        val_mask = (t_arr >= self.val_min) & (t_arr <= self.val_max)

        train_data = {k: np.asarray(v)[train_mask].tolist() for k, v in data.items()}
        val_data = {k: np.asarray(v)[val_mask].tolist() for k, v in data.items()}

        t_train = torch.tensor(train_data["t"], dtype=torch.float32).view(-1, 1)
        t_val = torch.tensor(val_data["t"], dtype=torch.float32).view(-1, 1)

        if self.flag_save_rk_data and data_method == "continuous":
            self.dataset_dir.mkdir(parents=True, exist_ok=True)
            train_path = self.dataset_dir / f"{self.method_name}_train_t_{self.train_min:g}_{self.train_max:g}.json"
            val_path = self.dataset_dir / f"{self.method_name}_val_t_{self.val_min:g}_{self.val_max:g}.json"
            #logs/dataset/RK4/2.618_2.618_0_0/RK4_ref.json 

            with open(train_path, "w") as f:
                json.dump(train_data, f, indent=4)
            with open(val_path, "w") as f:
                json.dump(val_data, f, indent=4)

            print(f"Saved train data to: {train_path}")
            print(f"Saved val data to:   {val_path}")

        if self.flag_save_rk_data and data_method == "sparse":
                    self.dataset_dir.mkdir(parents=True, exist_ok=True)
                    train_path = self.dataset_dir / data_method /f"{self.method_name}_train_t_{self.train_min:g}_{self.train_max:g}.json"
                    val_path = self.dataset_dir / data_method /f"{self.method_name}_val_t_{self.val_min:g}_{self.val_max:g}.json"
        
                    with open(train_path, "w") as f:
                        json.dump(train_data, f, indent=4)
                    with open(val_path, "w") as f:
                        json.dump(val_data, f, indent=4)
        
                    print(f"Saved train data to: {train_path}")
                    print(f"Saved val data to:   {val_path}")

        return t_train, train_data, t_val, val_data

        



if __name__ == "__main__":

    from configs.config_loader import load_config, print_config
    from utils.rk_solve import DoublePendulumLagrangian
    from pinn.data_loader import DataLoader
    import numpy as np

    config_file = "configs/default.yaml"

    # 角度から radianに変換
    theta = 150*np.pi/180
    y0 = [theta, theta, 0, 0] 

    config_update = {

                    'y0' : y0 ,
                    'rk_method' : "RK4",
                    "x_domain": [2, 8],
                    "val_domain": [8, 10],
    }


    config = load_config(config_file, config_update= config_update)

    dataLoader = DataLoader(config,flag_save_rk_data=True)

    time, rk_data = dataLoader.get_RK_data()
    t_train, train_data, t_val, val_data = dataLoader.split_train_val(rk_data, data_method="continuous")
    print(f"Train Data time : {t_train[:5]}")
    print(f"Train Data data : {train_data[:,:5,:]}")

    