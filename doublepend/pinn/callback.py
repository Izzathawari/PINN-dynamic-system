import json
import numpy as np
import torch

from pathlib import Path
from utils.write_log_helper import return_log_path
from utils import rk_solve


class CustomCallback():

    def __init__(self, config, neural_net = None):      
      
        self.config = config
        self.neural_net = neural_net
        self.flag_save_data =  config["save_data"]
        self.n_epochs = config['n_epochs']
        self.digits = int(np.log10(self.n_epochs) + 1)

        # Bundle all config hyperparameters into the log dictionary
        self.log = config.copy()

        # log and print freq
        self.freq_log = config['freq_log']
        self.freq_print = config['freq_print']
        self.weights_log = config.get('weights_log',np.linspace(0,config['n_epochs']-1,10).tolist())
        self.keys_print = config.get('keys_print', ['loss_train', 'loss_IC', 'loss_Fx3', 'loss_Fx4'])

        log_name = config.get('log_name', config.get('version', 'v1'))
        if not isinstance(log_name, list):
            log_name = [log_name]

        directory = config.get('directory', '.')

        if self.flag_save_data and self.neural_net is not None:
            log_path, self.file_name = return_log_path(config, is_rk=False, is_plot=False, is_log=True)
            self.model_path = Path(directory, 'logs', *log_name, log_path)
            self.model_path.mkdir(parents=True, exist_ok=True)
            print("Log directory:", self.model_path)
            


    
    def write_logs (self, logs, epoch):

        """
        Take a copy of the config file -> self.log
        Add the logs that we have created during train/validation -> logs.item()
        """

        if (epoch % self.freq_log) == 0 or (epoch == self.n_epochs):
            for key, item in logs.items():
                if torch.is_tensor(item):
                    item = item.detach().cpu().item() if item.ndim == 0 else item.detach().cpu().tolist()

                # Final validation arrays (x_line, y_pred, res_Fx*) are stored directly;
                # scalar training losses are appended over epochs.
                if isinstance(item, list):
                    self.log[key] = item
                else:
                    self.log.setdefault(key, []).append(float(item))

        # Print formatted progress to console
        # if (epoch % self.freq_print) == 0 and epoch < self.n_epochs:
        #     s = f"{epoch:{self.digits}}/{self.n_epochs}"
        #     for key in self.keys_print:
        #         if key in logs:
        #             s += f" | {key}: {logs[key]:2.2e}"
        #     print(s)


    def save_logs(self):
        
        # save log file 
        if self.flag_save_data:            
            log_file = self.model_path.joinpath(self.file_name)
            print("file is saved @: ", self.model_path.joinpath(self.file_name))        
            with open(log_file, "w") as f:
                json.dump(self.log, f, indent=2)
    
            print("*** logs saved ***")
        else: 
            print("*** logs not saved (as specified) ***")