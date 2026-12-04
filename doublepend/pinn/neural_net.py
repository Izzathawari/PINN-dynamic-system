import numpy as np
import torch
import torch.optim as optim
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.optim import lr_scheduler
from pinn.data_loader import DataLoader
from pinn.loss_functions import Loss
from pinn.callback import CustomCallback


class PhysicsInformedNN (nn.Module):

    def __init__(self, config, verbose):
        super().__init__()

        # build the neural network
        self.build_network(config, verbose=True)  
          
        # create data_loader instance
        self.data_loader = DataLoader(config, flag_save_rk_data=True)  
        self.rk_method = config.get('rk_method')
        self.t_col, self.rk_data = self.data_loader.get_RK_data()
        self.t_train, self.train_data, self.t_val, self.val_data = self.data_loader.split_train_val(self.rk_data)
        
        # create loss instance
        self.loss = Loss(self, config)
        
        # create callback instance
        self.callback = CustomCallback(config, self.net)   
        self.save_data = config.get('save_data',False)

        # preprocessing setting
        self.norm = config.get('norm_flag',True)
        self.x_domain = config['x_domain']
        self.preprocessing_domain = config['preprocessing_domain']
        
        # parameters for training
        self.n_epochs = config['n_epochs']
        self.learning_rate = config['learning_rate']
        self.decay_rate = config['decay_rate']
        self.lambda_IC = config['lambda_IC']

        print('*** PINN build & initialized ***')


    def build_network (self, config, verbose):

        torch.manual_seed(config['seed_pinn'])

        #layer setting
        in_dim = config['n_input']
        n_hidden = config['n_hidden']     
        n_neurons = config['n_neurons']      
        n_output = config['n_output']

        activations = {
            "tanh": nn.Tanh,
            "swish": nn.SiLU,
            "silu": nn.SiLU,
            "sigmoid": nn.Sigmoid,
        }
        act_name = config["activation"].lower()
        act_cls = activations[act_name]

        layers = []

        for _ in range(n_hidden):
            layers.append(nn.Linear(in_dim, n_neurons))
            layers.append(act_cls())
            in_dim = n_neurons

        layers.append(nn.Linear(in_dim, n_output))

        self.net = nn.Sequential(*layers)

        if verbose:
            print(self.net)


    # --------------------------------------------------------------------------
    # Normalization of input vector
    def normalization(self, X):
    #   print('Feature scaling performed')
      X_norm = (X - self.x_domain[0]) / (self.x_domain[1] - self.x_domain[0])
      X_norm = X_norm * (self.preprocessing_domain[1] - self.preprocessing_domain[0]) + self.preprocessing_domain[0]
      return X_norm

    # --------------------------------------------------------------------------
    # Call neural network with normalized input
    def forward (self, X):
        if self.norm == True:
            X_norm = self.normalization(X)

        else:
            X_norm = X

        return self.net(X_norm)

    # --------------------------------------------------------------------------
    # NN predict the system vector
    # Input: t
    # Output: [th1, th2, w1, w2]
    def y_pred_func(self, x_line):
        if not x_line.requires_grad:
            x_line = x_line.clone().detach().requires_grad_(True)

        # Feed forward the x_line (time) as NN input
        theta = self(x_line)  # shape (N, 2)

        
        return theta  # shape (N, 2)

    ##############################################################################
    ##############################################################################  

    # --------------------------------------------------------------------------
    # Train neural network
    def train(self):

        #optimizer
        self.optimizer = optim.Adam(self.parameters(), lr=self.learning_rate)
        self.scheduler = lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=lambda step: self.decay_rate ** (step / 1000.0)
        )
        
        print("Training started...")
        for epoch in range(self.n_epochs):


            train_logs = self.train_steps()
            self.callback.write_logs(train_logs, epoch)

            if epoch % 500 == 0:
                print(
                    f"Epoch {epoch}: loss_train={train_logs['loss_train']:.4f}, "
                    f"loss_th={train_logs['loss_th']:.4f}, "
                    f"loss_w={train_logs['loss_w']:.4f}"
                    f"loss_acc={train_logs['loss_acc']:.4f}")
                
        log = self.validate ()
        self.callback.write_logs(log, self.n_epochs)
        
        # save logs
        self.callback.save_logs()
        print("Training finished!")


    def train_steps(self):
        """
        Use train data (time, state)
        
        Input 
            Time as NN input

        Output
            State [theta1, theta2, w1, w2]
        """
        self.optimizer.zero_grad()

        # Data loss
        # loss_IC = self.loss.IC() 

        # Physics loss
        loss_th, loss_w, loss_acc = self.loss.F_true_data(self.t_train,self.train_data)
        
        # Weighted physics loss
        loss_F_weighted =  loss_th + loss_w + loss_acc 

        # Training loss
        loss_train = loss_F_weighted
        # loss_train = ( self.lambda_IC * loss_IC + loss_F_weighted  ) / ( 1 + self.lambda_IC )

        #Brackprop & update
        loss_train.backward()
        self.optimizer.step()
        self.scheduler.step()

        train_logs = {
            'loss_train': loss_train.item(),
            'loss_th': loss_th.item(),
            'loss_w': loss_w.item(),
            'loss_acc': loss_acc.item(),
        }

        return train_logs

    def validate(self):
            # Input time in validation range time domain
            t_val = self.t_val.clone().detach().requires_grad_(True)
            theta_val = self.y_pred_func(t_val)

            w1_val = torch.autograd.grad(
            theta_val[:, 0:1], t_val, grad_outputs=torch.ones_like(theta_val[:, 0:1]),retain_graph=True,)[0]
            w2_val = torch.autograd.grad(
                theta_val[:, 1:2], t_val, grad_outputs=torch.ones_like(theta_val[:, 1:2]))[0]
            
            y_pred_val = torch.cat((theta_val, w1_val, w2_val), dim=1)  # shape (N, 4)

            y_true_val = torch.tensor(
                np.column_stack([
                    self.val_data["theta_1"],
                    self.val_data["theta_2"],
                    self.val_data["w_1"],
                    self.val_data["w_2"],]),
        
                dtype=torch.float32,
                device=y_pred_val.device,)

            err = y_pred_val - y_true_val
            err[:, 0] = torch.remainder(err[:, 0] + torch.pi, 2 * torch.pi) - torch.pi
            err[:, 1] = torch.remainder(err[:, 1] + torch.pi, 2 * torch.pi) - torch.pi

            val_mse = torch.mean(err ** 2).item()

            print(
                f"Validation MSE [{self.val_data['t'][0]:.2f}, {self.val_data['t'][-1]:.2f}s]: "
                f"total={val_mse:.6f} | " )
                
            
            log = { 'x_line': self.t_val.detach().cpu().numpy().tolist(),
                    'y_pred_val': y_pred_val.detach().cpu().numpy().tolist(),
                    'y_true_val': y_true_val.detach().cpu().numpy().tolist(),

                    }
            return log




if __name__ == "__main__":

    from utils import rk_solve
    import numpy as np
    from configs.config_loader import load_config, print_config
    from pinn import neural_net
    from utils.plot import plot_raw_normalize, plot_rk_45, plot_pinn_results
    from utils.write_log_helper import return_log_path
    from pinn.callback import CustomCallback
    from pinn.neural_net import PhysicsInformedNN

    theta = 150*np.pi/180
    y0 = [theta, theta, 0, 0] 
    config_file = "configs/default.yaml"
    config_update = {

                    'y0': y0,
                    'n_epochs': 50000,
                    "rk_method": "RK4",
                    "x_domain": [0, 8],
                    "val_domain": [8, 10],
                    "preprocessing_domain": [-1,1],
                    "learning_rate": 0.01,
                    "n_hidden": 5,
                    "n_neurons": 30,
                    "activation": 'tanh', 

                    }


    config = load_config(config_file, config_update)

    callback = CustomCallback(config)


    # # Create an instance of the PINN model
    pinn = PhysicsInformedNN(config, verbose=True)

    # Train the model instance
    pinn.train() 

    log = pinn.callback.log

    #  Eg: 
    #   logs/default/y0=[1.6,0,0,0]/t_[0, 3]_norm_[-5, 5]/4x30/n_epochs_25000/lambda_IC_1/SD_0_SP_3.json


    plot_pinn_results(log)

