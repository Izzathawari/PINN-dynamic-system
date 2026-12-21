import torch
import numpy as np
import torch.nn as nn

class Loss (nn.Module):

    def __init__(self, pinn, config):
        super().__init__()
        
        # save neural network
        object.__setattr__(self, 'pinn', pinn)

        # save IC
        self.x0 = config['x0']
        self.y0 = config['y0']
        self.l1_true, self.l2_true, self.m1, self.m2, self.g = config['l1'], config['l2'], config['m1'], config['m2'], config['g']
        self.x_max = config['x_domain'][1]
        self.n_epochs = config['n_epochs']

        # Learnable rod lengths (initialized away from true values)
        l1_init = float(config.get('l1_init', 0.5))
        l2_init = float(config.get('l2_init', 0.5))
        self.l1 = nn.Parameter(torch.tensor(l1_init, dtype=torch.float32))
        self.l2 = nn.Parameter(torch.tensor(l2_init, dtype=torch.float32))


    def IC(self):
      
        x0 = torch.tensor([[self.x0]], dtype=torch.float32)
        y0 = torch.tensor(self.y0, dtype=torch.float32)

        y0_pred = self.pinn.y_pred_func(x0)
        y0_pred = y0_pred.squeeze()
        
        diff = y0 - y0_pred
        loss = torch.mean(diff ** 2) 
        
        return loss

    def TRUE_data(self,t_col, rk_data):
        """
        Objectives
        ____________

        Compare predicted theta_1, theta_2 with true data
        """
        t_col = t_col.clone().detach().requires_grad_(True)
        y = self.pinn.y_pred_func(t_col)

        theta1_pred = y[:, 0:1]
        theta2_pred = y[:, 1:2]

        device = t_col.device
        th1_true = torch.tensor(rk_data["theta_1"], dtype=torch.float32, device=device).view(-1, 1)
        th2_true = torch.tensor(rk_data["theta_2"], dtype=torch.float32, device=device).view(-1, 1)

        res_th1 = theta1_pred - th1_true
        res_th2 = theta2_pred - th2_true

        return [res_th1, res_th2]

    def ODE_equations (self, t_col):

        t_col = t_col.clone().detach().requires_grad_(True)
        y = self.pinn.y_pred_func(t_col)

        theta1_pred = y[:, 0:1]
        theta2_pred = y[:, 1:2]

        omega1 = torch.autograd.grad(
            theta1_pred, t_col,
            grad_outputs=torch.ones_like(theta1_pred),
            create_graph=True,)[0]
        
        omega2 = torch.autograd.grad(
            theta2_pred, t_col,
            grad_outputs=torch.ones_like(theta2_pred),
            create_graph=True,)[0]

        alpha1_pred = torch.autograd.grad(
            omega1, t_col,
            grad_outputs=torch.ones_like(omega1),
            create_graph=True,)[0]
        alpha2_pred = torch.autograd.grad(
            omega2, t_col,
            grad_outputs=torch.ones_like(omega2),
            create_graph=True,)[0]

        delta = theta1_pred - theta2_pred

        k1 = -self.g * (2 * self.m1 + self.m2) * torch.sin(theta1_pred)
        k2 = self.m2 * self.g * torch.sin(theta1_pred - 2 * theta2_pred)
        k3 = 2 * self.m2 * torch.sin(delta)
        k4 = (
            omega2**2 * self.l2
            + omega1**2 * self.l1 * torch.cos(delta)
        )
        k5 = self.m2 * torch.cos(2 * delta)

        alpha1_ode = (
            k1 - k2 - k3 * k4
        ) / (
            self.l1 * (2 * self.m1 + self.m2 - k5)
        )

        k6 = 2 * torch.sin(delta)
        k7 = omega1**2 * self.l1 * (self.m1 + self.m2)
        k8 = self.g * (self.m1 + self.m2) * torch.cos(theta1_pred)
        k9 = omega2**2 * self.l2 * self.m2 * torch.cos(delta)

        alpha2_ode = (
            k6 * (k7 + k8 + k9)
        ) / (
            self.l2 * (2 * self.m1 + self.m2 - k5)
        )

        residual_alpha1 = alpha1_pred - alpha1_ode
        residual_alpha2 = alpha2_pred - alpha2_ode

        return [residual_alpha1, residual_alpha2]

    def F(self, t_col, rk_data):

        res_data = self.TRUE_data(t_col, rk_data)
        res_theta_1, res_theta_2 = res_data
        
        res_vec = self.ODE_equations(t_col)
        res_alpha1,res_alpha2 = res_vec
        
        loss_res_alpha1 = torch.mean(torch.square(res_alpha1))    
        loss_res_alpha2 = torch.mean(torch.square(res_alpha2))
        loss_theta_1 = torch.mean(torch.square(res_theta_1))
        loss_theta_2 = torch.mean(torch.square(res_theta_2))        

        return loss_res_alpha1 + loss_res_alpha2 + loss_theta_1 + loss_theta_2


    #_________________________________________________
    # neural network output compare to true data
    
    def ODE_equations_true_data (self, t_col, rk_data):
        """
        Aim
            Compare true and predicted angular velocity
        
        Returns
            Difference between true and predicted values
        """

        t_col = t_col.clone().detach().requires_grad_(True)
        y = self.pinn.y_pred_func(t_col)

        # Every x have (N,1) shape
        x1 = y[:, 0:1]  #theta_1
        x2 = y[:, 1:2]  #theta_2 
        
        dx1 = torch.autograd.grad(
                x1, t_col, grad_outputs=torch.ones_like(x1), create_graph=True)[0]
        dx2 = torch.autograd.grad(
                x2, t_col, grad_outputs=torch.ones_like(x2), create_graph=True)[0]
        ddx1 = torch.autograd.grad(
                dx1, t_col, grad_outputs=torch.ones_like(dx1), create_graph=True)[0]
        ddx2 = torch.autograd.grad(
                dx2, t_col, grad_outputs=torch.ones_like(dx2), create_graph=True)[0]


        device = t_col.device
        th1_true = torch.tensor(rk_data["theta_1"], dtype=torch.float32, device=device).view(-1, 1)
        th2_true = torch.tensor(rk_data["theta_2"], dtype=torch.float32, device=device).view(-1, 1)
        w1_true = torch.tensor(rk_data["w_1"], dtype=torch.float32, device=device).view(-1, 1)
        w2_true = torch.tensor(rk_data["w_2"], dtype=torch.float32, device=device).view(-1, 1)

        # True angular accelerations from exact Euler-Lagrange equations
        k1 = -self.g * ((2 * self.m1) + self.m2) * torch.sin(th1_true)
        k2 = self.m2 * self.g * torch.sin(th1_true - (2 * th2_true))
        k3 = 2 * torch.sin(th1_true - th2_true) * self.m2
        k4 = ((w2_true ** 2) * self.l2) + ((w1_true ** 2) * self.l1 * torch.cos(th1_true - th2_true))
        k5 = self.m2 * torch.cos((2 * th1_true) - (2 * th2_true))
        k6 = 2 * torch.sin(th1_true - th2_true)
        k7 = (w1_true ** 2) * self.l1 * (self.m1 + self.m2)
        k8 = self.g * (self.m1 + self.m2) * torch.cos(th1_true)
        k9 = (w2_true ** 2) * self.l2 * self.m2 * torch.cos(th1_true - th2_true)

        ddx1_true = (k1 - k2 - (k3 * k4)) / (self.l1 * ((2 * self.m1) + self.m2 - k5))
        ddx2_true = (k6 * (k7 + k8 + k9)) / (self.l2 * ((2 * self.m1) + self.m2 - k5))

        # Calculate difference between Predicted Angular Accelaration and True Value
        res_th1 = x1 - th1_true
        res_th2 = x2 - th2_true
        res_w1 = dx1 - w1_true
        res_w2 = dx2 - w2_true
        res_acc1 = ddx1 - ddx1_true # Angular Velocity
        res_acc2 = ddx2 - ddx2_true # Angular Velocity

        return [res_th1, res_th2, res_w1, res_w2, res_acc1, res_acc2]

    def F_true_data(self, t_col, rk_data):

        res_th1, res_th2, res_w1, res_w2, res_acc1, res_acc2 = self.ODE_equations_true_data(t_col, rk_data)

        loss_th = torch.mean(res_th1 ** 2) + torch.mean(res_th2 ** 2)
        loss_w = torch.mean(res_w1 ** 2) + torch.mean(res_w2 ** 2)
        # loss_w = 0
        loss_acc = torch.mean(res_acc1 ** 2) + torch.mean(res_acc2 ** 2)

        return loss_th, loss_w, loss_acc

    
    

    def F_residuals(self, x_col):
                
        res_vec = self.ODE_equations(x_col)
        res_x1, res_x2, res_x3, res_x4 = res_vec
        
        res_Fx1 = torch.abs(res_x1) 
        res_Fx2 = torch.abs(res_x2) 
        res_Fx3 = torch.abs(res_x3) 
        res_Fx4 = torch.abs(res_x4) 

        return res_Fx1, res_Fx2, res_Fx3, res_Fx4
