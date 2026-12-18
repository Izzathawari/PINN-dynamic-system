from pathlib import Path
from decimal import Decimal
import numpy as np


def check_pi(y, div_str='_'):
    y_copy = []
    for yi in y:
        if yi == 0:
            y_copy.append('0')
        elif abs(Decimal(yi / np.pi).as_tuple().exponent) == 0:
            y_copy.append(str(Decimal(yi / np.pi)) + 'pi')
        elif abs(Decimal(np.pi / yi).as_tuple().exponent) == 0:
            y_copy.append('pi' + div_str + str(Decimal(np.pi / yi)))
        else:
            y_copy.append(str(np.round(yi, 3)))
    return y_copy


def return_log_path(config, is_rk: bool =False, is_plot : bool = False, is_log : bool = False):
    """
    Arguments
    ---------
    config
        Config file
    
    is_rk
        If is_rk == True, return the RK reference file directory
    
    is_plot
        If is_plot == True, return plot directory
    
    is_log
        If is_log == True, return log directory
    """
    if is_rk:
        init_cond = config['y0']
        init_cond = "_".join(f"{round(float(x), 4):g}" for x in init_cond)
        rk_method = config["rk_method"]
        return Path("logs") / "dataset" / rk_method / init_cond / f"{rk_method}_ref.json"

    if is_plot and is_log:
        raise ValueError("Specify only one of 'is_plot=True' or 'is_log=True'.")
    
    # PINN relative hyperparameter path (CustomCallback prepends directory/'logs'/log_name)
    order = config.get('log_order', ['y0', 't', 'layers', 'epochs', 'exp_type'])
    y0_str = ','.join(check_pi(config['y0']))
    sys_params = [config['l1'], config['l2'], config['m1'], config['m2']]

    p = Path()
    for string in order:
        if string == 'y0':
            p = p / f"{y0_str}"
        elif string == 'sys_par':
            p = p / f"sys_par_{sys_params}"
        elif string == 't':
            norm_str = f"_norm_{config['preprocessing_domain']}" if config.get('norm_flag', True) else ''
            p = p / f"t_{config['x_domain']}{norm_str}"
        elif string == 'layers':
            p = p / f"{config['n_hidden']}x{config['n_neurons']}"
        elif string == 'epochs':
            p = p / f"n_epochs_{config['n_epochs']}"
        elif string == 'exp_type':
            exp_type = config.get('exp_type', 'continuous')
            p = p / f"{exp_type}"

    base_name = f"SD_{config['seed_data']}_SP_{config['seed_pinn']}"
    if is_plot:
        file_name = f"{base_name}.png"
    elif is_log:
        file_name = f"{base_name}.json"
    else:
        raise ValueError("Either 'is_plot' or 'is_log' must be True.")

    return p, file_name