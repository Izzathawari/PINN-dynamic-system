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


def return_log_path(config, is_rk=False):
    if is_rk:
        init_cond = config['y0']
        init_cond = "_".join(f"{round(float(x), 4):g}" for x in init_cond)
        rk_method = config["rk_method"]
        return Path("logs") / "dataset" / rk_method / init_cond / f"{rk_method}_ref.json"

    # PINN relative hyperparameter path (CustomCallback prepends directory/'logs'/log_name)
    order = config.get('log_order', ['y0', 't', 'layers', 'epochs', 'loss'])
    y0_str = ','.join(check_pi(config['y0']))
    sys_params = [config['l1'], config['l2'], config['m1'], config['m2']]

    p = Path()
    for string in order:
        if string == 'y0':
            p = p / f"y0=[{y0_str}]"
        elif string == 'sys_par':
            p = p / f"sys_par_{sys_params}"
        elif string == 't':
            norm_str = f"_norm_{config['preprocessing_domain']}" if config.get('norm_flag', True) else ''
            p = p / f"t_{config['x_domain']}{norm_str}"
        elif string == 'layers':
            p = p / f"{config['n_hidden']}x{config['n_neurons']}"
        elif string == 'epochs':
            p = p / f"n_epochs_{config['n_epochs']}"
        elif string == 'loss':
            p = p / f"lambda_IC_{config['lambda_IC']}"

    file_name = f"SD_{config['seed_data']}_SP_{config['seed_pinn']}.json"
    return p, file_name