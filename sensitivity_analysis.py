import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import mc_heston_pricing
import mc_pricing
import black_scholes

BASELINE_CONFIG = {
    "S_0": 1702,    
    "K": 1871,
    "T": 0.213,
    "r": 0.05,
    "sigma": 0.3
}

BASELINE_CONFIG_HESTON = {
    "S_0": 1702,
    "K": 1871,
    "T": 0.213,
    "r": 0.05,
    "V_0": 0.04,
    "kappa": 1.5,
    "theta": 0.04,
    "sigma_v": 0.3,
    "rho": -0.7
}

def test_sensitivity_to_param(param_name, deltas):
    results = []
    
    mc_price_base = mc_pricing.monte_carlo_call_price(**BASELINE_CONFIG, num_simulations=10000)
    bs_price_base = black_scholes.black_scholes_call_price(**BASELINE_CONFIG)
    heston_price_base = mc_heston_pricing.heston_mc_price(**BASELINE_CONFIG_HESTON, N=10000)[0]

    delta = deltas
    
    for d in delta:
        config = BASELINE_CONFIG.copy()
        config[param_name] = BASELINE_CONFIG[param_name] * (1 + d)
        
        config_heston = BASELINE_CONFIG_HESTON.copy()
        config_heston[param_name] = BASELINE_CONFIG_HESTON[param_name] * (1+ d)
        
        mc_price = mc_pricing.monte_carlo_call_price(**config, num_simulations=10000)
        bs_price = black_scholes.black_scholes_call_price(**config)
        heston_price = mc_heston_pricing.heston_mc_price(**config_heston, N=10000)[0]
        
        delta_mc = mc_price - mc_price_base
        delta_bs = bs_price - bs_price_base
        delta_heston = heston_price - heston_price_base
        
        delta_mc_rel = delta_mc / mc_price_base if mc_price_base != 0 else 0
        delta_bs_rel = delta_bs / bs_price_base if bs_price_base != 0 else 0
        delta_heston_rel = delta_heston / heston_price_base if heston_price_base != 0 else 0
        
        results.append({"delta": d, "delta_mc_rel": delta_mc_rel, "delta_bs_rel": delta_bs_rel, "delta_heston_rel": delta_heston_rel})
    
    rmse = compute_normalized_rmse([d['delta_mc_rel'] for d in results], [d['delta_bs_rel'] for d in results])
    print(f"RMSE between Monte Carlo C and Black-Scholes relative changes for {param_name}: {rmse:.6f}")
    print(f"RMSE between Monte Carlo C and Heston relative changes for {param_name}: {compute_normalized_rmse([d['delta_mc_rel'] for d in results], [d['delta_heston_rel'] for d in results]):.6f}")
    print("-----------------------------------------------------")
    
    results_df = pd.DataFrame(results)
    plt.figure(figsize=(10, 6))
    plt.plot(results_df['delta'], results_df['delta_mc_rel'], label='Monte Carlo Relative Change', marker='o')
    plt.plot(results_df['delta'], results_df['delta_bs_rel'], label='Black-Scholes Relative Change', marker='x')
    plt.plot(results_df['delta'], results_df['delta_heston_rel'], label='Heston Relative Change', marker='s')
    plt.xlabel('Relative Change in ' + param_name)
    plt.ylabel('Relative Change in Price')
    plt.title('Sensitivity of Option Price to Changes in ' + param_name)
    plt.legend()
    plt.grid(True)
    plt.savefig(f'sensitivity_{param_name}.png')

def compute_rmse(mc_values, bs_values):
    mc_values = np.array(mc_values)
    bs_values = np.array(bs_values)
    return np.sqrt(np.mean((mc_values - bs_values)**2))

def compute_normalized_rmse(mc_values, bs_values):
    rmse = compute_rmse(mc_values, bs_values)
    scale = np.max(np.abs(bs_values))
    return rmse / scale if scale != 0 else np.nan

def compute_heston_normalized_rmse(mc_values, heston_values):
    rmse = compute_rmse(mc_values, heston_values)
    scale = np.max(np.abs(heston_values))
    return rmse / scale if scale != 0 else np.nan
    
test_sensitivity_to_param('S_0', deltas=np.linspace(-0.2, 0.2, 9))
test_sensitivity_to_param('K', deltas=np.linspace(-0.2, 0.2, 9))
test_sensitivity_to_param('T', deltas=np.linspace(-0.2, 0.2, 9))
test_sensitivity_to_param('r', deltas=np.linspace(-0.2, 0.2, 9))