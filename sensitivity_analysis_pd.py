"""
Sensitivity Analysis for Path-Dependent (Asian) Options
Tests how arithmetic Asian option prices respond to changes in parameters:
- S_0: Initial stock price
- K: Strike price
- T: Time to maturity
- r: Risk-free rate

Compares MC (arithmetic Asian) vs BS (geometric Asian) sensitivities
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import mc_pricing_pd
import black_scholes

BASELINE_CONFIG = {
    "S_0": 1702,    
    "K": 1871,
    "T": 0.213,
    "r": 0.05,
    "sigma": 0.3
}

def test_sensitivity_to_param(param_name, deltas):
    results = []
    
    mc_price_base = mc_pricing_pd.monte_carlo_asian_price(**BASELINE_CONFIG, num_simulations=10000)
    bs_price_base = black_scholes.black_scholes_asian_price(**BASELINE_CONFIG)

    delta = deltas
    
    for d in delta:
        config = BASELINE_CONFIG.copy()
        config[param_name] = BASELINE_CONFIG[param_name] * (1 + d)
        
        mc_price = mc_pricing_pd.monte_carlo_asian_price(**config, num_simulations=10000)
        bs_price = black_scholes.black_scholes_asian_price(**config)
        
        delta_mc = mc_price - mc_price_base
        delta_bs = bs_price - bs_price_base
        
        delta_mc_rel = delta_mc / mc_price_base if mc_price_base != 0 else 0
        delta_bs_rel = delta_bs / bs_price_base if bs_price_base != 0 else 0
        
        results.append({"delta": d, "delta_mc_rel": delta_mc_rel, "delta_bs_rel": delta_bs_rel})
    
    rmse = compute_normalized_rmse([d['delta_mc_rel'] for d in results], [d['delta_bs_rel'] for d in results])
    print(f"Asian Option Sensitivity - RMSE between MC (Arithmetic) and BS (Geometric) relative changes for {param_name}: {rmse:.6f}")
    print("-----------------------------------------------------")
    
    results_df = pd.DataFrame(results)
    plt.figure(figsize=(10, 6))
    plt.plot(results_df['delta'], results_df['delta_mc_rel'], label='MC Arithmetic Asian', marker='o')
    plt.plot(results_df['delta'], results_df['delta_bs_rel'], label='BS Geometric Asian', marker='x')

    plt.xlabel('Relative Change in ' + param_name)
    plt.ylabel('Relative Change in Option Price')
    plt.title(f'Sensitivity of Asian Option Price to Changes in {param_name}')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'results/output_asian/sensitivity_asian_{param_name}.png')
    plt.clf()

def compute_rmse(mc_values, bs_values):
    mc_values = np.array(mc_values)
    bs_values = np.array(bs_values)
    return np.sqrt(np.mean((mc_values - bs_values)**2))

def compute_normalized_rmse(mc_values, bs_values):
    rmse = compute_rmse(mc_values, bs_values)
    scale = np.max(np.abs(bs_values))
    return rmse / scale if scale != 0 else np.nan

print("=" * 60)
print("ASIAN OPTION SENSITIVITY ANALYSIS")
print("=" * 60)
print("Comparing sensitivities of:")
print("  - MC Arithmetic Asian (path-dependent, no closed form)")
print("  - BS Geometric Asian (closed-form approximation)")
print("=" * 60)
print()
    
test_sensitivity_to_param('S_0', deltas=np.linspace(-0.2, 0.2, 9))
test_sensitivity_to_param('K', deltas=np.linspace(-0.2, 0.2, 9))
test_sensitivity_to_param('T', deltas=np.linspace(-0.2, 0.2, 9))
test_sensitivity_to_param('r', deltas=np.linspace(-0.2, 0.2, 9))
test_sensitivity_to_param('sigma', deltas=np.linspace(-0.2, 0.2, 9))

print()
print("=" * 60)
print("Sensitivity analysis complete!")
print(f"Graphs saved to: results/output_asian/")
print("=" * 60)