"""
Experiments for Path-Dependent (Asian) Options
Tests convergence and variance reduction techniques for arithmetic Asian options
using geometric Asian options as control variates.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import mc_pricing
import black_scholes
import mc_pricing_pd

BASELINE_CONFIG = {
    "S_0": 1702,    
    "K": 1871,
    "T": 0.213,
    "r": 0.05,
    "sigma": 0.3
}

def convergence_experiment():
    N = np.arange(100, 20001, 100)

    mc_prices = []

    for n in N:
        config = BASELINE_CONFIG.copy()
        
        price = mc_pricing_pd.monte_carlo_asian_price(**config, num_simulations=n)
    
        bs_price = black_scholes.black_scholes_asian_price(**config)
        
        bs_error = abs(bs_price - price)
        bs_rel_error = bs_error / bs_price if bs_price != 0 else 0
        
        mc_prices.append({"num_simulations": n, "bs_error": bs_rel_error})
            
    mc_df = pd.DataFrame(mc_prices)
    
    # plot errors vs num_simulations
    plt.figure(figsize=(12, 6))
    plt.plot(mc_df['num_simulations'], mc_df['bs_error'], label='Arithmetic Asian vs Geometric Asian Price Error', marker='x')
    plt.xlabel('Number of Simulations')
    plt.ylabel('Relative Error')
    plt.title('Monte Carlo Asian Option Pricing Errors vs Number of Simulations')
    plt.legend()
    plt.grid(True)
    plt.savefig('results/output_asian/mc_pricing_errors.png')
    
    # clear plot
    plt.clf()
    
    mc_df['smoothed_bs_error'] = mc_df['bs_error'].rolling(window=20).mean()

    plt.figure(figsize=(12, 6))
    plt.plot(mc_df['num_simulations'], mc_df['smoothed_bs_error'], label='Arithmetic Asian vs Geometric Asian Price Error', marker='x')
    plt.xlabel('Number of Simulations (log)')
    plt.ylabel('Relative Error (log)')
    plt.xscale('log')
    plt.yscale('log')
    plt.title('Monte Carlo Asian Option Pricing Errors vs Number of Simulations (Smoothed)')
    plt.legend()
    plt.grid(True)
    plt.savefig('results/output_asian/mc_pricing_errors_smoothed_log.png')
    
    plt.xscale('linear')
    plt.yscale('linear')
    plt.xlabel('Number of Simulations')
    plt.ylabel('Relative Error')
    plt.savefig('results/output_asian/mc_pricing_errors_smoothed.png')

    # run power regression on smoothed_bs_error vs num_simulations
    # error = a * N^b
    
    #clip NaNs
    mc_df = mc_df.dropna(subset=['bs_error'])
    #match lengths of input and output
    mc_df = mc_df.loc[mc_df['num_simulations'].index.intersection(mc_df['bs_error'].index)]
    
    from scipy.optimize import curve_fit
    def power_law(x, a, b):
        return a * np.power(x, b)
    popt, pcov = curve_fit(power_law, mc_df['num_simulations'], mc_df['bs_error'], maxfev=10000)
    a, b = popt
    print(f"Asian Option Convergence - Fitted power law: error = {a:.6f} * N^{b:.6f}")
    # R^2
    residuals = mc_df['bs_error'] - power_law(mc_df['num_simulations'], *popt)
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((mc_df['bs_error'] - np.mean(mc_df['bs_error']))**2)
    r_squared = 1 - (ss_res / ss_tot)
    print(f"R^2 of power law fit: {r_squared:.6f}")
    
    # 1/sqrt(N) = N^-0.5 regression and calculate R^2
    
    def inverse_sqrt(x, c):
        return c * np.power(x, -0.5)
    
    popt_inv, pcov_inv = curve_fit(inverse_sqrt, mc_df['num_simulations'], mc_df['bs_error'], maxfev=10000)
    c_inv = popt_inv[0]
    residuals = mc_df['bs_error'] - inverse_sqrt(mc_df['num_simulations'], *popt_inv)
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((mc_df['bs_error'] - np.mean(mc_df['bs_error']))**2)
    r_squared = 1 - (ss_res / ss_tot)
    print(f"Asian Option Convergence - Fitted inverse sqrt law: error = {c_inv:.6f} * N^-0.5 with R^2 = {r_squared:.6f}")

def variance_reduction_experiment():
    results = []
    config = BASELINE_CONFIG.copy()
        
    mean_std, var_std = mc_pricing.run_variance_test(mc_pricing_pd.monte_carlo_asian_price, **config, N=1000, runs=100)
    mean_ant, var_ant = mc_pricing.run_variance_test(mc_pricing_pd.monte_carlo_asian_price_av, **config, N=1000, runs=100)
    mean_cv, var_cv = mc_pricing.run_variance_test(mc_pricing_pd.monte_carlo_asian_price_cv, **config, N=1000, runs=100)
    mean_avcv, var_avcv = mc_pricing.run_variance_test(mc_pricing_pd.monte_carlo_asian_price_av_cv, **config, N=1000, runs=100)
    
    bs_asian_price = black_scholes.black_scholes_asian_price(**config)
    
    results.append({
        "S_0": config["S_0"],
        "K": config["K"],
        "T": config["T"],
        "r": config["r"],
        "sigma": config["sigma"],
        "bs_asian_price": bs_asian_price,
        "mean_std": mean_std,
        "var_std": var_std,
        "rel_var_std": var_std / bs_asian_price,
        "mean_ant": mean_ant,
        "var_ant": var_ant,
        "rel_var_ant": var_ant / bs_asian_price,
        "mean_cv": mean_cv,
        "var_cv": var_cv,
        "rel_var_cv": var_cv / bs_asian_price,
        "mean_avcv": mean_avcv,
        "var_avcv": var_avcv,
        "rel_var_avcv": var_avcv / bs_asian_price
    })
        
    results_df = pd.DataFrame(results)
    results_df.to_csv('variance_reduction_results.csv', index=False)
    
    # Summarise in print
    for _, row in results_df.iterrows():
        print(f"S_0: {row['S_0']}, K: {row['K']}, T: {row['T']}, r: {row['r']}, sigma: {row['sigma']:.6f}")
        print(f"Geometric Asian Option Price: {row['bs_asian_price']:.4f}")
        print(f"Standard MC (Arithmetic Asian): Mean = {row['mean_std']:.4f}, Variance = {row['var_std']:.6f}")
        print(f"Antithetic Variates MC (Arithmetic Asian): Mean = {row['mean_ant']:.4f}, Variance = {row['var_ant']:.6f}")
        print(f"Control Variates MC (Arithmetic Asian): Mean = {row['mean_cv']:.4f}, Variance = {row['var_cv']:.6f}")
        print(f"Antithetic + Control Variates MC (Arithmetic Asian): Mean = {row['mean_avcv']:.4f}, Variance = {row['var_avcv']:.6f}")
        print("--------------------------------------------------")
        
    # Summarize implications of data
    avg_var_std = results_df['rel_var_std'].mean()
    avg_var_ant = results_df['rel_var_ant'].mean()
    avg_var_cv = results_df['rel_var_cv'].mean()
    avg_var_avcv = results_df['rel_var_avcv'].mean()
    
    print(f"Average Variance Standard MC (Arithmetic Asian): {avg_var_std:.6f}")
    print(f"Average Variance Antithetic Variates MC (Arithmetic Asian): {avg_var_ant:.6f}")
    print(f"Average Variance Control Variates MC (Arithmetic Asian): {avg_var_cv:.6f}")
    print(f"Average Variance Antithetic + Control Variates MC (Arithmetic Asian): {avg_var_avcv:.6f}")

    print(f"Average reduction in variance (Antithetic vs Standard): {avg_var_std / avg_var_ant:.2f}x")
    print(f"Average reduction in variance (Control vs Standard): {avg_var_std / avg_var_cv:.2f}x")
    print(f"Average reduction in variance (Antithetic + Control vs Standard): {avg_var_std / avg_var_avcv:.2f}x")
    
    # Display results on graph
    labels = ['Standard MC', 'Antithetic Variates', 'Control Variates', 'AV + CV']
    variances = [avg_var_std, avg_var_ant, avg_var_cv, avg_var_avcv]
    plt.figure(figsize=(10, 6))
    plt.bar(labels, variances, color=['blue', 'darkblue', 'green', 'darkgreen'], width=0.6)
    plt.ylabel('Average Variance', fontsize=14)
    plt.title('Variance Reduction for Arithmetic Asian Options', fontsize=14)
    plt.xticks(rotation=15, ha='right')
    plt.tight_layout()
    plt.savefig('results/output_asian/variance_reduction.png')
    plt.clf()
    
    return avg_var_std, avg_var_ant, avg_var_cv, avg_var_avcv

# run variance reduction experiment multiple times to get average
NUM_EXPERIMENTS = 100
    
s_std = 0
s_ant = 0
s_cv = 0
s_avcv = 0

for i in range(NUM_EXPERIMENTS):
    print(f"Running experiment {i+1}/{NUM_EXPERIMENTS}...")
    avg_var_std, avg_var_ant, avg_var_cv, avg_var_avcv = variance_reduction_experiment()
    
    s_std += avg_var_std
    s_ant += avg_var_ant
    s_cv += avg_var_cv
    s_avcv += avg_var_avcv
    
print(f"\n=== Overall Results (Average of {NUM_EXPERIMENTS} experiments) ===")
print(f"Overall Average Variance Standard MC (Arithmetic Asian): {s_std/NUM_EXPERIMENTS:.6f}")
print(f"Overall Average Variance Antithetic Variates MC (Arithmetic Asian): {s_ant/NUM_EXPERIMENTS:.6f}")
print(f"Overall Average Variance Control Variates MC (Arithmetic Asian): {s_cv/NUM_EXPERIMENTS:.6f}")
print(f"Overall Average Variance Antithetic + Control Variates MC (Arithmetic Asian): {s_avcv/NUM_EXPERIMENTS:.6f}")

print(f"\n=== Variance Reduction Analysis ===")
print(f"Antithetic Variates Reduction: {(s_std/NUM_EXPERIMENTS) / (s_ant/NUM_EXPERIMENTS):.2f}x")
print(f"Control Variates Reduction: {(s_std/NUM_EXPERIMENTS) / (s_cv/NUM_EXPERIMENTS):.2f}x")
print(f"Combined (AV + CV) Reduction: {(s_std/NUM_EXPERIMENTS) / (s_avcv/NUM_EXPERIMENTS):.2f}x")

# percentage reduction
print(f"\n=== Percentage Variance Reduction ===")
print(f"Antithetic Variates Reduction: {100 * (1 - (s_ant/NUM_EXPERIMENTS) / (s_std/NUM_EXPERIMENTS)):.2f}%")
print(f"Control Variates Reduction: {100 * (1 - (s_cv/NUM_EXPERIMENTS) / (s_std/NUM_EXPERIMENTS)):.2f}%")
print(f"Combined (AV + CV) Reduction: {100 * (1 - (s_avcv/NUM_EXPERIMENTS) / (s_std/NUM_EXPERIMENTS)):.2f}%")

