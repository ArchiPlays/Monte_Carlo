import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import mc_pricing
import black_scholes

BASELINE_CONFIG = {
    "S0": 1702,    
    "K": 1871,
    "T": 0.213,
    "r": 0.05,
    "sigma": 0.3
}

def convergence_experiment():
    N = np.arange(100, 20001, 100)

    mc_prices = []

    df = pd.read_csv('input_data.csv')

    for n in N:
        config = BASELINE_CONFIG.copy()
        
        price = mc_pricing.monte_carlo_call_price(**config, num_simulations=n)
    
        bs_price = black_scholes.black_scholes_call_price(**config)
        
        bs_error = abs(bs_price - price)
        bs_rel_error = bs_error / bs_price if bs_price != 0 else 0
        
        mc_prices.append({"num_simulations": n, "bs_error": bs_rel_error})
            
    mc_df = pd.DataFrame(mc_prices)
    
    # plot errors vs num_simulations
    plt.figure(figsize=(12, 6))
    plt.plot(mc_df['num_simulations'], mc_df['bs_error'], label='Black-Scholes Price Error', marker='x')
    plt.xlabel('Number of Simulations')
    plt.ylabel('Relative Error')
    plt.title('Monte Carlo Pricing Errors vs Number of Simulations')
    plt.legend()
    plt.grid(True)
    plt.savefig('mc_pricing_errors.png')
    
    # clear plot
    plt.clf()
    
    mc_df['smoothed_bs_error'] = mc_df['bs_error'].rolling(window=20).mean()

    plt.figure(figsize=(12, 6))
    plt.plot(mc_df['num_simulations'], mc_df['smoothed_bs_error'], label='Black-Scholes Price Error', marker='x')
    plt.xlabel('Number of Simulations (log)')
    plt.ylabel('Relative Error (log)')
    plt.xscale('log')
    plt.yscale('log')
    plt.title('Monte Carlo Pricing Errors vs Number of Simulations')
    plt.legend()
    plt.grid(True)
    plt.savefig('mc_pricing_errors_smoothed_log.png')
    
    plt.xscale('linear')
    plt.yscale('linear')
    plt.xlabel('Number of Simulations')
    plt.ylabel('Relative Error')
    plt.savefig('mc_pricing_errors_smoothed.png')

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
    print(f"Fitted power law: error = {a:.6f} * N^{b:.6f}")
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
    print(f"Fitted inverse sqrt law: error = {c_inv:.6f} * N^-0.5 with R^2 = {r_squared:.6f}")

def variance_reduction_experiment():
    results = []
    config = BASELINE_CONFIG.copy()
        
    mean_std, var_std = mc_pricing.run_variance_test(mc_pricing.monte_carlo_call_price, **config, N=1000)
    mean_ant, var_ant = mc_pricing.run_variance_test(mc_pricing.monte_carlo_call_price_antithetic, **config, N=1000)
    
    market_price = black_scholes.black_scholes_call_price(**config)
    
    results.append({
        "S0": config["S0"],
        "K": config["K"],
        "T": config["T"],
        "r": config["r"],
        "sigma": config["sigma"],
        "market_price": market_price,
        "mean_std": mean_std,
        "var_std": var_std,
        "rel_var_std": var_std / market_price,
        "mean_ant": mean_ant,
        "var_ant": var_ant,
        "rel_var_ant": var_ant / market_price
    })
        
    results_df = pd.DataFrame(results)
    results_df.to_csv('variance_reduction_results.csv', index=False)
    
    # Summarise in print
    for _, row in results_df.iterrows():
        print(f"S0: {row['S0']}, K: {row['K']}, T: {row['T']}, r: {row['r']}, sigma: {row['sigma']:.6f}")
        print(f"Market Price: {row['market_price']:.4f}")
        print(f"Standard MC: Mean = {row['mean_std']:.4f}, Variance = {row['var_std']:.6f}")
        print(f"Antithetic Variates MC: Mean = {row['mean_ant']:.4f}, Variance = {row['var_ant']:.6f}")
        print("--------------------------------------------------")
        
    # Summarize implications of data
    avg_var_std = results_df['rel_var_std'].mean()
    avg_var_ant = results_df['rel_var_ant'].mean()
    
    print(f"Average Variance Standard MC: {avg_var_std:.6f}")
    print(f"Average Variance Antithetic Variates MC: {avg_var_ant:.6f}")

    print(f"Average reduction in variance: {avg_var_std / avg_var_ant:.2f}x")
    
    # Display results on graph
    labels = ['Standard MC', 'Antithetic Variates MC']
    variances = [avg_var_std, avg_var_ant]
    plt.figure(figsize=(8, 5))
    plt.bar(labels, variances, color=['blue', 'darkblue'],width=0.35)
    plt.ylabel('Average Variance', fontsize=14)
    plt.title('Variance Reduction using Antithetic Variates', fontsize=14)
    plt.savefig('variance_reduction.png')
    
    return avg_var_std, avg_var_ant

# run variance reduction experiment multiple times to get average
    
s_std = 0
s_ant = 0

for _ in range(1000):
    avg_var_std, avg_var_ant = variance_reduction_experiment()
    
    s_std += avg_var_std
    s_ant += avg_var_ant
    
print(f"Overall Average Variance Standard MC: {s_std/1000:.6f}")
print(f"Overall Average Variance Antithetic Variates MC: {s_ant/1000:.6f}")

# run convergence experiment
convergence_experiment()