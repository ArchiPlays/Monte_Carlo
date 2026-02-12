import numpy as np

import black_scholes

BASELINE_CONFIG = {
    "S_0": 1702,    
    "K": 1871,
    "T": 0.213,
    "r": 0.05,
    "sigma": 0.3
}

rng = np.random.default_rng(42)

def monte_carlo_call_price_antithetic(S_0, K, T, r, sigma, num_simulations=100000):
    # Antithetic variates for variance reduction
    Z = rng.normal(0, 1, num_simulations // 2)
    Z = np.concatenate((Z, -Z))
    S_T = S_0 * np.exp((r - 0.5 * sigma ** 2) * T + sigma * np.sqrt(T) * Z)
    payoffs = np.maximum(S_T - K, 0)
    discounted_payoff = np.exp(-r * T) * np.mean(payoffs)
    return discounted_payoff

def monte_carlo_call_price_control_variate(S_0, K, T, r, sigma, num_simulations=100000):
    Z = rng.normal(0, 1, num_simulations)
    S_T = S_0 * np.exp((r - 0.5 * sigma ** 2) * T + sigma * np.sqrt(T) * Z)
    payoffs = np.maximum(S_T - K, 0)

    cov = np.cov(payoffs, S_T)[0, 1]
    var_S_T = np.var(S_T)
    
    c = -cov / var_S_T if var_S_T != 0 else 0
    
    adjusted_payoffs = payoffs + c * (S_T - S_0 * np.exp(r * T))
    discounted_adjusted_payoff = np.exp(-r * T) * np.mean(adjusted_payoffs)
    
    return discounted_adjusted_payoff

def monte_carlo_call_price(S_0, K, T, r, sigma, num_simulations=100000):
    Z = rng.normal(0, 1, num_simulations)
    S_T = S_0 * np.exp((r - 0.5 * sigma ** 2) * T + sigma * np.sqrt(T) * Z)
    payoffs = np.maximum(S_T - K, 0)
    discounted_payoff = np.exp(-r * T) * np.mean(payoffs)
    return discounted_payoff

def run_variance_test(mc_function, S_0,K,T,r,sigma,N, runs=1000):
    estimates = []
    for _ in range(runs):
        price = mc_function(S_0, K, T, r, sigma, num_simulations=N)
        estimates.append(price)

    estimates = np.array(estimates)
    mean = np.mean(estimates)
    variance = np.var(estimates, ddof=1)  # sample variance

    return mean, variance

if __name__ == "__main__":
    mean_std, var_std = run_variance_test(monte_carlo_call_price, **BASELINE_CONFIG, N=10000)
    mean_ant, var_ant = run_variance_test(monte_carlo_call_price_antithetic, **BASELINE_CONFIG, N=10000)
    mean_ctr, var_ctr = run_variance_test(monte_carlo_call_price_control_variate, **BASELINE_CONFIG, N=10000)

    print(f"Standard MC: Mean = {mean_std:.4f}, Variance = {var_std:.6f}")
    print(f"Antithetic Variates MC: Mean = {mean_ant:.4f}, Variance = {var_ant:.6f}")
    print(f"Control Variate MC: Mean = {mean_ctr:.4f}, Variance = {var_ctr:.6f}")
    
