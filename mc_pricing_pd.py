import numpy as np

import black_scholes as bs

BASELINE_CONFIG = {
    "S_0": 1702,    
    "K": 1871,
    "T": 0.213,
    "r": 0.05,
    "sigma": 0.3
}

def monte_carlo_asian_price(S_0, K, T, r, sigma, num_simulations=100000):
    dt = T / 252  # daily steps
    num_steps = int(T / dt)
    
    # Simulate price paths
    Z = np.random.normal(0, 1, (num_simulations, num_steps))
    S_t = np.zeros_like(Z)
    S_t[:, 0] = S_0
    
    for t in range(1, num_steps):
        S_t[:, t] = S_t[:, t-1] * np.exp((r - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * Z[:, t-1])
    
    S_avg = np.mean(S_t, axis=1)
    
    payoffs = np.maximum(S_avg - K, 0)
    
    discounted_payoff = np.exp(-r * T) * np.mean(payoffs)
    
    return discounted_payoff

def monte_carlo_asian_price_av(S_0, K, T, r, sigma, num_simulations=100000):
    """Monte Carlo Asian option pricing with Antithetic Variates"""
    dt = T / 252  # daily steps
    num_steps = int(T / dt)
    
    # Generate random normals for half the simulations
    Z = np.random.normal(0, 1, (num_simulations // 2, num_steps))
    
    # Simulate price paths for Z
    S_t_pos = np.zeros_like(Z)
    S_t_pos[:, 0] = S_0
    
    for t in range(1, num_steps):
        S_t_pos[:, t] = S_t_pos[:, t-1] * np.exp((r - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * Z[:, t])
    
    # Simulate price paths for -Z (antithetic paths)
    S_t_neg = np.zeros_like(Z)
    S_t_neg[:, 0] = S_0
    
    for t in range(1, num_steps):
        S_t_neg[:, t] = S_t_neg[:, t-1] * np.exp((r - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * (-Z[:, t]))
    
    # Calculate arithmetic average prices
    S_avg_pos = np.mean(S_t_pos, axis=1)
    S_avg_neg = np.mean(S_t_neg, axis=1)
    
    # Calculate payoffs
    payoffs_pos = np.maximum(S_avg_pos - K, 0)
    payoffs_neg = np.maximum(S_avg_neg - K, 0)
    
    # Average the antithetic pairs
    payoffs = (payoffs_pos + payoffs_neg) / 2
    
    # Discount payoffs back to present value
    discounted_payoff = np.exp(-r * T) * np.mean(payoffs)
    
    return discounted_payoff

def monte_carlo_asian_price_cv(S_0, K, T, r, sigma, num_simulations=100000):
    """Monte Carlo Asian option pricing with Control Variates (using geometric Asian option)"""
    dt = T / 252  # daily steps
    num_steps = int(T / dt)
    
    # Simulate price paths
    Z = np.random.normal(0, 1, (num_simulations, num_steps))
    S_t = np.zeros_like(Z)
    S_t[:, 0] = S_0
    
    for t in range(1, num_steps):
        S_t[:, t] = S_t[:, t-1] * np.exp((r - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * Z[:, t-1])
    
    S_avg_arithmetic = np.mean(S_t, axis=1)
    arithmetic_payoffs = np.maximum(S_avg_arithmetic - K, 0)
    
    S_avg_geometric = np.exp(np.mean(np.log(S_t), axis=1))
    geometric_payoffs = np.maximum(S_avg_geometric - K, 0)
    
    discount = np.exp(-r * T)
    
    geometric_exact = bs.black_scholes_asian_price(S_0, K, T, r, sigma)
    
    arithmetic_payoffs_disc = discount * arithmetic_payoffs
    geometric_payoffs_disc = discount * geometric_payoffs
    
    cov = np.cov(arithmetic_payoffs_disc, geometric_payoffs_disc)[0, 1]
    var = np.var(geometric_payoffs_disc)
    beta = cov / var if var != 0 else 0
    
    # Apply control variate adjustment
    arithmetic_payoffs_cv = arithmetic_payoffs_disc + beta * (geometric_exact - geometric_payoffs_disc)
    
    # Calculate the mean
    discounted_payoff = np.mean(arithmetic_payoffs_cv)
    
    return discounted_payoff

def monte_carlo_asian_price_av_cv(S_0, K, T, r, sigma, num_simulations=100000):
    """Monte Carlo Asian option pricing with both Antithetic Variates and Control Variates"""
    dt = T / 252  # daily steps
    num_steps = int(T / dt)
    
    # Generate random normals for half the simulations
    Z = np.random.normal(0, 1, (num_simulations // 2, num_steps))
    
    # Simulate price paths for Z
    S_t_pos = np.zeros_like(Z)
    S_t_pos[:, 0] = S_0
    
    for t in range(1, num_steps):
        S_t_pos[:, t] = S_t_pos[:, t-1] * np.exp((r - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * Z[:, t-1])
    
    # Simulate price paths for -Z (antithetic paths)
    S_t_neg = np.zeros_like(Z)
    S_t_neg[:, 0] = S_0
    
    for t in range(1, num_steps):
        S_t_neg[:, t] = S_t_neg[:, t-1] * np.exp((r - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * (-Z[:, t-1]))
    
    # Arithmetic Asian option payoffs for both paths
    S_avg_arithmetic_pos = np.mean(S_t_pos, axis=1)
    S_avg_arithmetic_neg = np.mean(S_t_neg, axis=1)
    arithmetic_payoffs_pos = np.maximum(S_avg_arithmetic_pos - K, 0)
    arithmetic_payoffs_neg = np.maximum(S_avg_arithmetic_neg - K, 0)
    
    # Geometric Asian option payoffs for both paths (control variable)
    S_avg_geometric_pos = np.exp(np.mean(np.log(S_t_pos), axis=1))
    S_avg_geometric_neg = np.exp(np.mean(np.log(S_t_neg), axis=1))
    geometric_payoffs_pos = np.maximum(S_avg_geometric_pos - K, 0)
    geometric_payoffs_neg = np.maximum(S_avg_geometric_neg - K, 0)
    
    # Average the antithetic pairs
    arithmetic_payoffs = (arithmetic_payoffs_pos + arithmetic_payoffs_neg) / 2
    geometric_payoffs = (geometric_payoffs_pos + geometric_payoffs_neg) / 2
    
    # Discount factor
    discount = np.exp(-r * T)
    
    # Get the exact geometric Asian option price from Black-Scholes (already discounted)
    geometric_exact = bs.black_scholes_asian_price(S_0, K, T, r, sigma)
    
    # Discount the MC payoffs
    arithmetic_payoffs_disc = discount * arithmetic_payoffs
    geometric_payoffs_disc = discount * geometric_payoffs
    
    # Calculate the optimal beta (covariance / variance)
    cov = np.cov(arithmetic_payoffs_disc, geometric_payoffs_disc)[0, 1]
    var = np.var(geometric_payoffs_disc)
    beta = cov / var if var != 0 else 0
    
    # Apply control variate adjustment
    arithmetic_payoffs_cv = arithmetic_payoffs_disc + beta * (geometric_exact - geometric_payoffs_disc)
    
    # Calculate the mean
    discounted_payoff = np.mean(arithmetic_payoffs_cv)
    
    return discounted_payoff

if __name__ == "__main__":
    bs_price = bs.black_scholes_asian_price(**BASELINE_CONFIG)
    
    price_av = monte_carlo_asian_price_av(**BASELINE_CONFIG, num_simulations=100000)
    price_cv = monte_carlo_asian_price_cv(**BASELINE_CONFIG, num_simulations=100000)
    price_av_cv = monte_carlo_asian_price_av_cv(**BASELINE_CONFIG, num_simulations=100000)

    print(f"Monte Carlo Asian Price (Antithetic Variates): {price_av:.4f}")
    print(f"Monte Carlo Asian Price (Control Variates): {price_cv:.4f}")
    print(f"Monte Carlo Asian Price (Antithetic + Control Variates): {price_av_cv:.4f}")
    
    print(f"Black-Scholes Asian Price: {bs_price:.4f}")