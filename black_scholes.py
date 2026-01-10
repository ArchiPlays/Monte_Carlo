BASELINE_CONFIG = {
    "S_0": 1702,    
    "K": 1871,
    "T": 0.213,
    "r": 0.05,
    "sigma": 0.3
}

def black_scholes_call_price(S_0, K, T, r, sigma):
    from math import log, sqrt, exp
    from scipy.stats import norm

    d1 = (log(S_0 / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)

    call_price = S_0 * norm.cdf(d1) - K * exp(-r * T) * norm.cdf(d2)
    return call_price

def calculate_implied_volatility(S0, K, T, r, market_price, tol=1e-6, max_iterations=100):
    sigma_low = 1e-6
    sigma_high = 1.0
    for i in range(max_iterations):
        sigma_mid = (sigma_low + sigma_high) / 2
        price_mid = black_scholes_call_price(S0, K, T, r, sigma_mid)
        if abs(price_mid - market_price) < tol:
            return sigma_mid
        if price_mid < market_price:
            sigma_low = sigma_mid
        else:
            sigma_high = sigma_mid
    return (sigma_low + sigma_high) / 2