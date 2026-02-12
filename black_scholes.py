from math import log, sqrt, exp
from scipy.stats import norm

BASELINE_CONFIG = {
    "S_0": 1702,    
    "K": 1871,
    "T": 0.213,
    "r": 0.05,
    "sigma": 0.3
}

def black_scholes_call_price(S_0, K, T, r, sigma):
    d1 = (log(S_0 / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)

    call_price = S_0 * norm.cdf(d1) - K * exp(-r * T) * norm.cdf(d2)
    return call_price

def black_scholes_asian_price(S_0, K, T, r, sigma): 
    sigma_g = sigma / sqrt(3)
    dstar = 0.5 * (r - 1/6 * sigma ** 2)*T
    
    d1 = (log(S_0 / K) + 0.5 * (r + 1/6 * sigma ** 2) * T) / (sigma_g * sqrt(T))
    d2 = d1 - sigma_g * sqrt(T)
    
    return S_0 * exp(dstar) * norm.cdf(d1) - K * norm.cdf(d2)