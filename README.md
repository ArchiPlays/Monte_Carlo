# Monte Carlo Option Pricing Engine

This repository contains the implementation used in the project *Monte Carlo Pricing of European Options*.  
The code numerically prices European call options using Monte Carlo simulation under the Black–Scholes framework and compares the results to the analytical Black–Scholes solution.

## Features
- Simulation of asset prices using the exact solution of Geometric Brownian Motion  
- Monte Carlo pricing under the risk-neutral measure  
- Variance reduction via antithetic variates  
- Convergence analysis and sensitivity analysis with respect to model parameters  

## Usage
The main scripts can be run directly to reproduce the figures and results presented in the report.  
Key parameters such as the number of simulations and model inputs can be modified in the script methods.

## Disclaimer
This code is for educational purposes only and does not constitute financial advice or a trading system.
