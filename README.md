# 🎰 Monte Carlo Options Pricing

A Jupyter notebook for pricing European options using Monte Carlo simulation — GPU-accelerated with CuPy, interactive with ipywidgets, and benchmarked against the analytical Black-Scholes formula.

---

## What this is

This notebook walks through the full pipeline of pricing a European call or put option from scratch: simulating thousands of stock price paths, computing payoffs, discounting them back to today, and comparing the result against the known Black-Scholes answer.

It's built to be educational *and* practical. Every section is self-contained, the math is explained inline, and you can adjust parameters with sliders rather than hunting through code.

---

## What's inside

**Section 1 — Environment Setup**
Detects whether a CUDA GPU is available and loads CuPy for GPU-accelerated array operations. Falls back to NumPy gracefully if no GPU is found. You'll see a clear message telling you which compute backend you're running on.

**Section 2 — Core Monte Carlo Engine**
The heart of the notebook. Three functions:

- `simulate_paths()` — generates stock price paths using Geometric Brownian Motion (GBM). All random shocks are drawn at once as a matrix, making this fast whether you're running 1,000 or 100,000 simulations.
- `price_option()` — takes the simulated terminal prices, computes call or put payoffs, and discounts back to present value. Also returns a standard error so you know how confident to be in the estimate.
- `black_scholes()` — the closed-form analytical price. Used purely as a benchmark to measure how close Monte Carlo gets.

**Section 3 — Interactive Simulation**
The main user-facing section. Adjust sliders for stock price, strike price, risk-free rate, volatility, time to expiry, and number of simulations — then hit Run. You get:

- A spaghetti plot of simulated price paths (green = ending in-the-money, red = out-of-the-money)
- Distribution of final stock prices split by ITM/OTM
- Distribution of option payoffs with the percentage of paths expiring worthless
- A summary card comparing the Monte Carlo price to Black-Scholes with a 95% confidence interval

**Section 4 — Convergence Analysis**
Answers the question: *"How many simulations do I actually need?"* Runs 50,000 paths once, then shows how the cumulative price estimate tightens around the Black-Scholes price as N grows. The standard error plot (log-log scale) confirms the expected 1/√N decay — doubling accuracy costs 4× the compute.

**Section 5 — Sensitivity Analysis**
Sweeps a grid of volatility × strike combinations and renders a heatmap of option prices. Also plots price vs. strike as separate curves for each volatility level. Good for building intuition about how these two parameters interact — particularly useful when comparing deep OTM vs. ATM vs. ITM options.

---

## The math (briefly)

Stock prices are modeled as:

```
S(t + Δt) = S(t) · exp((r - σ²/2)·Δt + σ·√Δt · Z)
```

where `Z ~ N(0,1)` is a standard normal random shock. This is Geometric Brownian Motion — the same assumption that underlies Black-Scholes, which is why the two methods should agree as the number of simulations grows.

Option price = discounted expected payoff:
- **Call**: `max(S_T - K, 0)` averaged over all paths, discounted by `e^(-rT)`
- **Put**: `max(K - S_T, 0)` averaged over all paths, discounted by `e^(-rT)`

---

## Setup

**Install dependencies:**

```bash
pip install numpy matplotlib scipy ipywidgets
```

**For GPU acceleration (optional, requires an NVIDIA GPU + CUDA 12.x):**

```bash
pip install cupy-cuda12x
```

If CuPy isn't available, the notebook automatically falls back to NumPy — everything still works, just slower at high simulation counts.

**Run the notebook:**

```bash
jupyter notebook monte_carlo_options.ipynb
```

Make sure to enable ipywidgets if the sliders don't show up:

```bash
jupyter nbextension enable --py widgetsnbextension
```

---

## Parameters

| Parameter | Symbol | Description |
|---|---|---|
| Stock Price | S₀ | Current price of the underlying asset |
| Strike Price | K | Price at which the option can be exercised |
| Risk-free Rate | r | Annualised risk-free interest rate (e.g. 0.05 = 5%) |
| Volatility | σ | Annualised volatility of the stock (e.g. 0.20 = 20%) |
| Time to Expiry | T | Time until expiration, in years |
| Simulations | N | Number of Monte Carlo paths (more = more accurate, slower) |

---

## Notes

- Simulation paths use daily time steps (252 per year), which matches standard trading-day conventions.
- Results are seeded by default (`seed=42`) for reproducibility — change this if you want different random draws each run.
- The 95% confidence interval on the Monte Carlo price is `± 1.96 × standard_error`. At 10,000 simulations, this is typically within a few cents of the Black-Scholes price for standard parameters.
- The sensitivity heatmap runs `strikes × volatilities` independent pricing calls, so it can take a moment at higher simulation counts — keep `n_sims` at 5,000–10,000 for interactive use.
