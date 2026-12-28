# Bates model

Option pricing with volatility that moves around **and** sudden price jumps, in Python.

Black-Scholes assumes a stock has one fixed volatility and never gaps. Real markets do neither. The Bates (1996) model fixes both by joining two ideas:

- **Heston:** volatility rises and falls, pulled back towards a normal level.
- **Merton:** now and then the price jumps.

> **About this repo:** this is a new rebuild, written in December 2026, of the model I used in the Wharton Global High School Investment Competition. The original code was lost. It covers the pricing model only, not the stock-picking signal built on top of it, and it contains no competition results.

## The model

```math
\frac{dS}{S} = (r - \lambda k)\,dt + \sqrt{v}\,dW_1 + (e^J - 1)\,dN
```

```math
dv = \kappa(\theta - v)\,dt + \sigma\sqrt{v}\,dW_2, \qquad \mathrm{corr}(dW_1, dW_2) = \rho
```

| Symbol | Name in code | Meaning |
|---|---|---|
| $v_0$ | `v0` | variance today (volatility squared) |
| $\kappa$ | `kappa` | how fast variance returns to normal |
| $\theta$ | `theta` | normal, long-run variance |
| $\sigma$ | `sigma` | how much the variance itself moves |
| $\rho$ | `rho` | link between price moves and variance moves |
| $\lambda$ | `lam` | average number of jumps per year |
| $J$ | `jump_mean`, `jump_std` | log size of a jump, normally distributed |

## How it works

1. **Transform.** There is no simple formula for the chance of each final price, but there is one for its characteristic function, which holds the same information.
2. **Price.** One numerical integral (Lewis, 2001) turns that function into a call price. Puts follow from put-call parity.
3. **Calibrate.** Least squares finds the parameters whose prices come closest to a set of quoted option prices.
4. **Simulate.** A Monte Carlo version of the same model gives an independent check.

## Run it

On Windows:

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python demo.py
python -m pytest
```

`demo.py` prints the volatility smile with and without jumps. For one-month options in the example:

| Strike (stock at 100) | No jumps | Bates |
|---|---|---|
| 85 | 24.3% | 30.8% |
| 100 | 19.8% | 21.8% |
| 110 | 17.4% | 19.0% |

Jumps matter most for short-dated options far below the current price: insurance against a crash.

## How it is checked

- Matches a published Heston price (Fang & Oosterlee, 2008) to six decimal places when jumps are switched off.
- Matches Merton's formula when volatility is held constant.
- Agrees with a 200,000-path simulation, within its sampling error.
- Calibration reproduces made-up quotes to within a cent, and prices an option it never saw.

## Limits

- Calibration has been tested on quotes made by the model itself, not on live market data.
- Different parameters can give nearly the same prices, so a single fitted number should not be over-read.
- European options only, with no dividends and a constant interest rate.
- This is a pricing model. It does not say whether a stock is cheap, and it is not investment advice.

## References

- Bates, D. (1996). *Jumps and Stochastic Volatility: Exchange Rate Processes Implicit in Deutsche Mark Options.*
- Heston, S. (1993). *A Closed-Form Solution for Options with Stochastic Volatility.*
- Lewis, A. (2001). *A Simple Option Formula for General Jump-Diffusion and Other Exponential Lévy Processes.*
- Fang, F. & Oosterlee, C. (2008). *A Novel Pricing Method for European Options Based on Fourier-Cosine Series Expansions.*
