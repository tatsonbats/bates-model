"""Bates (1996): volatility that moves around, plus sudden price jumps.

    dS/S = (r - lam * k) dt + sqrt(v) dW1 + (e^J - 1) dN
    dv   = kappa (theta - v) dt + sigma sqrt(v) dW2,     corr(dW1, dW2) = rho

It is the Heston (1993) model with Merton (1976) jumps added. J is
Normal(jump_mean, jump_std^2), N has lam jumps per year on average, and
k = E[e^J - 1] is the average percentage move of one jump.
"""

from __future__ import annotations

from dataclasses import astuple, dataclass
from math import exp, log, pi, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, least_squares
from scipy.stats import norm


@dataclass(frozen=True)  # frozen: the values cannot be changed by accident after creation
class BatesParams:
    """All rates and variances are per year. Variance is volatility squared."""

    v0: float  # variance today
    kappa: float  # how fast variance returns to normal
    theta: float  # normal, long-run variance
    sigma: float  # how much the variance itself moves
    rho: float  # link between price moves and variance moves
    lam: float  # average number of jumps per year
    jump_mean: float  # average log size of a jump
    jump_std: float  # spread of log jump sizes

    def __post_init__(self) -> None:
        if min(self.v0, self.kappa, self.theta, self.sigma) <= 0:
            raise ValueError("v0, kappa, theta and sigma must be positive")
        if not -1 < self.rho < 1:
            raise ValueError("rho must be between -1 and 1")
        if self.lam < 0 or self.jump_std < 0:
            raise ValueError("lam and jump_std cannot be negative")

    @property
    def mean_jump_return(self) -> float:
        """k: the average percentage move caused by one jump."""
        return exp(self.jump_mean + 0.5 * self.jump_std**2) - 1


@dataclass(frozen=True)
class CallQuote:
    strike: float
    years: float  # time to expiry
    price: float


@dataclass(frozen=True)
class Calibration:
    params: BatesParams
    rmse: float  # typical gap between model and market price, in currency


def characteristic_function(params: BatesParams, u: complex, years: float) -> complex:
    """E[exp(i u X)], where X is the log return above the interest rate.

    There is no simple formula for the probability of each final price, but there
    is one for this transform, which holds the same information.
    """
    p = params
    iu = 1j * u
    xi = p.kappa - p.rho * p.sigma * iu
    d = np.sqrt(xi**2 + p.sigma**2 * (iu + u**2))
    # This arrangement stays smooth for long maturities (the "little Heston trap").
    g = (xi - d) / (xi + d)
    decay = np.exp(-d * years)
    c = (p.kappa * p.theta / p.sigma**2) * (
        (xi - d) * years - 2 * np.log((1 - g * decay) / (1 - g))
    )
    d_term = (xi - d) / p.sigma**2 * (1 - decay) / (1 - g * decay)
    jump_transform = np.exp(iu * p.jump_mean - 0.5 * p.jump_std**2 * u**2) - 1
    jumps = p.lam * years * (jump_transform - iu * p.mean_jump_return)
    return complex(np.exp(c + d_term * p.v0 + jumps))


def call_price(params: BatesParams, spot: float, strike: float, years: float, rate: float) -> float:
    """European call price, using Lewis's (2001) single-integral formula."""
    if min(spot, strike, years) <= 0:
        raise ValueError("spot, strike and years must be positive")
    moneyness = log(spot / strike) + rate * years

    def integrand(u: float) -> float:
        value = np.exp(1j * u * moneyness) * characteristic_function(params, u - 0.5j, years)
        return float(value.real / (u**2 + 0.25))

    integral, _ = quad(integrand, 0, np.inf, limit=300)
    return spot - sqrt(spot * strike) * exp(-rate * years / 2) / pi * integral


def put_price(params: BatesParams, spot: float, strike: float, years: float, rate: float) -> float:
    """European put price, from put-call parity."""
    return call_price(params, spot, strike, years, rate) - spot + strike * exp(-rate * years)


def implied_volatility(price: float, spot: float, strike: float, years: float, rate: float) -> float:
    """The Black-Scholes volatility that would give this call price."""

    def gap(vol: float) -> float:
        d1 = (log(spot / strike) + (rate + 0.5 * vol**2) * years) / (vol * sqrt(years))
        d2 = d1 - vol * sqrt(years)
        return float(spot * norm.cdf(d1) - strike * exp(-rate * years) * norm.cdf(d2)) - price

    return float(brentq(gap, 1e-4, 5.0))  # brentq finds where gap crosses zero


def simulate_final_prices(
    params: BatesParams,
    spot: float,
    years: float,
    rate: float,
    steps: int,
    paths: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate the price at the end of the period, one value per path."""
    p = params
    dt = years / steps
    log_price = np.full(paths, log(spot))
    variance = np.full(paths, p.v0)
    for _ in range(steps):
        z_price = rng.standard_normal(paths)
        z_variance = p.rho * z_price + sqrt(1 - p.rho**2) * rng.standard_normal(paths)
        # A finite step can push variance just below zero, so use zero there ("full truncation").
        v = np.maximum(variance, 0)
        jumps = rng.poisson(p.lam * dt, paths)
        jump_moves = jumps * p.jump_mean + np.sqrt(jumps) * p.jump_std * rng.standard_normal(paths)
        log_price += (
            (rate - p.lam * p.mean_jump_return - 0.5 * v) * dt + np.sqrt(v * dt) * z_price + jump_moves
        )
        variance += p.kappa * (p.theta - v) * dt + p.sigma * np.sqrt(v * dt) * z_variance
    return np.exp(log_price)


LOWER = BatesParams(0.0005, 0.05, 0.0005, 0.02, -0.98, 0.0, -0.5, 0.001)
UPPER = BatesParams(1.0, 15.0, 1.0, 3.0, 0.98, 10.0, 0.5, 0.5)


def calibrate(quotes: list[CallQuote], spot: float, rate: float, start: BatesParams) -> Calibration:
    """Find the parameters whose prices come closest to the quoted ones.

    Different parameters can give almost the same prices, so judge the result by
    its pricing error, and do not read too much into any single number.
    """
    if len(quotes) < 8:
        raise ValueError("need at least 8 quotes, because the model has 8 parameters")

    def errors(x: np.ndarray) -> np.ndarray:
        params = BatesParams(*x)
        return np.array([call_price(params, spot, q.strike, q.years, rate) - q.price for q in quotes])

    result = least_squares(
        errors,
        astuple(start),
        bounds=(astuple(LOWER), astuple(UPPER)),
        x_scale=[0.04, 2.0, 0.04, 0.5, 0.5, 1.0, 0.1, 0.1],  # typical size of each parameter
    )
    if not result.success:
        raise RuntimeError(f"calibration did not converge: {result.message}")
    return Calibration(
        BatesParams(*(float(value) for value in result.x)),
        float(np.sqrt(np.mean(result.fun**2))),
    )
