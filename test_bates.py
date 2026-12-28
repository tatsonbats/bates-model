from dataclasses import replace
from math import exp, log, sqrt

import numpy as np
import pytest
from scipy.stats import norm, poisson

from bates import (
    BatesParams,
    CallQuote,
    calibrate,
    call_price,
    characteristic_function,
    implied_volatility,
    put_price,
    simulate_final_prices,
)

PARAMS = BatesParams(0.04, 2.0, 0.05, 0.4, -0.6, 0.8, -0.08, 0.1)


def merton_series(spot: float, strike: float, years: float, rate: float, vol: float, p: BatesParams) -> float:
    """Merton's 1976 formula, written separately so it can check the integral."""
    k = p.mean_jump_return
    total = 0.0
    for n in range(60):
        s = sqrt(vol**2 + n * p.jump_std**2 / years)
        r = rate - p.lam * k + n * log(1 + k) / years
        d1 = (log(spot / strike) + (r + s**2 / 2) * years) / (s * sqrt(years))
        price = spot * norm.cdf(d1) - strike * exp(-r * years) * norm.cdf(d1 - s * sqrt(years))
        total += poisson.pmf(n, p.lam * (1 + k) * years) * price
    return total


def test_matches_published_heston_price() -> None:
    # Reference value from Fang & Oosterlee (2008), at-the-money, one year.
    heston = BatesParams(0.0175, 1.5768, 0.0398, 0.5751, -0.5711, 0.0, 0.0, 0.0)
    assert call_price(heston, 100, 100, 1.0, 0.0) == pytest.approx(5.785155450, abs=1e-6)


@pytest.mark.parametrize("strike", [80, 100, 120])
def test_matches_merton_when_volatility_is_constant(strike: float) -> None:
    # rho=0 because any leftover link between price and variance would shift the price slightly.
    steady = replace(PARAMS, v0=0.04, theta=0.04, sigma=1e-4, rho=0.0)
    expected = merton_series(100, strike, 0.5, 0.03, 0.2, steady)
    assert call_price(steady, 100, strike, 0.5, 0.03) == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("strike", [85, 100, 115])
def test_formula_agrees_with_simulation(strike: float) -> None:
    final = simulate_final_prices(PARAMS, 100, 1.0, 0.03, 250, 200_000, np.random.default_rng(1))
    payoffs = exp(-0.03) * np.maximum(final - strike, 0)
    error = payoffs.std() / sqrt(len(payoffs))
    assert call_price(PARAMS, 100, strike, 1.0, 0.03) == pytest.approx(payoffs.mean(), abs=4 * error)


def test_transform_is_a_fair_game() -> None:
    assert characteristic_function(PARAMS, 0, 1.0) == pytest.approx(1)
    assert characteristic_function(PARAMS, -1j, 1.0) == pytest.approx(1)


def test_put_call_parity_and_implied_volatility() -> None:
    call = call_price(PARAMS, 100, 95, 0.5, 0.03)
    put = put_price(PARAMS, 100, 95, 0.5, 0.03)
    assert put > 0
    assert call - put == pytest.approx(100 - 95 * exp(-0.015))
    steady = replace(PARAMS, v0=0.04, theta=0.04, sigma=1e-4, lam=0.0)
    price = call_price(steady, 100, 95, 0.5, 0.03)
    assert implied_volatility(price, 100, 95, 0.5, 0.03) == pytest.approx(0.2, abs=1e-4)


def test_calibration_reproduces_the_quotes() -> None:
    quotes = [
        CallQuote(k, t, call_price(PARAMS, 100, k, t, 0.03))
        for t in (0.1, 0.5, 1.5)
        for k in (80, 90, 100, 110, 120)
    ]
    start = BatesParams(0.06, 1.0, 0.06, 0.6, -0.3, 0.3, -0.03, 0.15)
    result = calibrate(quotes, 100, 0.03, start)
    assert result.rmse < 0.01  # one cent on a $100 stock
    # A strike and expiry the fit never saw.
    assert call_price(result.params, 100, 105, 1.0, 0.03) == pytest.approx(
        call_price(PARAMS, 100, 105, 1.0, 0.03), abs=0.02
    )


def test_bad_input_is_rejected() -> None:
    with pytest.raises(ValueError):
        replace(PARAMS, rho=1.5)
    with pytest.raises(ValueError):
        call_price(PARAMS, 100, -5, 1.0, 0.03)
    with pytest.raises(ValueError):
        calibrate([], 100, 0.03, PARAMS)
