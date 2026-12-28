"""Show what moving volatility and jumps each add. No data or internet needed."""

from __future__ import annotations

from dataclasses import replace

from bates import BatesParams, call_price, implied_volatility

BATES = BatesParams(
    v0=0.04, kappa=2.0, theta=0.04, sigma=0.4, rho=-0.6, lam=0.8, jump_mean=-0.08, jump_std=0.1
)
HESTON = replace(BATES, lam=0.0)  # the same model with the jumps switched off
SPOT, RATE = 100.0, 0.03


def main() -> None:
    print("Implied volatility: a flat line would mean Black-Scholes is right.\n")
    for label, years in (("1 month", 1 / 12), ("1 year", 1.0)):
        print(f"{label:>8}  {'strike':>6}  {'no jumps':>8}  {'Bates':>7}")
        for strike in (85, 90, 95, 100, 105, 110):
            vols = [
                implied_volatility(call_price(p, SPOT, strike, years, RATE), SPOT, strike, years, RATE)
                for p in (HESTON, BATES)
            ]
            print(f"{'':>8}  {strike:>6}  {vols[0]:>8.1%}  {vols[1]:>7.1%}")
        print()


if __name__ == "__main__":
    main()
