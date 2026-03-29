#!/usr/bin/env python3
"""Black-Scholes option pricing with Greeks."""
import sys, math

def norm_cdf(x):
    t = 1 / (1 + 0.2316419 * abs(x))
    d = 0.3989422804014327 * math.exp(-x * x / 2)
    p = d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274))))
    return 1 - p if x > 0 else p

def norm_pdf(x): return math.exp(-x * x / 2) / math.sqrt(2 * math.pi)

def black_scholes(S, K, T, r, sigma, option="call"):
    if T <= 0: return max(S - K, 0) if option == "call" else max(K - S, 0)
    d1 = (math.log(S / K) + (r + sigma**2 / 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    if option == "call": return S * norm_cdf(d1) - K * math.exp(-r * T) * norm_cdf(d2)
    return K * math.exp(-r * T) * norm_cdf(-d2) - S * norm_cdf(-d1)

def greeks(S, K, T, r, sigma):
    if T <= 0: return {"delta": 1 if S > K else 0, "gamma": 0, "theta": 0, "vega": 0, "rho": 0}
    d1 = (math.log(S / K) + (r + sigma**2 / 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    delta = norm_cdf(d1)
    gamma = norm_pdf(d1) / (S * sigma * math.sqrt(T))
    theta = -(S * norm_pdf(d1) * sigma) / (2 * math.sqrt(T)) - r * K * math.exp(-r * T) * norm_cdf(d2)
    vega = S * math.sqrt(T) * norm_pdf(d1)
    rho = K * T * math.exp(-r * T) * norm_cdf(d2)
    return {"delta": delta, "gamma": gamma, "theta": theta / 365, "vega": vega / 100, "rho": rho / 100}

def main():
    if len(sys.argv) < 2: print("Usage: option_price.py <demo|test>"); return
    if sys.argv[1] == "test":
        c = black_scholes(100, 100, 1, 0.05, 0.2, "call")
        assert 8 < c < 12  # typical ATM call
        p = black_scholes(100, 100, 1, 0.05, 0.2, "put")
        # Put-call parity: C - P = S - K*exp(-rT)
        parity = c - p - (100 - 100 * math.exp(-0.05))
        assert abs(parity) < 0.01
        g = greeks(100, 100, 1, 0.05, 0.2)
        assert 0.5 < g["delta"] < 0.7  # ATM call delta ~0.55
        assert g["gamma"] > 0; assert g["vega"] > 0
        # Deep ITM call
        c2 = black_scholes(150, 100, 1, 0.05, 0.2)
        assert c2 > 45
        # Expired
        assert black_scholes(110, 100, 0, 0.05, 0.2) == 10
        print("All tests passed!")
    else:
        c = black_scholes(100, 100, 1, 0.05, 0.2)
        p = black_scholes(100, 100, 1, 0.05, 0.2, "put")
        print(f"Call: ${c:.2f}, Put: ${p:.2f}")
        print(f"Greeks: {greeks(100, 100, 1, 0.05, 0.2)}")

if __name__ == "__main__": main()
