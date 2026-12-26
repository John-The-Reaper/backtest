import math

from dm_rust_demo import gamma_bs, gex_batch, gex_one

assert gex_one(0.02, 100.0, 100.0, 50.0, True) == 5000.0
assert gex_batch([
    (0.02, 100.0, 100.0, 50.0, True),
    (0.02, 100.0, 100.0, 50.0, False),
]) == [5000.0, -5000.0]
assert gex_batch([]) == []
assert gamma_bs(100.0, 100.0, 0.0, 0.2, 0.05, 0.0) is None

# Independent Python reference, using the project's gamma formula.
def python_gamma(spot, strike, years, sigma, rate, dividend):
    d1 = (math.log(spot / strike)
          + (rate - dividend + 0.5 * sigma**2) * years)
    d1 /= sigma * math.sqrt(years)
    density = math.exp(-0.5 * d1**2) / math.sqrt(2 * math.pi)
    return math.exp(-dividend * years) * density / (spot * sigma * math.sqrt(years))

count = 0
for spot in (50.0, 100.0, 150.0):
    for years in (0.01, 0.5, 2.0):
        for sigma in (0.1, 0.3, 1.0):
            args = (spot, 100.0, years, sigma, 0.04, 0.01)
            assert math.isclose(gamma_bs(*args), python_gamma(*args),
                                rel_tol=1e-12, abs_tol=1e-14)
            count += 1
print(f"Pont Python/Rust OK ; {count} cas gamma comparés.")
