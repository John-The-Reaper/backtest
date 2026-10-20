"""Educational adapter; does not replace calculate_gex or its GEXSummary."""
from dm_rust_demo import gex_batch
from data_manager.ibkr.models import OptionRight


def contract_gex(chain):
    options, rows = [], []
    for option in chain.options:
        spot = option.underlying_price or chain.underlying.reference_price
        if spot is None or option.gamma is None or option.open_interest is None:
            continue
        options.append(option)
        rows.append((
            option.gamma, float(option.open_interest),
            float(option.contract.multiplier), spot,
            option.contract.right is OptionRight.CALL,
        ))
    return list(zip(options, gex_batch(rows), strict=True))
