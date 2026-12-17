"""Weekly desk allocation backends."""


def objective_scale(n, *, signed_bits=32):
    # The generic five-day model has utilities in [0, 11+n]. Every weight
    # is in [0, 200]. One point at each level dominates all lower levels.
    # A squared shortfall makes leaving several people far below demand
    # expensive even when one person's minimum cannot improve. One squared
    # day costs as much as a utility point at the largest policy weight.
    scale = 200 * n * (11 + n + 5**2) + 1
    if (11 + n + 1) * 101 * scale >= 2**(signed_bits - 1):
        raise ValueError("Too many people for a safe integer objective")
    return scale
