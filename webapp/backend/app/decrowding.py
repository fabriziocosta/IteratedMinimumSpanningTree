"""Explorer's single display setting and compatibility with the old toggle."""

import math

AMOUNT = "decrowd_amount"
_LEGACY = "decrowd_map"


def normalize_decrowd_settings(options):
    """Convert the previous toggle for refits, without modifying saved runs."""
    options = dict(options)
    previous = options.pop(_LEGACY, None)
    if previous is not None and type(previous) is not bool:
        raise ValueError("The previous De-crowd map setting must be true or false.")
    value = options.get(AMOUNT, 0.2 if previous else 0.0)
    if type(value) not in (int, float) or not 0 <= value <= 3 or not math.isfinite(value):
        raise ValueError("De-crowding must be a number from 0 to 3.")
    options[AMOUNT] = float(value)
    return options


def decrowd_options(amount):
    """Map UI intensity to the bounded display algorithm's parameters."""
    if amount <= 0.2:
        fraction = amount / 0.2
        return dict(n_neighbors=max(1, round(16 * fraction)), n_steps=max(1, round(12 * fraction)),
                    strength=0.65 * fraction)
    if amount <= 1:
        fraction = (amount - 0.2) / 0.8
        return dict(n_neighbors=round(16 + 80 * fraction), n_steps=round(12 + 4 * fraction),
                    strength=0.65 + 0.35 * fraction)
    extra = amount - 1
    return dict(n_neighbors=round(96 + 48 * extra), n_steps=round(16 + 8 * extra), strength=1.0)
