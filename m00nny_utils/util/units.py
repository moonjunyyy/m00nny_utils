"""Numbers with a unit, of a size that is easy to read."""
import math

PREFIXES = {-18: "a", -15: "f", -12: "p", -9: "n", -6: "µ", -3: "m", 0: "", 3: "k", 6: "M", 9: "G", 12: "T"}


def prefixed(one, unit):
    """What is `one` of a unit, as (number, unit with a prefix): (2.1e-5, "m") -> (21, "µm")."""
    if not one:
        return 0.0, unit
    _power = min(max(3 * math.floor(math.log10(abs(one)) / 3 + 1e-9), min(PREFIXES)), max(PREFIXES))
    return one / 10.0**_power, PREFIXES[_power] + unit


def said(one, unit, digits=3):
    _number, _unit = prefixed(one, unit)
    return f"{_number:.{digits}g} {_unit}"
