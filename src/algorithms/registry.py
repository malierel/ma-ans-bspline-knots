"""Name -> optimize function, and translation of dimension-relative parameters."""
import math

from . import ans, de, ma, pso

ALGORITHMS = {"MA": ma.optimize, "ANS": ans.optimize, "PSO": pso.optimize, "DE": de.optimize}
DEFAULTS = {"MA": ma.DEFAULTS, "ANS": ans.DEFAULTS, "PSO": pso.DEFAULTS, "DE": de.DEFAULTS}


def resolve_params(alg: str, params: dict, D: int) -> dict:
    """Turn rule-based settings (ANS n_rule) into concrete values for dimension D."""
    p = dict(params)
    if alg == "ANS" and "n_rule" in p:
        rule = p.pop("n_rule")
        p["n"] = {"one": 1, "half": math.ceil(D / 2), "full": D}[rule]
    return p
