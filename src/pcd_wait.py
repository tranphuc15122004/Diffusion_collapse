"""A one-step proxy for the value of deferring R while L is still masked."""
import math


def left_first_score(*, p: float, rho1: float, rho0: float, ell_l: float, e_r: float,
                     masks: int, non_stop: bool) -> float:
    """Half the frozen-law probability of lexical L strictly before R.

    Evaluate after a hypothetical 00. Each further 00 permits another trial.
    The forced final pair cannot produce a strict precedence success.
    """
    horizon = masks // 2 - 2
    if horizon <= 0:
        return 0.0
    terminal = p + (1.0 - p) * rho0
    if terminal <= 0.0:
        return 0.0
    reach = (1.0 if terminal >= 1.0 else
             -math.expm1(horizon * math.log1p(-terminal)))
    chance = (p / terminal) * (1.0 - rho1) * reach
    return 0.5 * chance * ell_l * (1.0 - e_r if non_stop else 1.0)
