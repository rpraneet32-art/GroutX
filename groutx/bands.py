"""Work unit 3.3: the six-cell band table (module 3.3).

The pair ``(rho_D, rho_Q)`` picks one of three bands.

    rho_D                 rho_Q    Band         protection_unavailable
    >= 0                  >= 0     PROTECTED    False
    >= 0                  < 0      SLOW DOWN    True
    0 > rho_D >= -0.15    >= 0     SLOW DOWN    False
    0 > rho_D >= -0.15    < 0      SLOW DOWN    True
    < -0.15               >= 0     NORMAL       False
    < -0.15               < 0      SLOW DOWN    True

Read the table top-down and stop at the first match. The ranges do not
overlap: ``rho_D = 0`` is PROTECTED, and the narrowing rows stop just below it.

The last row is the quiet-and-unheard case. No distress evidence and no audio
evidence is not "calm": protection is withheld and the flag says so. That was
the hole in the first design, and these two margins exist to close it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .schema import Band

NARROWING_FLOOR: float = -0.15  # below this the distress margin is clearly clear


@dataclass(frozen=True)
class Decision:
    band: Band
    protection_unavailable: bool


def classify(rho_d: float, rho_q: float) -> Decision:
    """Map the two signed margins to one band and the unheard flag."""
    for name, value in (("rho_d", rho_d), ("rho_q", rho_q)):
        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be a finite number, got {value!r}")

    if rho_d >= 0.0:
        if rho_q >= 0.0:
            return Decision(Band.PROTECTED, False)
        return Decision(Band.SLOW_DOWN, True)

    if rho_d >= NARROWING_FLOOR:  # 0 > rho_d >= -0.15
        return Decision(Band.SLOW_DOWN, rho_q < 0.0)

    if rho_q >= 0.0:
        return Decision(Band.NORMAL, False)
    return Decision(Band.SLOW_DOWN, True)
