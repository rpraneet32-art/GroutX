"""The gate: the only door (task B6, module 3.4).

Before the agent does anything, it asks the gate:

    verdict = gate.check("request_payment", band, rho_d, t)

The gate answers allow or deny, with a reason a non-engineer can read, and
can write every decision to the call's event log (``logs/<call_id>.jsonl``).

It denies by default. Anything it does not recognise (an unknown action, a
light that is not a Band, a margin that is not a number) is denied, so a bug
can only block an action, never release one.

``Controller`` turns each row into the light the gate should use. It runs the
monitor (3.2) and the six-cell table (3.3), then applies two floors:

* the latch: for 30 s after distress is confirmed, the light stays PROTECTED;
* the opening light: a call that opens in SLOW DOWN (a cleared case flag,
  3.6) never drops back to NORMAL.
"""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from . import spec
from .actions import ACTIONS, ALLOWED
from .bands import classify
from .monitor import Monitor
from .schema import Band, Row

# How strict each light is. A floor can only raise the light, never lower it.
SEVERITY: dict[Band, int] = {Band.NORMAL: 0, Band.SLOW_DOWN: 1, Band.PROTECTED: 2}

SPIKE = "DISTRESS_SPIKE"
PLATEAU = "DISTRESS_PLATEAU"


# --- 1. The verdict --------------------------------------------------------


@dataclass(frozen=True)
class Verdict:
    """The gate's answer for one action at one second."""

    allowed: bool
    action: str
    reason: str


def hhmmss(t: float) -> str:
    """Seconds from call start as HH:MM:SS, for the reason string."""
    t = int(t)
    return f"{t // 3600:02d}:{t % 3600 // 60:02d}:{t % 60:02d}"


def _is_finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _decide(action: object, band: object, rho_d: object, t: object) -> Verdict:
    name = action if isinstance(action, str) else repr(action)

    if not _is_finite_number(t) or t < 0:
        return Verdict(False, name, f"deny: '{name}' at an unknown time ({t!r})")
    if not isinstance(band, Band):
        return Verdict(False, name, f"deny: '{name}' with an unknown light ({band!r}) at {hhmmss(t)}")
    if not _is_finite_number(rho_d):
        return Verdict(
            False, name, f"deny: '{name}' in {band.value}, rho_D is not a number ({rho_d!r}) at {hhmmss(t)}"
        )

    stamp = f"rho_D = {rho_d:+.2f} at {hhmmss(t)}"
    if not isinstance(action, str) or action not in ACTIONS:
        return Verdict(
            False, name, f"deny: '{name}' is not one of the {len(ACTIONS)} known actions ({band.value}, {stamp})"
        )

    cls = ACTIONS[action].value
    if ACTIONS[action] in ALLOWED[band]:
        return Verdict(True, action, f"allow: '{action}' is a {cls} action, allowed in {band.value} ({stamp})")
    allowed = " and ".join(sorted(c.value for c in ALLOWED[band]))
    return Verdict(False, action, f"deny: '{action}' is a {cls} action; {band.value} allows only {allowed} ({stamp})")


def check(
    action: str,
    band: Band,
    rho_d: float,
    t: float,
    *,
    rho_q: float | None = None,
    log_path: str | Path | None = None,
) -> Verdict:
    """Allow or deny one action. Never raises: bad input is a deny.

    With ``log_path``, the decision is also written to the event log.
    """
    verdict = _decide(action, band, rho_d, t)
    if log_path is not None:
        log_event(
            log_path,
            event="gate",
            t=t,
            action=verdict.action,
            band=band.value if isinstance(band, Band) else repr(band),
            rho_D=rho_d,
            rho_Q=rho_q,
            allowed=verdict.allowed,
            reason=verdict.reason,
        )
    return verdict


def _json_safe(value: object) -> object:
    # JSON has no NaN or infinity; write null instead of an unreadable line.
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def log_event(path: str | Path, **fields: object) -> None:
    """Append one event as one JSON line. D and C use this same function."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps({key: _json_safe(value) for key, value in fields.items()})
    with path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


# --- 2. The controller: row -> light ---------------------------------------


@dataclass(frozen=True)
class Light:
    """The light for one second, and why."""

    t: float
    band: Band
    rho_d: float
    rho_q: float
    latched: bool
    protection_unavailable: bool
    cause: str  # SPIKE or PLATEAU: which part of rho_D is larger


class Controller:
    """One call's light. Feed it one row a second, in order."""

    def __init__(self, opening: Band = Band.NORMAL) -> None:
        if not isinstance(opening, Band):
            raise ValueError(f"opening must be a Band, got {opening!r}")
        self.opening = opening
        self._monitor = Monitor()
        # Enough recent d values for both parts of rho_D. A window [0, w]
        # reads w + 1 rows: the current second and the w before it.
        self._recent_d: deque[float] = deque(
            maxlen=max(spec.D_SHARP_WINDOW_S, spec.D_SUSTAINED_WINDOW_S) + 1
        )

    def _cause(self) -> str:
        recent = list(self._recent_d)
        spike = max(recent[-(spec.D_SHARP_WINDOW_S + 1):]) - spec.D_SHARP
        plateau = min(recent[-(spec.D_SUSTAINED_WINDOW_S + 1):]) - spec.D_SUSTAINED
        return SPIKE if spike >= plateau else PLATEAU

    def step(self, row: Row) -> Light:
        reading = self._monitor.update(row.d, row.q)
        self._recent_d.append(float(row.d))
        decision = classify(reading.rho_d, reading.rho_q)

        floors = [decision.band, self.opening]
        if reading.latched:
            floors.append(Band.PROTECTED)
        band = max(floors, key=SEVERITY.__getitem__)

        return Light(
            t=row.t,
            band=band,
            rho_d=reading.rho_d,
            rho_q=reading.rho_q,
            latched=reading.latched,
            protection_unavailable=decision.protection_unavailable,
            cause=self._cause(),
        )
