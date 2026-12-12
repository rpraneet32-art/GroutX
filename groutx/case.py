"""Case flag: protection that outlives the call (task B9, module 3.6).

The 30-second latch dies when the program closes. This file does not.

* The first time a call reaches PROTECTED, ``CaseRecorder`` writes
  ``cases/<case_id>.json`` with the time, the light, rho_D, a reason code
  and ``"cleared": false``.
* Before the next call, ``opening_band(case_id)`` reads it:
    - no file          -> the call may go ahead and opens in NORMAL;
    - not cleared      -> NO_CALL: the case needs human review first;
    - cleared          -> the call may go ahead but opens in SLOW DOWN.
* A human reviewer runs ``clear_flag(case_id, reviewer)``.

This follows the recommended answer to decision D2: no automatic redial, the
case is blocked until a human clears the flag, then the next call opens in
SLOW DOWN. A flag file that cannot be read refuses the call (deny by default).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .gate import Light, hhmmss
from .schema import Band

CASES_DIR = Path("cases")  # git-ignored: flags are written while running
_CASE_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")


@dataclass(frozen=True)
class Opening:
    """May we call this case, and in which light does the call open?"""

    may_call: bool
    band: Band | None  # None when the call is refused
    reason: str


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def flag_path(case_id: str, folder: str | Path = CASES_DIR) -> Path:
    """The flag file for one case. The id may only use letters, digits, _ and -."""
    if not isinstance(case_id, str) or not _CASE_ID.fullmatch(case_id):
        raise ValueError(f"case_id must be 1-64 letters, digits, _ or -, got {case_id!r}")
    return Path(folder) / f"{case_id}.json"


def write_flag(case_id: str, light: Light, folder: str | Path = CASES_DIR) -> Path:
    """Write a new, not-cleared flag for this case. Replaces any older flag."""
    path = flag_path(case_id, folder)
    path.parent.mkdir(parents=True, exist_ok=True)
    flag = {
        "case_id": case_id,
        "time": hhmmss(light.t),
        "t": light.t,
        "band": light.band.value,
        "rho_D": round(light.rho_d, 6),
        "reason_code": light.cause,
        "cleared": False,
        "flagged_at": _now(),
    }
    path.write_text(json.dumps(flag, indent=2) + "\n", encoding="utf-8")
    return path


def read_flag(case_id: str, folder: str | Path = CASES_DIR) -> dict | None:
    """The flag as a dict, or None if this case has no flag."""
    path = flag_path(case_id, folder)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def opening_band(case_id: str, folder: str | Path = CASES_DIR) -> Opening:
    """Decide, before dialling, whether and how the next call may start."""
    try:
        flag = read_flag(case_id, folder)
    except (OSError, ValueError) as exc:
        return Opening(False, None, f"NO_CALL: case {case_id} has an unreadable flag ({exc}); needs human review")

    if flag is None:
        return Opening(True, Band.NORMAL, f"case {case_id} has no flag: the call opens in NORMAL")
    if flag.get("cleared") is True:
        who = flag.get("cleared_by", "a reviewer")
        return Opening(True, Band.SLOW_DOWN, f"case {case_id} flag cleared by {who}: the call opens in SLOW DOWN")
    return Opening(
        False,
        None,
        f"NO_CALL: case {case_id} flagged {flag.get('reason_code', 'UNKNOWN')} "
        f"at {flag.get('time', '??:??:??')}; needs human review",
    )


def clear_flag(case_id: str, reviewer: str, folder: str | Path = CASES_DIR) -> dict:
    """A human reviewer clears the flag. Records who cleared it and when."""
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise ValueError("reviewer must be a name, so we know who cleared the flag")
    path = flag_path(case_id, folder)
    if not path.exists():
        raise FileNotFoundError(f"case {case_id} has no flag to clear")
    flag = json.loads(path.read_text(encoding="utf-8"))
    flag.update(cleared=True, cleared_by=reviewer.strip(), cleared_at=_now())
    path.write_text(json.dumps(flag, indent=2) + "\n", encoding="utf-8")
    return flag


class CaseRecorder:
    """Watches one call and writes the flag on its first PROTECTED second."""

    def __init__(self, case_id: str, folder: str | Path = CASES_DIR) -> None:
        flag_path(case_id, folder)  # reject a bad id before the call starts
        self.case_id = case_id
        self.folder = folder
        self.flagged = False

    def observe(self, light: Light) -> bool:
        """Return True on the one second that writes the flag."""
        if self.flagged or light.band is not Band.PROTECTED:
            return False
        write_flag(self.case_id, light, self.folder)
        self.flagged = True
        return True
