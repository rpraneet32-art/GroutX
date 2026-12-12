# Team decisions

The answers to the kickoff questions (beginner plan, section 3), once settled.
If an answer changes later, note it in `report/threats.md` and tell all four people.

## D2 — What happens the day after a call reaches PROTECTED?

**Decision.** No automatic redial. The case is blocked until a human reviewer
clears the flag; after that, the next call opens in SLOW DOWN.

**Why.** Round 1 promises that the dialer cannot redial tomorrow. The 30-second
latch ends with the call, so a flag that outlives the call is needed.

**In code.** `groutx/case.py` (module 3.6):

- the first PROTECTED second of a call writes `cases/<case_id>.json`, with
  `DISTRESS_SPIKE` or `DISTRESS_PLATEAU` as the reason code;
- `opening_band(case_id)` refuses the next call (`NO_CALL ... needs human
  review`) until `clear_flag(case_id, reviewer)` records who cleared it and when;
- after clearing, the call opens in SLOW DOWN, and `gate.Controller(opening=...)`
  never lets it drop to NORMAL.

**Tested by.** `tests/test_case.py`.

**Settled.** 2026-12-12, in A's review of PR #6.

Handoff: a human should answer within 30 s. If nobody answers, a callback is promised within 2 hours (CALLBACK_WITHIN_S in groutx/handoff.py).