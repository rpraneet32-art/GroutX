# Threats to validity and contract changes

Every change to the frozen row contract or the action table is recorded here.
Track leads read this file before they build on the contract.

## 2026-12-11 — Action table unified (contract change)

**What changed**

- `schema.ACTIONS` now holds all **11** named actions. The three placeholders
  `todo_action_09`, `todo_action_10`, `todo_action_11` and `ACTIONS_PENDING`
  are removed.
- Two names changed to match the B2 list:
  - `written_demand` → `send_written_demand`
  - `offer_restructuring` → `offer_restructuring_plan`
- Three names are added:
  - `send_payment_link` (PRESSURE)
  - `schedule_callback` (NEUTRAL)
  - `share_hardship_support_info` (NEUTRAL)
- `groutx.actions` no longer defines its own list. It re-exports
  `schema.ACTIONS` and keeps the light rules (`ALLOWED`, `class_of`).

**Why**

Two action lists disagreed. An action missing from `schema.ACTIONS` counts as
PRESSURE, the safe direction. So `offer_restructuring_plan` (a remedy) would
have been blocked when the caller was distressed. The list is now single.

**Impact on other tracks**

None on the row columns: the eight columns and their ranges are unchanged.
The gate (3.5) must use `groutx.actions.class_of` or `schema.action_class`;
both now read the same table.

**Verification**

- `pytest -q` — full suite.
- `pytest -q --rows real` — the 2.2 row source gives the same row count and a
  clean contract as the stub.

## 2026-12-11 — 2.2 heads added (new module, no contract change)

**What was added**

`groutx/heads.py` with `RealRows.rows_from_file(path)`. Order: consent, ingest,
encoder, heads, then `q` from 1.3.

**Known limit**

The head weights are seeded, not trained. Accuracy (CCC, UAR) is not claimed
yet. 2.3 measures it and picks the shipped encoder layer count. Until then the
module proves the plumbing and the consent gate only.

**Consent**

`RealRows` takes `consent_response`. Without `CONFIRMED` it returns **zero
rows** (`[]`), not rows full of zeros. This matches task B8 and the Round 1
promise that a relative who answers is never scored: no rows means no score can
exist. Tests pass `CONFIRMED` on purpose.

## 2026-12-11 — 2.3 calibration harness added (blocked on data)

**What was added**

`groutx/calibrate.py` computes CCC for arousal and valence, and UAR for state,
for each encoder layer count. `pick_layers` takes the best mean and the
smallest layer count on a tie.

**No CCC for `d`**

The emotion datasets give arousal, valence and a state label. They give no
ground truth for `d`, so no CCC is claimed for it.

**Known blocker**

The calibration labels (`data/labels/calibration.csv`) and the audio are not in
the repository. The command stops with exit code 2 and a clear message. No
layer count is picked from invented data. `DEFAULT_LAYERS = 2` stays
provisional until the calibration split can be scored.

## 2026-12-11 — 2.1 encoder measured cost (A5 done-when)

Measured on the laptop CPU with 8 threads, warm run, median of 5 passes.

| layers | 4 s window | 1 s window |
| --- | --- | --- |
| 1 | 248 ms | 65 ms |
| 2 | 296 ms | 82 ms |
| 4 | 343 ms | 104 ms |
| 6 | 414 ms | 125 ms |
| 8 | 455 ms | 166 ms |
| 12 | 577 ms | 205 ms |
| 16 | 685 ms | 285 ms |
| 24 (all) | 928 ms | 407 ms |

**The 100 ms target is missed at every layer count for a 4 s window.** The
convolution stack alone takes about 200 ms. At 2 layers the encoder needs
0.30 s per window, so it keeps up with the 1 Hz row with about 3x head room.
At 24 layers it needs 0.93 s, so there is almost no head room. int8 dynamic
quantisation did not help. This is a real miss against the plan; it is not
hidden.
