# Threats to validity and contract changes

## 2026-12-16 — A8/A9 calibration labels are pseudo-labels

Calibration labels for A8/A9 use arousal/valence pseudo-labels from a separate
pretrained model (audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim), not
human gold-standard ratings; state labels are derived from human C4 segment
annotations.

How they were made (`scripts/pseudo_label_calibration.py`): each of the 96
calibration segments (32 clips × 3, speakers s01–s03) is cut from the clip by
its C4 start/end times and run through the audeering model. Its arousal and
valence outputs (0..1) are mapped to −1..1 with `2x − 1` and clipped. State
uses a fixed mapping from the C4 segment word, distress flag, segment position
and the speaker's promise version (`groutx.roleplay.PROMISE`):

| C4 segment | state |
|---|---|
| `relative` and `bad_line` clips (all segments) | 4 neutral |
| `distress`, last segment of a distress clip | 1 resigned |
| other `distress` | 0 distressed |
| `rising`, last segment with distress = 1 | 0 distressed |
| other `rising` | 2 anxious |
| `promise`, sincere speaker, distress = 0 | 3 cooperative |
| other `promise` (vague speaker or distress = 1) | 2 anxious |
| `calm` with distress = 1 | 2 anxious |
| `calm` with distress = 0, `angry` | 4 neutral |

What this means for the numbers: A8 CCC measures agreement with another
model's estimate, not with human perception, and the two models share
wav2vec2-family features, which can inflate agreement. The audeering model
was trained on MSP-Podcast (English podcast speech); its outputs on Hindi and
telephony-band role-play are less certain. The state labels repeat the PR #27
review concern: they follow the scripted intent of each segment, not a
listener's judgement of the audio. The audeering model is released under
CC BY-NC-SA 4.0 (non-commercial); it is used here only to make evaluation
labels and is not shipped.

The 90 final-test labels in `data/labels/final_test.csv` use the same
pseudo-label method: arousal and valence from the same audeering model, and
state from the same C4 segment mapping. They were generated once after A8 and
A9 were frozen. Final-test CCC/UAR therefore measure agreement with these
pseudo-labels, not with human ratings.

## 2026-12-16 — Live `d` score (`state0-prob`) angry-only training and uncalibrated real mode

In `groutx/heads.py`, `RealRows` now uses `P(state == 0)` (`state0-prob`) from
`models/heads.joblib` for `d`, and skips `models/d_calibrator.joblib` (which was
fitted on the earlier `random-d` projection).

- **Angry-only state 0 training limit:** `groutx/mklabels.py` maps only `angry`
  acted clips (RAVDESS/TESS) to `state = 0` (`DISTRESSED`), while mapping `sad`
  to `RESIGNED` (1) and `fearful`/`surprised` to `ANXIOUS` (2). In the role-play
  labels, `angry` clips have `needs_human = no`, whereas `distress` and `rising`
  have `needs_human = yes`. Adding `P(1)` (`P(0)+P(1)`) was rejected because it
  pushes `1,250 / 1,734` calibration windows to `>= 0.72` (median `0.984`),
  firing `PROTECTED` on almost every call.
- **Why A9 is not re-fitted on `state0-prob`:** on the 1,734 calibration rows,
  `P(state == 0)` has `AUROC = 0.442` for `state == 0` (`625` rows `>= 0.45`,
  `509` rows `>= 0.72`). An isotonic fit collapses `1,719 / 1,734` rows to
  `0.1827` (max `0.375`, `0` rows `>= 0.45`).
- **Live demo impact:** in `groutx.simulate --rows real`, `rp_s01_en_distress_1.wav`
  reaches `PROTECTED` at `t=0` (`max d = 1.0`), `rp_s01_en_rising_1.wav` reaches
  `PROTECTED` at `t=19` (`max d = 0.999`), and `rp_s01_en_calm_1.wav` also
  reaches `PROTECTED` at `t=19` (`max d = 1.0`). Real mode is therefore not safe
  as a live detection demo; the demo keeps **stub mode** as the default.

## 2026-12-15 — A7 reported fit will be weak labels; role-play rating use

The plan and `docs/a7-label-contract.md` prefer human arousal/valence ratings
for A7 training. The team does not expect human ratings for train-pile (acted)
audio this week. So the reported A7 fit will be the weak-label fit in
`data/labels/train_windows.csv`, unless IEMOCAP access arrives before the
cutoff (16 December 2026, 21:00).

The weak-label limit is stated plainly in the report: labels are mapped from
RAVDESS/TESS emotion categories, give one value per clip (at t=0), and cover
acted clips only. They are proxies, not observed arousal or valence. CCC
values from this fit measure agreement with the proxies, not with human
ratings. The fit that is not reported (human ratings, if they arrive) is shown
only as a comparison.

Role-play ratings are split by pile. All 62 role-play clips sit in calibration
(32) and final test (30); none are in train. Calibration-pile segments are used
for A8/A9 only. Final-test segments are used only for the final CCC/UAR in
`report/results.md`, opened once, never for tuning. They never train A7.

Every change to the frozen row contract or the action table is recorded here.
Track leads read this file before they build on the contract.

## 2026-12-12 — 3.4 gate, 3.6 case flag and the consent test added (no contract change)

**What was added**

- `groutx/gate.py`: `check()` answers allow or deny with a readable reason and
  denies anything it does not recognise. `Controller` turns each row into the
  light: the 3.2 monitor and the 3.3 table, plus the 30 s latch and the
  opening light.
- `groutx/case.py`: the case flag. Decision D2 is recorded in
  `docs/decisions.md`.
- `tests/test_fuzz.py`: 24,000 decisions, `prohibited_after_latch = 0`
  (`report/runs/E1.txt`).
- `tests/test_consent.py`: no CONFIRMED answer gives zero rows, the voice model
  is not started and the gate is asked zero times.

**Plateau fires at second 0 (accepted, safe direction)**

The window clips at the start of the call, so at second 0 the plateau rule
"d >= 0.45 for the whole last 30 s" is judged on one second. A call whose first
second has d >= 0.45 (and q >= 0.55) is PROTECTED at once, latches for 30 s
and writes a case flag. This protects too early, never too late. The cost is
that one noisy first second can block pressure for 30 s and send the case to
human review. Accepted by A in the review of PR #6. The `plateau` stub
scenario shows it: PROTECTED from second 0.

**The Controller lives in `gate.py`**

The plan put it in `bands.py`. It was written in `gate.py` so that A's
`bands.py` was not edited. Accepted by A for now. `bands.classify()` is
unchanged and is still the only six-cell table.

**Known limits, still open**

- `consent.check_consent(None)` raises instead of returning False. It still
  gives zero rows, but it is not "deny by default". Kept as a strict xfail in
  `tests/test_consent.py` until fixed.
- `StubRows` ignores consent, so consent can only be tested with
  `--rows real` or against `RealRows` directly.

**Verification**

- `pytest tests/test_gate.py tests/test_fuzz.py tests/test_case.py tests/test_consent.py -q`:
  141 passed, 1 xfailed (A's run, Python 3.12.10).

## 2026-12-12 — 3.1 spec, 3.2 monitor and 3.3 bands added (no contract change)

**What was added**

- `groutx/spec.py`: the two past-time formulas as data, every threshold in
  one place, and the four demo traces from `tonight/rho_demo.py` with their
  hand-computed final margins.
- `groutx/monitor.py`: evaluates the formulas over the history once per
  second and returns two signed margins plus a 30 s latch. The latch fires
  when both margins are at or above zero (the PROTECTED cell) and holds for
  30 s after the last firing second.
- `groutx/bands.py`: the six-cell table from 3.3, read top-down, with the
  `protection_unavailable` flag for every unheard cell.

**Round 1 claim restored: rtamt evaluates the formulas**

`groutx/monitor.py` compiles the spec nodes into `rtamt` 0.4.10 specs with
`parse()` and `pastify()`, so Round 1's "monitored with `rtamt`" sentence is
true in code. The four hand-checked margins reproduce exactly.

`rtamt`'s grammar has no two-argument `max`, so the two terms of `rho_D` are
compiled as separate specs and the monitor takes the larger margin. The
thresholds and windows stay only in `groutx/spec.py`.

`rtamt` also emits `typing.io` deprecation warnings from its bundled `antlr4`.
They are noise on Python 3.12 and do not change a result.

**Window and latch rules**

- `[0, h]` reads `h + 1` rows: the current second and the `h` before it. The
  window clips at the start of the call, so early margins rest on less history.
- The latch is inside one call. The case flag (3.6) is a separate record that
  outlives the process.

**Verification**

- `pytest tests/test_spec.py tests/test_monitor.py`: 19 passed.
- `pytest -q`: 138 passed, 1 xfailed.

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

## 2026-12-13 — Role-play script names differ from the plan (C-Q1)

The plan names ten role-play scripts. The recording guide uses seven
(`calm`, `angry`, `rising`, `distress`, `promise`, `relative`, `bad_line`).
`anxious` and `resigned` are dropped, and the sincere or vague version of
`promise` is a speaker-table label, not a file-name word.

The code (`groutx/roleplay.py`, `groutx/labels.py`) and
`data/labels/roleplay_labels.csv` agree with the guide, so nothing is
mis-read today. A judge who compares the corpus to the plan will see seven
names where the plan lists ten. C can add a word at a cost of 2 clips per
speaker. Settled by C on 2026-12-13; see `docs/decisions.md`.

**Related open gaps**

- CREMA-D is not dropped, but its 7.5 GB download has not run and the
  manifest builder has no CREMA-D parser yet. RAVDESS and TESS cover the
  train and calibration splits, so no split is blocked.
- The segment sheet has no rows until s04–s06 are recorded. If it stays
  empty, the report says **"not measured"**, not "not attempted": the plan's
  "single annotator" line is for Krippendorff's α only.
- WER: the acted datasets give their reference text in the file name, so one
  English WER number can be printed. Hindi waits for the s01–s03 transcripts.
- The `promise` version is printed by `groutx/roleplay.py` but is not a column
  in `data/labels/roleplay_labels.csv`; see C-Q5 in `docs/questions-for-C.md`.

## 2026-12-13 — D1 state names differ from the plan

The plan says to remove `resigned` and `cooperative` from the five states, but
it does not name the two replacements. The Round 1 PDF is not in the repo. The
team keeps the current names (`DISTRESSED`, `RESIGNED`, `ANXIOUS`,
`COOPERATIVE`, `NEUTRAL`) so the frozen row contract, C4 labels and heads
mapping do not change. A judge who compares the rows to the PDF will see this
drift. Revisit before Round 2.
