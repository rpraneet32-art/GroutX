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

## D1 — Which five state names go in the `state` column

**Decision.** Round 1 keeps the current five names: `DISTRESSED`, `RESIGNED`,
`ANXIOUS`, `COOPERATIVE`, `NEUTRAL` (codes 0 to 4).

**Why.** The beginner plan says to remove `resigned` and `cooperative`, but it
does not name the two replacements, and the Round 1 PDF is not in the repo.
Changing the codes would touch C4 labels, the heads mapping and the tests. The
team chose to keep the frozen contract for Round 1 and record the drift.

**Drift.** This differs from the plan's D1 answer. The drift is recorded in
`report/threats.md`. Revisit before Round 2 if the PDF names the two states.

**Settled.** 2026-12-13, by the team.

## C-Q1 — Role-play script names

**Decision.** Round 1 uses seven names, not the plan's ten: `calm`, `angry`,
`rising`, `distress`, `promise`, plus the extras `relative` and `bad_line`.
`anxious` and `resigned` are dropped. The sincere or vague version of `promise`
is a label from the speaker table (s01, s03, s05 sincere; s02, s04, s06 vague),
not a file-name word.

**Why.** The file names follow the recording guide, which has five scripts and
two extras. A new script word costs 2 clips per speaker. If a worried, rushed
clip or a flat, hopeless clip is needed, C can add one as a new word.

**Drift.** This differs from the plan's ten-name table. It is recorded in
`report/threats.md`. The code and the label sheet use the same seven names, so
the sheets and the intake tool agree.

**Settled.** 2026-12-13, by C.

## Q12 — Consent as one check or a step machine

**Decision.** Round 1 keeps one check. The app shows the notice, asks for the
answer, and passes it to `consent.check_consent`. Only `CONFIRMED` scores.

**Why.** The row maker needs one final state, not five. The step machine adds
screens, not a new safety rule. `report/threats.md` records that the steps are
not built.

**Settled.** 2026-12-13.

## Q13 — Stub rows and consent

**Decision.** `StubRows` takes `consent_response`. The default is `CONFIRMED`,
so existing tests keep their rows. Any other answer returns zero rows, the
same as `RealRows`.

**Why.** A stub call without consent must not look scoreable. The default
keeps the old test call sites working without hiding the rule.

**In code.** `groutx/stub.py`; tested by `tests/test_consent.py`.

**Settled.** 2026-12-13.

Handoff: a human should answer within 30 s. If nobody answers, a callback is promised within 2 hours (CALLBACK_WITHIN_S in groutx/handoff.py).

## A7 label source and reporting rule

**Decision (2026-12-15).** Option C, with a leak fix. The reported A7 fit uses
human arousal/valence ratings from train-pile audio once they are ready. Until
then, the reported A7 fit uses the weak emotion-tag labels in
`data/labels/train_windows.csv`. When the weak-label fit is reported, the report
and `report/threats.md` must state the limit: labels come from emotion
categories, give one value per clip, and cover acted clips only. The fit that is
not reported is shown only as a comparison.

**Leak fix.** All 62 role-play clips, and therefore all 186 role-play segments
in `data/labels/roleplay_segments.csv`, sit in the frozen calibration (32 clips)
and final-test (30 clips) splits. None are in `train.csv`. Rating and training
A7 on those 186 segments would train on the scored clips. The 186 role-play
ratings are used only for A8 and A9. They never enter
`data/labels/train_windows.csv`.

**Cutoff.** 16 December 2026, 21:00. Train-pile human ratings must exist by
then to be the reported A7 fit. In practice the team does not expect train-pile
human ratings this week, so the reported A7 fit will be the weak-label fit
unless IEMOCAP access arrives. The report and `report/threats.md` say this
plainly.

**Role-play ratings.** Calibration-pile segments (32 clips) are used for A8/A9
only. Final-test segments (30 clips) are used only for the final CCC/UAR in
`report/results.md`, opened once, never for tuning.

**Ratings plan.** C rates all 186 role-play segments. D is the blind second
rater on about 60 of them, so the team can compute Krippendorff's alpha. A
can help with the ratings. These ratings feed A8/A9 only. They never enter
`data/labels/train_windows.csv`.

**Settled.** 2026-12-15, by the team (D proposed, A relayed).
