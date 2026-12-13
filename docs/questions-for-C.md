# Questions for C

From the review of PR #13 (merged as `ec46733`). Each question is short, and
each one needs a yes or no plus one line of detail.

| # | Topic | Status |
|---|---|---|
| C-Q1 | Role-play script names | Open |
| C-Q2 | CREMA-D in the manifest | Open |
| C-Q3 | Segment label sheet | Open |
| C-Q4 | WER pairs | Open |

## C-Q1 · Role-play script names

The plan's scenario table names ten scripts: `calm`, `angry`, `anxious`,
`distress`, `rising`, `resigned`, `sincere_promise`, `evasive_promise`,
`relative` and `bad_line`.

`groutx/roleplay.py` and `roleplay_labels.csv` use five: `calm`, `angry`,
`rising`, `distress` and `promise`, plus the two extras.

- Is `anxious` merged into another script, or was it dropped?
- Is `resigned` dropped?
- Does the one `promise` name cover both the sincere and the evasive version?

The code refuses any other name, so a clip named `rp_s01_en_anxious_1.wav`
would be listed as unread and would not enter the manifest.

**Why it matters:** the calibration and final-test piles read these names. A
different set of names is a drift from the plan, and the tracking file must
record it.

## C-Q2 · CREMA-D in the manifest

Task C2 names RAVDESS, CREMA-D and TESS. `data/manifest.csv` has 4,240 rows:
RAVDESS 1,440 and TESS 2,800. CREMA-D has no rows.

- Did the team drop CREMA-D? If yes, why (licence, size, time)?
- If not, when will its rows be added?

## C-Q3 · Segment label sheet

`data/labels/roleplay_segments.csv` has a header and no rows. Task C4 says
"every recorded clip has a row and segment labels".

- Who marks the segments, and when?
- If there is no time, the report says "not attempted: single annotator". Is
  that the plan?

## C-Q4 · WER pairs

`python -m groutx.asr --wer pairs.csv` works, but no `pairs.csv` exists, so WER
was never measured on a real clip.

- Who writes the reference/hypothesis pairs? RAVDESS and TESS sentences are
  fixed, so the reference text is known.
- When can the report print one WER number per language?
