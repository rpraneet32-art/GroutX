# Questions for C

From the review of PR #13 (merged as `ec46733`). Each question is short, and
each one needs a yes or no plus one line of detail.

| # | Topic | Status |
|---|---|---|
| C-Q1 | Role-play script names | Answered 2026-12-13 |
| C-Q2 | CREMA-D in the manifest | Answered 2026-12-13 |
| C-Q3 | Segment label sheet | Answered 2026-12-13 |
| C-Q4 | WER pairs | Answered 2026-12-13 |
| C-Q5 | Promise version in the clip sheet | Open |

## C-Q1 · Role-play script names

**Asked.** The plan's scenario table names ten scripts: `calm`, `angry`,
`anxious`, `distress`, `rising`, `resigned`, `sincere_promise`,
`evasive_promise`, `relative` and `bad_line`. The code uses five plus two.

**Answer.** `anxious` is not merged into another script. It is dropped.
`resigned` is dropped for the same reason. The file names follow the recording
guide, which has five scripts (`calm`, `angry`, `rising`, `distress`,
`promise`) plus the two extras. So the team uses **7 of the plan's 10 names**.

`promise` covers both versions. The sincere or vague choice is a **label**, not
a name, and it comes from the speaker: s01, s03 and s05 are sincere; s02, s04
and s06 are vague. This matches `roleplay.PROMISE` in the code.

If a worried, rushed clip or a flat, hopeless clip is needed, C can add it as a
new script word. That costs 2 clips per speaker.

**Why it matters:** the calibration and final-test piles read these names. The
drift is now recorded in `docs/decisions.md` and `report/threats.md`.

## C-Q2 · CREMA-D in the manifest

**Asked.** Task C2 names RAVDESS, CREMA-D and TESS. The manifest has RAVDESS
1,440 and TESS 2,800 rows, and no CREMA-D rows.

**Answer.** CREMA-D is **not dropped**. Two small planned jobs are open: the
7.5 GB Git LFS download has not run, and the manifest builder has no CREMA-D
parser yet. Its rows come the day the folder lands in `data/raw/crema/`.

RAVDESS and TESS alone cover the train and calibration splits, so nothing is
blocked today.

## C-Q3 · Segment label sheet

**Asked.** `data/labels/roleplay_segments.csv` has a header and no rows.

**Answer.** C marks the segments in Audacity (Ctrl+B), starting with the 30
clips we have, right after s04–s06 are recorded.

"Not attempted: single annotator" is the plan line for **Krippendorff's α
only**, not for the segments. Without segments there is no latch recall or
pre-trigger retreat number, so the honest fallback there is **"not measured"**,
not "not attempted".

## C-Q4 · WER pairs

**Asked.** `python -m groutx.asr --wer pairs.csv` works, but no `pairs.csv`
exists.

**Answer.** The reference is not typed by hand for the acted datasets. RAVDESS
has two fixed sentences and TESS has fixed words, so the reference comes from
the file name and the transcript from Whisper. C can print **one English WER
number now**.

Hindi needs the s01–s03 clips typed out by hand first, so it comes after the
transcript pass.

## C-Q5 · Promise version in the clip sheet

C says the sincere or vague `promise` version is a label. `groutx/roleplay.py`
prints it (`promise` field on each planned clip), but
`data/labels/roleplay_labels.csv` has no column for it: the sheet holds `file`,
`speaker`, `language`, `scenario`, `needs_human` and `outcome`, and `outcome`
is a different label (`kept`, `cancelled`, `complaint`, `abrupt_end`).

- Should the clip sheet get a `promise` column, or is the speaker table enough?
- If it gets a column, who fills it, and does `groutx/labels.py` check it
  against `roleplay.PROMISE`?
