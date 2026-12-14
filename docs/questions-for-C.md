# Questions for C

From the review of PR #13 (merged as `ec46733`). Each question is short, and
each one needs a yes or no plus one line of detail.

| # | Topic | Status |
|---|---|---|
| C-Q1 | Role-play script names | Answered 2026-12-13 |
| C-Q2 | CREMA-D in the manifest | Answered 2026-12-13 |
| C-Q3 | Segment label sheet | Answered 2026-12-13 |
| C-Q4 | WER pairs | Answered 2026-12-13 |
| C-Q5 | Promise version in the clip sheet | Answered 2026-12-14 |
| C-Q6 | Split file columns | Answered 2026-12-14 |
| C-Q7 | Manifest rows for role-play clips | Answered 2026-12-14 |
| C-Q8 | Per-window labels for A7 | Answered 2026-12-14 |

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

**Answer.** No new column. The promise version is one bit per speaker, not one
per clip: `roleplay.PROMISE` maps s01, s03 and s05 to sincere and s02, s04 and
s06 to vague, and `roleplay.py` already prints it on each planned clip. A
column would repeat that bit on all 62 rows and would need a new check in
`labels.py` for no new information. The clip sheet keeps its 7 columns. The
version stays in the speaker table.

## Answers to the notice board questions (2026-12-14)

The notice board asked C three questions on the data task. The answers follow.
They add no code and change no sheet.

### C-Q6 · Are the split file columns final, or will C5 rewrite them?

**Answer.** Final. C5 will not rewrite them. The columns are
`file_name, speaker_id, pile, language, script_id`, and C5 is closed: the hash
`b92c378b5b33e317b855db8595383c40d5f8bcf2c1052a8e9e9305486f134982` is shipped
in `data/splits/SPLIT_HASH.txt` and `tests/test_splits.py` rebuilds the three
files and compares them and the hash. A rewrite would change the hash and break
that check, so nobody changes these columns without a team decision.

### C-Q7 · Should role-play clips get manifest rows?

**Answer.** Yes, once the audio is on the build machine. `calibration.csv` holds
32 rows and `final_test.csv` holds 30, and every one is a role-play clip. Without
manifest rows, `rows_for_split()` reports that whole pile as missing.

The source is `data/labels/roleplay_labels.csv`, which has one row for each of
the 62 clips:

- `file` → `file_name`
- `speaker` → `speaker_id` (`s01` … `s06`)
- `language` → `language`
- the script number in the file name → `script_id`

`pile` stays in the split file. It is split data, not clip data. The builder
needs a role-play name parser, the same way it has one for RAVDESS and TESS, and
it needs the clips under `data/raw/`, because a manifest row with no audio cannot
be scored.

### C-Q8 · Which file holds the per-window arousal, valence and state labels, and in which columns?

**Answer.** `data/labels/roleplay_segments.csv`. Its columns are
`file, start_s, end_s, state, distress, arousal, valence`, with one row per
segment: 186 rows today, three for each clip. A 4 s window takes the `state` of
the segment it starts in, so the `state` target has a source now.

The sheet now has the two rating columns. `arousal` and `valence` both run from
−1.0 to 1.0, as `groutx/schema.py` says, and `groutx/labels.py` rejects a value
that is outside that range or is not a number. An empty cell is not an error:
it means C has not marked that segment yet.

All 186 segments are empty today, so arousal and valence have no training values
yet. C fills them, one number for each segment. `python -m groutx.labels` counts
how many segments carry each number, and an Audacity re-import keeps a number
that is already there.
