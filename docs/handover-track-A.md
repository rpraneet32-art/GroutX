# Handover: Track A to C

Date: 2026-12-15
From: Krish (Person A)
To: C

Track A has five done tasks (A1-A5) and four open tasks (A6, A7, A8, A9).
C now owns the open Track A work and has the raw audio and labels needed to
finish it. This doc lists what each task needs, what is already built, and the
steps to finish. Run all commands from the repo root with the project `.venv`
active (`.venv\Scripts\python.exe` on Windows).

## 1. What is done

| Task | Done when (plan) | State | Where |
|---|---|---|---|
| A1 model folder | Model loads with the network off | ✅ | `models/xlsr/` (1.27 GB weights), `scripts/fetch_model.py`, `groutx/encoder.py` |
| A2 ingest | 60 s clip to 177 windows | ✅ | `groutx/audio.py` |
| A3 VAD | Voiced marks within 5 points of labels | ✅ | `groutx/audio.py` |
| A4 `q` score | One `q` per second in 0..1 | ✅ | `groutx/quality.py` |
| A5 encoder | One 4 s window to a finite unit 1024-d vector | ✅ | `groutx/encoder.py` |

## 2. What is ready for A6-A9

- `data/manifest.csv`: 4,302 rows (RAVDESS 1,440, TESS 2,800, role-play 62).
- `data/splits/`: frozen `train.csv` (4,240 clips), `calibration.csv` (32
  role-play clips), `final_test.csv` (30 role-play clips). Do not change these
  files or the hash `b92c378b5b33e317b855db8595383c40d5f8bcf2c1052a8e9e9305486f134982`.
- `data/labels/train_windows.csv`: 4,240 weak labels for A7 (one row per train
  clip at `t=0`, from the emotion tag). Columns:
  `path,t,arousal,valence,state,speaker`. State counts: 0: 1184, 1: 592,
  2: 1184, 3: 784, 4: 496 (all five states present).
- `groutx/mklabels.py`: rebuilds `train_windows.csv`.
- `groutx/embed.py`: A6 single clip and whole-split embedding.
- `groutx/train.py`: A7 fit and `models/heads.joblib` format.
- `groutx/runtrain.py`: A7 runner; joins labels to A6 embeddings and fits.
- `eval/dev_run.py`: A8 calibration scoring.
- `groutx/calibrate.py`: label checker and per-layer CCC/UAR table (uses the
  seeded `RealRows` heads, not the trained A7 heads).
- Offline kit: `wheels/` has 135 wheels including whisper; `scripts/check_offline.py`
  prints READY.

## 3. Remaining tasks and what each needs

### A6 - whole-split embedding run

Done when: every clip of the frozen train split has a saved embedding file.

Status: partial. Code is done (`groutx/embed.py`). The full run saved 0 of 4,240
clips here because `data/raw/` audio was absent.

Need:
- Train audio under `data/raw/`. `groutx.embed` finds each clip by file name
  anywhere under `data/raw/` (it also checks manifest paths), so keep the
  download folders as they are (for example `data/raw/ravdess/Actor_01/...wav`,
  `data/raw/tess/...wav`).

Steps:
```bash
python -m groutx.embed --split data/splits/train.csv
```
It writes one `.npz` per clip to `data/embeddings/` and prints saved and
skipped clips (exit code 1 if none saved). Useful flags: `--limit N` for a
short trial, `--out DIR`, `--raw DIR`. Done when all 4,240 train clips save
with no unexplained skips.

### A7 - trained heads

Done when: arousal, valence and state are fitted from embeddings plus labels,
and one joblib file is saved.

Status: partial. Trainer is built and tested on made-up arrays. Runner and weak
labels exist. No `models/heads.joblib` yet because embeddings are missing.

Need:
- A6 embeddings in `data/embeddings/`.
- Label decision (recorded in `docs/decisions.md`): report train-pile human
  ratings only if they exist by the cutoff (16 Dec, 21:00). Otherwise report the
  weak-label fit and state the limit in `report/threats.md` and the report:
  category-mapped, one value per clip, acted clips only.

Steps:
```bash
python -m groutx.runtrain --dry-run   # check label/embedding join and state counts
python -m groutx.runtrain             # writes models/heads.joblib
```
Notes:
- The join keys are the clip path (repo-relative, as stored in each `.npz`)
  and the window index `t` (0, 1, ...). `runtrain --dry-run` prints skipped
  windows with no label.
- `fit()` needs at least 2 rows and at least 2 state classes. The weak labels
  cover all five states.
- The heads file records `n_train`, the train split hash, the embedding
  pipeline and the encoder layer count from the A6 files. A8 checks all four.
- Optional flags: `--labels PATH` (for a human-rating file with the same
  columns), `--embeddings DIR`, `--split PATH`, `--out PATH`.

### A8 - calibration evaluation (S2)

Done when: the trained heads are scored on the calibration split only, with CCC
for arousal and valence and UAR for state.

Status: partial. `eval/dev_run.py` is built. It stops now with
`labels file missing: data/labels/calibration.csv`.

Needs:
1. A7 `models/heads.joblib`.
2. The 32 calibration role-play clips at `data/raw/roleplay/rp_*.wav`
   (speakers s01-s03).
3. Human arousal/valence ratings for the 96 calibration-pile segments in
   `data/labels/roleplay_segments.csv`.
4. `data/labels/calibration.csv` with exactly these six columns:
   `path,t,arousal,valence,state,speaker` (extra columns are rejected).
   Rules checked by `groutx.calibrate.check_labels` and `eval/dev_run.py`:
   - `path` is relative to `data/raw/`, for example
     `roleplay/rp_s01_en_calm_1.wav` (the default `--audio` is `data/raw`).
   - `t` is a time in seconds on the 1 s embedding grid of that clip
     (0, 1, 2, ...). It must map to an existing window of the clip. Duplicate
     times in one clip are rejected.
   - `arousal` and `valence` are finite numbers in -1..1.
   - `state` is an integer 0..4: 0 distressed, 1 resigned, 2 anxious,
     3 cooperative, 4 neutral. All five states must appear across the
     calibration labels, or `eval/dev_run.py` stops.
   - `speaker` is the split ID (`s01`, `s02`, `s03` for calibration). Rows
     from final-test speakers (s04-s06) are rejected.
   - The segment sheet `data/labels/roleplay_segments.csv` uses script words
     (`calm`, `angry`, `rising`, `distress`, `promise`, `relative`,
     `bad_line`) plus a 0/1 `distress` flag. The team must agree on a
     word-to-state mapping before the converter is written. A row can use each
     segment's start/end times to pick one or more window times inside it.
   - Calibration-pile segments are for A8/A9 only. Final-test segments (90)
     are used only for the final CCC/UAR, opened once, never for tuning.

Steps:
```bash
# write a small converter roleplay_segments.csv -> calibration.csv (calibration pile only)
python -m eval.dev_run
```
Notes:
- `eval/dev_run.py` re-embeds each labelled calibration clip with the trained
  layer count; you do not need to pre-embed the calibration split.
- It prints the calibration sample count, CCC arousal, CCC valence and UAR
  state. It does not write a file, so save the output (for example to
  `report/runs/A8.txt`) or copy the numbers into the report.
- Optional flags: `--labels`, `--split`, `--train-split`, `--audio`, `--heads`.
- `python -m groutx.calibrate --labels data/labels/calibration.csv --audio data/raw`
  is a separate tool. It prints CCC/UAR per encoder layer count and picks a
  layer count using the seeded demo heads, not the trained A7 heads. Use it
  only as a check; A8 takes the layer count from `models/heads.joblib`.

### A9 - isotonic calibration of `d`

Done when (plan 2.3): the reliability curve is near the diagonal on the
calibration set, and the final test set stays untouched.

Status: not started. No isotonic code exists; there is no
`models/d_calibrator.joblib`. `groutx/train.py` fits only arousal, valence and
state (`Predictions` has no `d`). In `groutx/heads.py`, `d` is a fixed seeded
score from `_weights`.

Needs:
1. Team decision: which raw `d` score is calibrated, which target is used
   (the 0/1 `distress` column in `roleplay_segments.csv` is the natural one),
   and where the calibrated `d` plugs into scoring (`RealRows`/heads).
2. Calibration-pile audio and role-play segment ratings (same data as A8).
   Fit the isotonic map on calibration only; never tune on final test.
3. New code and a test (for example `groutx/isotonic.py` and
   `tests/test_isotonic.py`; the plan names 2.3 as `groutx/heads.py`).
4. Save the fit as `models/d_calibrator.joblib` (the offline check and
   `--rows real` look for this file) and connect it to the row/score path.
5. Report the reliability check on calibration (predicted vs observed) and
   note any gap.

Steps: agree the decision, implement and test the isotonic fit, fit on the
calibration pile, save the calibrator, run once on calibration, then open the
final test once at the end.

## 4. After A8/A9: final-test numbers

- Final-test audio (30 clips, speakers s04-s06) is not recorded yet. Record it
  before the final run.
- Final-test ratings: 90 segments, same 186-segment sheet, same word-to-state
  mapping, opened once.
- `python -m eval.prepare_inputs --real` is still a stub (prints "not attempted"
  and exits 2). It needs a real path that runs the A7 heads on the final-test
  split, joins final-test labels, and builds `eval/metrics_inputs.json`. Then
  `python -m eval.run_metrics --input eval/metrics_inputs.json` and
  `python -m eval.make_table` rebuild `report/results.md`.
- `report/results.md` rows stay "not attempted" until those inputs exist.
- Final-test CCC/UAR for A9 go in `report/results.md` once opened.

## 5. Checks and files

- Run focused tests after a change:
  `pytest tests/test_embed.py tests/test_mklabels.py tests/test_train.py tests/test_dev_run.py tests/test_calibrate.py`
- Full suite: `pytest -q` (run it; see `docs/project-tracking.md` for the last
  recorded result).
- Do not train on role-play clips. All 62 are in calibration or final test.
- Do not change `data/splits/*.csv` or `data/splits/SPLIT_HASH.txt`.
- Keep `docs/project-tracking.md` current (add rows; do not rewrite old ones).
- Repo: https://github.com/rpraneet32-art/GroutX
