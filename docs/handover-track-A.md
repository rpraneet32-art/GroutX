# Handover: Track A to C

Date: 2026-12-15
From: Krish (Person A)
To: C

Track A has five done tasks (A1–A5) and four open tasks (A6, A7, A8, A9).
C now owns the open Track A work and has the raw audio and labels needed to
finish it. This doc lists what each task needs, what is already built, and the
steps to finish.

## 1. What is done

| Task | State | Where |
|---|---|---|
| A1 model folder | ✅ | `models/xlsr/` (1.27 GB weights), `scripts/fetch_model.py`, `groutx/encoder.py` |
| A2 ingest | ✅ | `groutx/audio.py` |
| A3 VAD | ✅ | `groutx/audio.py` |
| A4 `q` score | ✅ | `groutx/quality.py` |
| A5 encoder | ✅ | `groutx/encoder.py` |

## 2. What is ready for A6–A9

- `data/manifest.csv`: 4,302 rows (RAVDESS 1,440, TESS 2,800, role-play 62).
- `data/splits/`: frozen `train.csv` (4,240 clips), `calibration.csv` (32
  role-play clips), `final_test.csv` (30 role-play clips). Do not change these
  files or the hash `b92c378b…`.
- `data/labels/train_windows.csv`: 4,240 weak labels for A7 (one row per train
  clip at `t=0`, from the emotion tag). Columns:
  `path,t,arousal,valence,state,speaker`.
- `groutx/mklabels.py`: rebuilds `train_windows.csv`.
- `groutx/runtrain.py`: joins labels to A6 embeddings and fits heads.
- `eval/dev_run.py`: A8 calibration scoring.
- `groutx/calibrate.py`: per-layer CCC/UAR table and label checker.
- Offline kit: `wheels/` has 135 wheels including whisper; `scripts/check_offline.py`
  prints READY.

## 3. Remaining tasks and what each needs

### A6 — whole-split embedding run

Status: partial. Code is done (`groutx/embed.py`). It saved 0 of 4,240 clips
here because `data/raw/` audio was absent.

Need:
- Train audio in `data/raw/` at the paths in the manifest (for example
  `data/raw/ravdess/Actor_01/…wav`, `data/raw/tess/…wav`).

Steps:
```bash
python -m groutx.embed --split data/splits/train.csv
```
It writes one `.npz` per clip to `data/embeddings/` and lists skipped clips.
Done when all 4,240 train clips save with no unexplained skips.

### A7 — trained heads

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
The fit checks that all five states exist in the labels and records the train
split hash, pipeline and layer count in the heads file.

### A8 — calibration evaluation (S2)

Status: partial. `eval/dev_run.py` is built. It stops now with
`labels file missing: data/labels/calibration.csv`.

Needs:
1. A7 `models/heads.joblib`.
2. The 32 calibration role-play clips at `data/raw/roleplay/rp_*.wav`.
3. Human arousal/valence ratings for the 96 calibration-pile segments in
   `data/labels/roleplay_segments.csv`.
4. `data/labels/calibration.csv` in this exact format:
   `path,t,arousal,valence,state,speaker`
   Rules checked by `groutx.calibrate.check_labels` and `eval/dev_run.py`:
   - `path` is relative to `data/raw/`, for example
     `roleplay/rp_s01_en_calm_1.wav`.
   - `t` is on the 1 s embedding grid inside the clip. No duplicate times.
   - `arousal` and `valence` are in −1..1.
   - `state` is an integer 0..4: 0 distressed, 1 resigned, 2 anxious,
     3 cooperative, 4 neutral. All five states must appear.
   - `speaker` is the split ID (`s01`, `s02`, `s03` for calibration).
   - The segment sheet uses script words (`calm`, `angry`, …) plus a 0/1
     `distress` flag. The team must agree on a word-to-state mapping before the
     converter is written.
   - Calibration-pile segments are for A8/A9 only. Final-test segments (90)
     are used only for the final CCC/UAR, opened once, never for tuning.

Steps:
```bash
# write a small converter roleplay_segments.csv -> calibration.csv (calibration pile only)
python -m groutx.calibrate --labels data/labels/calibration.csv --audio data/raw
python -m eval.dev_run
```
`eval.dev_run` prints the calibration sample count, CCC arousal, CCC valence
and UAR state. `groutx.calibrate` prints the per-layer table and picks layers;
use its output only if it helps, since the heads file fixes the layers.

### A9 — isotonic calibration of `d`

Status: not started. No isotonic code exists; there is no
`models/d_calibrator.joblib`. `groutx/train.py` fits only arousal, valence and
state. `d` in `groutx/heads.py` is a fixed seeded score.

Needs:
1. Team decision: which raw `d` score is calibrated, which target is used
   (the `distress` 0/1 column in `roleplay_segments.csv` is the natural one),
   and where the calibrated value plugs into scoring.
2. Calibration-pile labels and audio (same as A8). Fit on calibration only.
3. New code and a test (for example `groutx/isotonic.py` +
   `tests/test_isotonic.py`).
4. Save the fit as `models/d_calibrator.joblib` and connect it to the row/score
   path.

Steps: agree the decision, implement and test the isotonic fit, fit on the
calibration pile, save the calibrator, run once on calibration, then open the
final test once at the end.

## 4. After A8/A9: final-test numbers

- Final-test audio (30 clips, speakers s04–s06) is not recorded yet. Record it
  before the final run.
- `python -m eval.prepare_inputs --real` is still a stub (exits 2). It needs a
  real path that runs A7 heads on the final-test split and joins final-test
  labels, then `python -m eval.run_metrics` and `python -m eval.make_table`.
- `report/results.md` rows stay "not attempted" until those inputs exist.

## 5. Checks and files

- Run a focused test after a change:
  `pytest tests/test_embed.py tests/test_mklabels.py tests/test_train.py tests/test_dev_run.py`
- Full suite: `pytest -q` (last main run: 646+ passed; see tracker).
- Do not train on role-play clips. All 62 are in calibration or final test.
- Do not change `data/splits/*.csv` or `data/splits/SPLIT_HASH.txt`.
- Keep `docs/project-tracking.md` current (add rows; do not rewrite old ones).
- Repo: https://github.com/rpraneet32-art/GroutX
