# Handover: Track A back to A

Date: 2026-12-16 (after PR #27, merge e162071)
From: Avni (Person C)
To: Krish (Person A)

C took Track A on 2026-12-15 and finished A6 and A7. A8 and A9 are open and
now go back to A. This doc says what is done, what files A needs from C's
machine, and the exact steps for A8, A9 and the final test. Run every command
from the repo root with the project `.venv` active (`.venv\Scripts\python.exe`
on Windows; a bare `python` may not see numpy).

## 1. Status

| Task | State | Where |
|---|---|---|
| A1-A5 | ✅ | `models/xlsr/`, `groutx/audio.py`, `groutx/quality.py`, `groutx/encoder.py` |
| A6 embedding run | ✅ on C's machine | `groutx/embed.py`; 4,240 `.npz` in `data/embeddings/` (git-ignored) |
| A7 trained heads | ✅ on C's machine | `groutx/train.py`, `groutx/runtrain.py`; `models/heads.joblib` (git-ignored) |
| A8 calibration eval | ✅ run: 1,734 samples; CCC arousal 0.318, CCC valence 0.032, UAR state 0.211 | `eval/dev_run.py`, `report/runs/A8.txt`, `data/labels/calibration.template.csv` |
| A9 isotonic `d` | ✅ fitted on 1,734 rows; reliability table in `report/runs/A9.txt` | `groutx/isotonic.py`, `report/runs/A9.txt`, `models/d_calibrator.joblib` |
| Final test | sealed | `eval/prepare_inputs.py --real --confirm-final-test` |

The 96 committed pseudo-labels in `data/labels/calibration.template.csv` are
the required calibration labels for A8 and A9. `report/threats.md` records how
they were made and their limits: arousal and valence come from a separate
pretrained model, and state comes from a fixed mapping of C4 segment cues.
The old PR #27 numbers were withdrawn and must not be quoted. A8 and A9
have been run with these committed pseudo-labels; see `report/runs/A8.txt` and
`report/runs/A9.txt`.

## 2. Files to get from C (not in git)

These are git-ignored, so a fresh clone does not have them. Ask C to copy
them over (USB or shared drive), keeping the same paths:

| File | Why | Check after copy |
|---|---|---|
| `models/heads.joblib` | A8, A9 and the final test score with it | `Heads.load()` gives `n_train=4240`, `encoder_layers=24`, pipeline `a6-acted-pad-center-roleplay-window-v1` |
| `data/raw/roleplay/*.wav` (62 files) | A8/A9 audio and the final test | 32 calibration (s01-s03) + 30 final test (s04-s06), 16 kHz |
| `data/raw/` RAVDESS + TESS | only to re-run A6/A7 | 1,440 + 2,800 clips |
| `data/embeddings/` (optional) | only to re-fit A7 without re-embedding | 4,240 `.npz` |

`models/xlsr/` (1.27 GB) is also needed; `scripts/fetch_model.py` gets it if
A's machine does not have it.

If copying is not possible, rebuild from the raw audio:
```bash
python -m groutx.embed --split data/splits/train.csv
python -m groutx.runtrain --dry-run
python -m groutx.runtrain
```

`groutx/train.py` now hashes the train split with CRLF turned into LF, so the
heads file built on one OS passes the provenance check on another.

## 3. A8 - calibration evaluation

Done when: the trained heads are scored on the calibration split only, with
CCC for arousal and valence and UAR for state.

Steps:
1. **Use the committed labels.** `data/labels/calibration.template.csv`
   contains the required 96 pseudo-labeled calibration rows (32 clips x 3
   segments), including arousal, valence and state. `report/threats.md`
   records how the pseudo-labels were made and their limits. Do not replace
   them with separate script-word or distress-flag values. All five states
   must appear, or `dev_run` stops.
2. **Expand to the 1 s grid:**
   ```bash
   python -m groutx.mklabels_rp --dry-run
   python -m groutx.mklabels_rp
   ```
   This writes `data/labels/calibration.csv` (`path,t,arousal,valence,state,speaker`).
   It caps each segment at the clip's real length (one clip,
   `rp_s01_en_angry_1.wav`, is shorter than its segment sheet says).
3. **Score:**
   ```bash
   python -m eval.dev_run > report/runs/A8.txt
   ```
   If `models/calibration_embeddings.joblib` exists from the A9 precompute
   step, A8 reads the clip embeddings from it and skips the encoder. If the
   cache is missing, stale, or uses another layer count, A8 falls back to
   embedding the clips again. It prints the sample count, CCC arousal, CCC
   valence and UAR state. The run is saved in `report/runs/A8.txt` and copied
   into `docs/project-tracking.md`.

Expect low numbers: the heads were fitted on acted RAVDESS/TESS with weak
labels, and role-play is a different domain. Report them as they are.

## 4. A9 - isotonic calibration of `d`

Done when (plan 2.3): the reliability curve is near the diagonal on the
calibration set, and the final test set stays untouched.

Code is built and tested on `main` (`groutx/isotonic.py`,
`tests/test_isotonic.py`):
- Raw score: the uncalibrated `d` from `RealRows`.
- Target: 1 when the committed calibration label is `state == 0`, else 0.
- Fit: calibration labels only. Final-test labels are never read.
- Output: `models/d_calibrator.joblib`; `RealRows` applies it when present.
- CLI prints the reliability table (predicted vs observed per bin).

The 96 committed pseudo-labels are the required calibration labels. After `python -m groutx.mklabels_rp`:
```bash
python -m groutx.isotonic --precompute   # optional; caches raw d and clip embeddings
python -m groutx.isotonic
```
Run the precompute before A8 so A8 and A9 share one embedding pass. The
embedding cache is `models/calibration_embeddings.joblib`.
The run is saved in `report/runs/A9.txt`; copy the reliability table into
`docs/project-tracking.md` and the report. Do not open the final test for this.

A9 waits for A8's ratings, since both use the same calibration labels.

## 5. Final test (after A8 and A9 are frozen)

Open once, never tune on it.
1. `data/labels/final_test.csv` contains the required 90 final-test rows
   (30 clips x 3, speakers s04-s06) with the same six columns. They use the
   same pseudo-label method as the calibration labels; `report/threats.md`
   records that disclosure. Regenerate them only with
   `python scripts/pseudo_label_calibration.py --split final_test`.
2. Run:
   ```bash
   python -m eval.prepare_inputs --real --confirm-final-test
   python -m eval.run_metrics --input eval/metrics_inputs.json
   python -m eval.make_table
   ```
   `prepare_inputs` refuses to run without `--confirm-final-test`, checks the
   heads provenance before opening the labels, and also scores pitch-shifted
   audio (+3.16 / -3.86 semitones) for ΔUAR and flip rate. It embeds 30 clips
   three times each, so it is the slowest run; start it early.

Done on 2026-12-16, after the A8/A9 freeze at `b78d313`. The labels were
generated once and not changed.
- `report/runs/C8-final.txt`: 90 samples, real mode, split `final_test`.
- `report/runs/C6-final.txt`: CCC arousal 0.182, CCC valence 0.061,
  UAR state 0.138, fairness gap language 0.070, delta UAR -0.015,
  flip rate 0.500. WER, latency, latch and gender/age gaps are
  "not attempted" because there is no data for them.
- `report/runs/C12-final.txt`: `report/results.md` rebuilt, 26 rows.
These values measure agreement with the pseudo-labels, not with human
ratings (see `report/threats.md`).

## 6. Rules and checks

- Do not change `data/splits/*.csv` or `SPLIT_HASH.txt`
  (`b92c378b5b33e317b855db8595383c40d5f8bcf2c1052a8e9e9305486f134982`).
- Do not edit `groutx/schema.py`.
- Never invent a number. A missing input is "not attempted: reason".
- No audio or model files in git.
- Role-play clips never train A7.
- Tests after a change:
  `pytest tests/test_mklabels_rp.py tests/test_dev_run.py tests/test_prepare_inputs.py tests/test_train.py`.
  Full suite last run: 753 passed, 16 skipped (PR #27).
- Add rows to `docs/project-tracking.md`; do not rewrite old ones.
- Open questions for A go in `docs/questions-for-A.md`.
