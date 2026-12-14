# A7 train-window label proposal

**Status: proposed; no training labels have been generated.**

## What the repository has

- The frozen train split has 4,240 RAVDESS and TESS clips from 27 speakers. The manifest gives each clip a categorical emotion only.
- The calibration and final-test splits contain 32 and 30 role-play clips. C's segment sheet covers those role-play clips; its `state` and `distress` fields are populated, but all 186 `arousal` and `valence` cells are empty.
- No source audio is present under `data/raw/`.
- A8 already expects the six-column label shape `path,t,arousal,valence,state,speaker`.

## Recommended source and schema

Keep the frozen splits unchanged. Do not train on role-play clips from calibration or final test. For A7, collect window-level human ratings from audio whose clip and speaker are in `data/splits/train.csv`. A manageable first pass can use a speaker- and emotion-stratified subset, but record the included clip IDs and their hash; the current A7 provenance records the whole split hash, not the selected subset.

Write the normalized labels to `data/labels/train_windows.csv` with exactly these columns, so the same reader can validate A7 and A8 labels:

| Column | Meaning |
|---|---|
| `path` | Audio path relative to `data/raw/`, matching the split clip name. |
| `t` | Start time in seconds of the matching 4-second embedding window; one-second steps, starting at 0. |
| `arousal` | Numeric rating in `[-1, 1]`. |
| `valence` | Numeric rating in `[-1, 1]`. |
| `state` | Integer code from the frozen `schema.State` enum: 0 distressed, 1 resigned, 2 anxious, 3 cooperative, 4 neutral. |
| `speaker` | Canonical `speaker_id` from the frozen train split. |

Keep annotation method/version, annotator IDs, and included clip IDs/hash in a small provenance sidecar, not extra CSV columns: `groutx.calibrate` rejects extra label columns. The A7 loader should join each row to a saved embedding by `(path, t)`, verify its speaker and train-split membership, and reject duplicate windows or any calibration/final-test clip. Do not use a clip-level emotion label as if it were a measured window rating.

## Decisions the team must make

1. **Label source:** approve human ratings for train audio, or approve weak labels derived from RAVDESS/TESS emotion categories. Human ratings are recommended. Category-to-number mappings would be proxies, not observed arousal/valence.
2. **State meaning:** define how annotators assign the five frozen borrower-state classes to acted RAVDESS/TESS speech. The emotion categories do not map one-to-one to distressed, resigned, anxious, cooperative, and neutral.
3. **Coverage and agreement:** choose a stratified subset or the full train split, and one or two annotators plus the disagreement rule. A subset also requires A7 provenance to record exactly which train clips it used.
4. **A9 input:** confirm which raw `d` score is calibrated and whether C's binary `distress` segment labels are the target. If approved, only calibration-pile labels may fit A9; final-test labels remain held out. A7 currently trains no `d` head.

## Work that can proceed now

A6's split runner is ready, but a run here saved 0 of 4,240 clips because `data/raw/` is absent. A7's numerical trainer and A8's calibration evaluator exist; A8 stops because `data/labels/calibration.csv` and audio are missing. A9 has no implementation. A8/A9 cannot produce real results until their audio and labels, and A9's score/target decision, are available.
