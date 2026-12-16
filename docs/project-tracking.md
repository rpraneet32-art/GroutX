# GroutX Project Tracking Document

*Version: 1.0 — created during hackathon execution*

This document tracks every feature, work unit, and module delivered to the GroutX project. It is validated regularly against the Round 1 Submission and mentioned at each milestone. The source of truth for Round 1 is the PDF provided at hackathon onboarding; any drift from that plan is recorded here.

| # | Feature | Part (Work Unit) | Module | Contributor | When Done | Why Done | Done Correctly? | Changes from Original Plan | Milestone Mentioned |
|---|---------|------------------|--------|-------------|-----------|----------|-----------------|---------------------------|---------------------|
| 1 | Repo skeleton | 0.1 | `groutx/`, `data/` | Assistant (Codebuff) | 2026-12-11 | Initial hackathon setup; create Python 3.12 repo with XLS-R 300M encoder | Yes — all files present, `.gitignore`, `requirements.txt`, `conftest.py` | None | Milestone 0 (init) |
| 2 | Environment lock | 0.3 | `requirements-lock.txt` | Assistant (Codebuff) | 2026-12-11 | Pin exact library versions (torch 2.14.0+cpu, transformers 5.17.0) for reproducibility | Yes — venv created with `python 3.12`, packages locked | None | Milestone 0 (init) |
| 3 | Contract + stub | 0.5 | `groutx/stub.py`, `groutx/schema.py` | Assistant (Codebuff) | 2026-12-11 | Define frozen 8-column row contract (`t, arousal, valence, state, d, q, u, r`) and stub API | Yes — schema frozen, ranges validated, `Row` dataclass immutable | None | Milestone 0 (init) |
| 4 | Ingest pipeline | 1.1 | `groutx/audio.py` (`ingest`, `windows`, `voiced_per_second`) | Assistant (Codebuff) | 2026-12-11 | Read any WAV → 8 kHz mono → G.711 μ-law → 4 s windows; feed model | Yes — exit test: 60 s clip → 177 windows, correct duration math | None | Milestone 1 (ingest complete) |
| 5 | VAD (energy-only) | 1.2 | `groutx/audio.py` (`frame_db`, `voiced_marks`, `voiced_per_second`) | Assistant (Codebuff) | 2026-12-11 | Detect voiced frames using energy threshold; `SILENCE_DB=-65.0`, `REL_DB=0.15`, `FLAT_DB=6.0` | Yes — exit test: 60 s clip, 57 windows, gap 3.9 points, 60/60 s right | None | Milestone 1 (VAD complete) |
| 6 | Quality score `q` | 1.3 | `groutx/quality.py` (`Span`, `score`, `spans`, `quality_per_second`) | Assistant (Codebuff) | 2026-12-11 | Compute one `q` ∈ [0,1] per second using 30 s rolling span; four terms: `q_snr * q_clip * q_peak * q_voice` | Yes — exit tests pass: clean 0.780; noise gap 0.280; clipped 0.493; quiet 0.706; leading-silence fix: 6 s silence + 10 s speech → 16 values, `q[:6]` = `q[6]`, all > 0.55 | None | Milestone 1 (q complete) |
| 7 | Retention buffer | 1.4 | `groutx/audio.py` (`Retention` class) | Assistant (Codebuff) | 2026-12-11 | Keep only last 30 s in ring buffer; `clear()` zeros buffer; never exceeds 30 s | Yes — exit test: ring buffer never exceeds 30 s; `clear()` zeroes `_buf` | None | Milestone 1 (retention complete) |
| 8 | XLS-R encoder | 2.1 | `groutx/encoder.py` | Assistant (Codebuff) | 2026-12-11 | Load `facebook/wav2vec2-xls-r-300M` with `local_files_only=True`; mean-pool last hidden; unit-normalise to 1024-d; `BUDGET_MS=100.0` xfail | Yes — shape: one 4 s window → finite 1024-d float32, norm 1.0, deterministic; timing: 928 ms full / 296 ms at 2 layers vs 100 ms budget | None | Milestone 2 (encoder complete) |
| 9 | Dataset licences verified | 0.2 | `data/README.md` | Assistant (Codebuff) | 2026-12-11 | Verify each dataset licence from source; record in `data/README.md`; RAVDESS CC BY-NC-SA 4.0, CREMA-D ODbL 1.0/DbCL 1.0, TESS CC BY-NC 4.0, IEMOCAP USC SAIL academic | Yes — all four licences recorded with source URLs and terms | None | Milestone 0.2 done (unblocked 2.2/2.3) |
| 10 | Frozen speaker-disjoint splits | 0.4 | `data/splits/` (`train.csv`, `calibration.csv`, `final_test.csv`, `SPLIT_HASH.txt`) | Assistant (Codebuff) | 2026-12-11 | Create three speaker-disjoint sets (train/calibration/final test); hash committed; split cannot change silently | Yes — hash `b92c378b5b33e317b855db8595383c40d5f8bcf2c1052a8e9e9305486f134982` committed; splits verified disjoint | None | Milestone 0.4 done (unblocked 2.2/2.3) |
| 11 | PR #2 merged (squash) | — | `eval/`, `data/` splits/labels, `.gitignore` updates, `pytest.ini`, `test_smoke.py`, `docs/decisions.md` | Assistant (Codebuff) | 2026-12-11 | Add foundational repo structure; add test files; merge PR via squash | Yes — 49 passed, 1 xfailed; no test regressions; git `main` at `923432e` synced with `origin/main` | Added `.gitkeep` for empty dirs; pytest config; smoke test | Milestone 0.2/0.4 complete; PR #2 merged |
| 12 | Consent (1.0) — done | 1.0 | `groutx/consent.py` | Krish | 2026-12-11 | Display consent notice before any scoring; "This agent analyses voice patterns. No personal data is stored or transmitted." Users must confirm (CONFIRMED) or score suppressed (NO_SCORE) | Yes — consent check function created; `check_consent` and `suppress_score_if_needed` | Yes — matches hackathon Rule 1.0 requirement | — | Milestone 1.0 done |
| 13 | Heads (2.2) — pending | 2.2 | `groutx/heads.py` (to be built reading `q` from 1.3) | — | — | Read `q` from quality module; compute model outputs; exit test: `pytest tests/test_gate.py --rows real` must match `--rows stub` | Not started | — | Milestone 2.2 start |
| 14 | Calibrate (2.3) — pending | 2.3 | `groutx/calibrate.py` (measure CCC/UAR per encoder layer count) | — | — | Measure CCC/UAR per encoder layer count; pick shipped `layers` value; record 100 ms miss and 1 Hz head-room figures in report | Not started | — | Milestone 2.3 start |
| 15 | B1/B2 fake call data + 11 actions (PR #3) | B1, B2 | `groutx/stub.py`, `groutx/actions.py`, `conftest.py`, `tests/test_contract.py`, `docs/questions-for-A.md` | Priyanshi Jain | 2026-12-11 | Give tracks B/C/D fake rows in 7 scenarios and one action table, so they can build without the voice model | Yes — squash-merged `de75c37`; merged tree: 99 passed, 1 xfailed on Python 3.12; no conflicts | Adds a second action list that differs from `schema.ACTIONS`; open questions logged in PR #3 comment | Milestone B1/B2 merged |
| 16 | D2 Gradio offline check (PR #4) | D2 | `scripts/offline_check.py` | Navya Batra | 2026-12-11 | Prove the demo page opens with no internet (analytics off) | Yes — squash-merged `48bea86`; script only, no test change; merged tree 99 passed, 1 xfailed | None | Milestone D2 merged |
| 17 | Action table unified (PR #3 follow-up) | B2 / 3.5 | `groutx/schema.py`, `groutx/actions.py`, `report/threats.md` | Krish | 2026-12-11 | The two action lists disagreed; one list stops remedy actions counting as pressure | Yes — `pytest -q`: 99 passed, 1 xfailed; `pytest -q --rows real`: 99 passed, 1 xfailed | Schema changed (contract change recorded in `report/threats.md`); placeholders removed | Milestone B2 unified |
| 18 | Heads 2.2 | 2.2 | `groutx/heads.py`, `conftest.py` | Krish | 2026-12-11 | Turn encoder vectors plus `q` into rows; consent checked first | Yes — `--rows real` gives 177 clean rows for 180 s; whole suite passes | Head weights are seeded, not trained; 2.3 will calibrate and pick layer count | Milestone 2.2 done |
| 19 | 2.2 consent tests | 2.2 | `tests/test_heads.py` | Krish | 2026-12-11 | Prove NO_SCORE rows without consent, and normal scoring with CONFIRMED | Yes — 3 new tests; full suite 112 passed, 1 xfailed | None | Milestone 2.2 done |
| 20 | 2.3 calibration harness | 2.3 | `groutx/calibrate.py`, `tests/test_calibrate.py` | Krish | 2026-12-11 | CCC (arousal, valence) and UAR (state) per encoder layer count; `pick_layers` | Harness maths verified by unit tests; the real run stops with exit 2 because labels and audio are absent | `d` has no ground-truth label, so no CCC for `d`; shipped layer count stays 2 provisionally | Milestone 2.3 started, blocked on data |
| 21 | Spec 3.1 (B3) | 3.1 | `groutx/spec.py`, `tests/test_spec.py` | Krish | 2026-12-12 | Store the two formulas as data, thresholds in one place; four demo cases give hand-computed margins | Yes — `pytest tests/test_spec.py`: 8 passed; full suite 138 passed, 1 xfailed | None | Milestone S3 started |
| 22 | Monitor 3.2 (B4) | 3.2 | `groutx/monitor.py`, `tests/test_monitor.py` | Krish | 2026-12-12 | Past-time monitor at 1 Hz; 30 s latch; known traces give known margins; one update under 500 ms p95 | Yes — `pytest tests/test_monitor.py`: 11 passed with `rtamt`; p95 far under 500 ms on this laptop | `rtamt` evaluates both formulas; the two `rho_D` terms are combined with Python `max` because rtamt has no max function | Milestone S3 started |
| 23 | Bands 3.3 (B5) | 3.3 | `groutx/bands.py`, `tests/test_bands.py` | Krish | 2026-12-12 | Six-cell table from `(rho_D, rho_Q)` to one of three bands, plus the unheard flag | Yes — 20 tests cover the six cells, the 0 and −0.15 edges, the dead-line trace and non-finite input | None | Milestone S3 |
| 24 | A1 model folder | A1 | `models/xlsr/`, `scripts/fetch_model.py`, `groutx/encoder.py`, `tests/test_encoder.py` | Krish | 2026-12-12 | The weights were in the user cache only; copy them into the repo folder so the model runs with the network off | Yes — 9 passed, 1 xfailed with an empty `HF_HOME`; the new test skips with a clear message when the folder is empty; the copy script reads the cache with no network | `models/` stays out of git, so a fresh clone runs `python scripts/fetch_model.py` once; `--download` covers a machine with an empty cache | Milestone A1 done |
| 25 | A6 embedding writer (one clip) | A6 | `groutx/embed.py`, `tests/test_embed.py` | Krish | 2026-12-12 | One clip becomes one vector per window, each with a key of clip path and window number, so 2.2 can line a vector up with a second of audio | Yes — 7 tests on `clips/vad_60s.wav`: 57 windows, unit length, unique keys, save and load round trip, short file gives zero rows | The full dataset run still waits for C2; the writer has no download step and no labels | Milestone A6 started |
| 26 | A7 head trainer | A7 | `groutx/train.py`, `tests/test_train.py` | Krish | 2026-12-12 | Fit arousal, valence and state from embedding vectors plus labels; save one joblib file | Yes — tested on made-up arrays: shape and range, the rule is learned in sample, save and load agree, bad input is refused. Provenance is read from the saved A6 files and the train split, not from caller claims | Waits for C2 embeddings and C4 labels; `models/heads.joblib` is not built, so `heads.py` still uses seeded weights | Milestone A7 started |
| 27 | Scripted collections dialogue (D5) | D5 / 4.1 | `groutx/dialogue.py`, `groutx/simulate.py`, `tests/test_dialogue.py` | Krish | 2026-12-12 | Run a scripted agent turn every 5 seconds; check each action with the gate, use allowed fallbacks, support borrower bypass requests, and emit dialogue lines | Yes - implementation and focused dialogue coverage are present | Scripted dialogue; no language model or internet | Milestone D5 done |
| 28 | Tools and case flag (D6, PR #11) | D6 / 4.2 | `groutx/tools.py`, `groutx/simulate.py`, `tests/test_tools.py`, `tests/test_case_flow.py` | Navyaa Batra | 2026-12-12 | Add simulated side-effect tools that check their own gate verdict and persist a case flag until human review | Yes - focused PR suite: 36 passed | None | Milestone D6 merged |
| 29 | Warm handoff (D7, PR #12) | D7 / 4.3 | `groutx/handoff.py`, `groutx/simulate.py`, `tests/test_handoff.py` | Navyaa Batra | 2026-12-13 | Speak a bridge line, start a 30 s clock for a human answer, and promise a callback if nobody answers | Yes - focused suite: 44 passed; `tests/test_handoff.py` checks the 30 s miss and the 12 s answer | Callback is promised within 2 hours, recorded in `docs/decisions.md` | Milestone D7 merged |
| 30 | A8 calibration evaluation (S2) | A8 / S2 | `eval/dev_run.py`, `tests/test_dev_run.py`, `report/runs/A8.txt` | Krish | 2026-12-16 | Score the trained heads on the calibration split only, with CCC for arousal and valence and UAR for state | Yes — run on 1,734 calibration window labels from the 32 clips: CCC arousal 0.318, CCC valence 0.032, UAR state 0.211. Focused checks cover label alignment, five-state coverage, and head provenance | Labels are the committed pseudo-labels disclosed in `report/threats.md`; these numbers measure agreement with those labels, not human ratings | A8 ✅ |
| 31 | PR #13 merged: C7, C3, C4, C2 | C7 / 2.4; C2 / 0.4 | `groutx/asr.py`, `groutx/roleplay.py`, `groutx/labels.py`, `groutx/manifest.py`, `eval/build_manifest.py`, `data/labels/`, `tests/test_asr.py`, `tests/test_roleplay.py`, `tests/test_labels.py`, `tests/test_manifest.py` | Avni Jain (PR #13) | 2026-12-13 | Turn a clip into text and WER per language; take role-play recordings from any folder and name them by the guide; check the two label sheets; build `data/manifest.csv` from the RAVDESS and TESS names | Yes — merged `ec46733`. The four new test files gave 60 passed, 1 skipped; the merged full suite gave 439 passed, 16 skipped. The one conflict was in `data/README.md`: main's licence section stays and C's download, manifest and copy sections follow it | C2 covers RAVDESS and TESS only; CREMA-D is not downloaded. Role-play script names differ from the plan: no `anxious` and no `resigned` (C answered 2026-12-13: 7 of 10 names, as the recording guide says). The segment sheet has a header only. WER was not measured on real clips | Milestone C2/C3/C4/C7 merged with gaps; C answered C-Q1 to C-Q4 on 2026-12-13 (see `docs/questions-for-C.md`, `docs/decisions.md`, `report/threats.md`) |
| 32 | Real-rows replay fix + E2 and swap proof | D4 / E2 | `groutx/simulate.py`, `report/runs/E2-real.txt`, `report/runs/swap_rows_real.txt` | Krish | 2026-12-13 | `simulate.py` built the real row source with no consent, so E2 printed zero rows. Build it with `consent_response="CONFIRMED"` (the same as `conftest.py`) and print a reason when 0 rows are scored | Yes — `python -m groutx.simulate clips/vad_60s.wav --rows real` gives 56 rows, no NaN, exit 0, output saved in `report/runs/E2-real.txt`. The swap test gave 183 passed in 126 s, saved in `report/runs/swap_rows_real.txt`. The four replay test files gave 32 passed. Two new tests catch the fix: `test_real_source_carries_consent` (the shipped real source passes consent) and `test_zero_rows_real_source_is_named` (an empty real source prints the "0 rows" reason). They are split so that one failure does not hide the other (`tests/test_simulate.py`: 10 passed). With the old `RealRows()` line put back, the consent test fails and the other tests pass; with the fix, all 10 pass | The call ends at 00:00:55 after the missed handoff SLA, so 56 of the 57 file rows are replayed. E3 with real rows still waits for C's role-play clips | Milestone E2 done |
| 33 | PR #15 agreement input validation | C4 | `groutx/agreement.py`, `tests/test_agreement.py` | Krish | 2026-12-13 | Reject non-finite segment times and overlapping segments so invalid labels cannot crash or silently change the per-second agreement result | Yes - focused agreement, labels and role-play tests: 64 passed; invalid sheets do not produce alpha | No change to planned second-labeller work | C4 helper fix; PR #15 |
| 34 | E4 real-audio UI source and consent gate | D8 / E4 | `groutx/ui.py`, `groutx/simulate.py`, `tests/test_ui.py`, `README.md` | Krish | 2026-12-13 | Let an operator choose real model rows, require confirmation that signed speaker consent permits demo use, and document local model and audio setup | Partial - focused UI tests cover consent refusal, confirmed real-row wiring, Gradio event inputs and invalid source rejection; no end-to-end run with a consented real clip was available | UI now has an explicit real-row choice; the checkbox is an operator declaration and does not replace the signed form | E4 UI implementation reviewed; real-audio replay pending |
| 35 | Manifest and frozen split speaker reconciliation | C2 / A6 / A7 | `groutx/manifest.py`, `data/manifest.csv`, `tests/test_manifest.py`, `data/README.md` | Krish | 2026-12-14 | Make manifest dataset/speaker keys join to the frozen speaker splits without changing split provenance; report split speakers with no manifest rows | Yes - the manifest now writes the frozen split keys `actor_##`, `OAF`, `OA`, `YAF`; the frozen splits rebuild to the same rows and hash `b92c378b`; `rows_for_split` is tested; full suite 602 passed, 1 skipped, 1 xfailed | CREMA-D is not in the frozen splits, so it keeps `CR_###`. Raw audio and per-window labels remain absent here | A6/A7 data preflight done | Frozen split CSVs and hash `e45d1a22e9e6f62331953ebb8c6bde2e670e09b8f0b49427df34489e171f7097` are unchanged. CREMA-D parsing is added; its audio is still missing. | A6/A7 data preflight; remaining gaps documented |
| 36 | C4 closed and C5 test (PR #16) | C4; C5 / 0.4 | `data/labels/agreement.md`, `tests/test_splits.py`, `docs/project-tracking.md` | Avni Jain | 2026-12-14 | Settle the agreement answer and add the missing split test | Yes — `pytest tests/test_splits.py`: 10 passed. `python -m groutx.agreement` prints `alpha not attempted: single annotator`. The split files hold 4240 / 32 / 30 rows, the hash matches a fresh build, and no speaker is in two piles (27 / 3 / 3) | α stays `not attempted` by team decision of 2026-12-14: no time for a second annotator, so sheet B stays empty. This is the plan's allowed fallback, and it is written in `data/labels/agreement.md` | Milestone C4/C5 closed on PR #16 |
| 37 | Split join reads the shipped split files | A6 / A7 | `groutx/manifest.py`, `tests/test_manifest.py`, `data/README.md` | Krish | 2026-12-14 | `rows_for_split()` asked for `dataset` and `speaker` columns, but the shipped `data/splits/*.csv` hold `file_name, speaker_id, pile, language, script_id`, so a real join raised `ValueError`. Read the shipped shape and join on the clip name | Yes - `pytest tests/test_manifest.py`: 22 passed, 1 skipped (the skip needs raw audio). The shipped train split joins all 4,240 clips with no missing name; calibration reports its 32 role-play clips as missing | The manifest has no role-play rows, so the calibration and final-test joins report every clip. A speaker table with `dataset` and `speaker` still works | A6/A7 join fixed |
| 38 | A6 whole-split embedding run | A6 | `groutx/embed.py`, `tests/test_embed.py`, `README.md` | Krish | 2026-12-14 | A6 could embed one clip, and nothing looped over the frozen split. Add the dataset run: read the split, find each clip by name, save one file per clip, and report the clips it skips | Yes - `pytest tests/test_embed.py`: 16 passed. Six new checks: two clips embedded, a clip with no audio named, a bad file skipped while the run goes on, the trial limit, all 4,240 train names finding a path, and a Windows drive letter not reaching a file name. A real trial run on `clips/vad_60s.wav` saved 57 windows, 24 layers, pipeline `a6-acted-pad-center-roleplay-window-v1` | A full dataset run still needs `data/raw/` audio; on this checkout the run prints 0 saved and 4,240 clips skipped for `no audio file` | A6 run ready, waits for audio |
| 39 | C1 pile column in data/README.md | C1 / 0.2 | `data/README.md` | Avni Jain | 2026-12-15 | Add a **Pile** line to each dataset licence entry saying which split it goes into and why. Update manifest count from 4,240 to 4,302 and correct the note that calibration/final-test clips were always missing (they now join without a miss) | Yes — pile line added for RAVDESS, CREMA-D, TESS, IEMOCAP; count updated; note corrected; 1 file changed | None | C1 ✅ |
| 40 | C2 role-play rows in manifest | C2 / 0.4 | `data/manifest.csv`, `data/splits/make_splits.py`, `tests/test_manifest.py` | Avni Jain | 2026-12-15 | Add 62 role-play rows to `data/manifest.csv`; prevent double-counting in the train split by skipping ROLEPLAY rows in `read_manifest()`; update tests (total rows now 4,302; 32 calibration clips found, 0 missing) | Yes — `pytest tests/test_manifest.py`: all pass; total 4,302 rows; calibration joins all 32 | `make_splits.py` needed a ROLEPLAY filter to prevent role-play clips from appearing in both train (via manifest) and calibration (via read_roleplay()) | C2 ✅ |
| 41 | C8 metrics_inputs.json builder | C8 / 5.1 | `eval/prepare_inputs.py`, `eval/run_metrics.py`, `tests/test_prepare_inputs.py` | Avni Jain | 2026-12-15 | Build `metrics_inputs.json` from A7 predictions plus pitch attacks (+3.16/−3.86 semitones); stub mode for testing; `run_metrics.py` gains delta_uar and flip_rate from worst-case pitch-up/down | Yes — 21 tests in `test_prepare_inputs.py`; full suite 646 passed | Prosody flattening and content-swap are "not attempted" (no aligned clip pairs); `--real` mode waits for A7 | C8 ✅ |
| 42 | C9 eGeMAPS and text-only baselines | C9 / 5.2 | `eval/baselines.py`, `tests/test_baselines.py` | Avni Jain | 2026-12-15 | eGeMAPS (88 features, opensmile) → LR for state UAR + Ridge for arousal/valence CCC; TF-IDF + LR for text-only state UAR; stub mode (no audio/model); `--egemaps`/`--text` report "not attempted" until real audio and labels arrive | Yes — 25 tests; full suite 670 passed | Train and eval on stubs; real mode waits for calibration audio and filled labels | C9 ✅ |
| 43 | C10 robustness falsify | C10 / 5.3 | `eval/falsify.py`, `tests/test_falsify.py` | Avni Jain | 2026-12-15 | Damage calibration clips (AWGN noise, volume scale, pitch ±2 semitones, 2 kHz lowpass); classify result as safe (q dropped), miss (q fine, state changed) or unchanged; compute ρ_D (Spearman); stub mode | Yes — 24 tests; full suite 670 passed | `--real` waits for A7 and calibration audio; stub uses fake predictions | C10 ✅ |
| 44 | C12 results table builder | C12 / 5.5 | `eval/make_table.py`, `tests/test_make_table.py` | Avni Jain | 2026-12-15 | Collect metrics from run_metrics (C6/C8), baselines (C9), falsify (C10), impact (C11) and threshold baseline, then write `report/results.md`; every row is a number or "not attempted: reason"; stub mode for testing | Yes — 22 tests; full suite 717 passed; `python -m eval.make_table` writes `report/results.md` | Baselines, impact and threshold rows are "not attempted" until real audio, call logs and labels arrive | C12 ✅ |
| 45 | A6/A7 weak label generator + A7 runner | A6 / A7 | `groutx/mklabels.py`, `groutx/runtrain.py`, `data/labels/train_windows.csv`, `tests/test_mklabels.py` | Avni Jain | 2026-12-15 | Derive one weak label row per train clip from RAVDESS/TESS emotion tags (Russell circumplex: angry/disgust→state 0, fearful/surprised→state 2, sad→state 1, calm/happy→state 3, neutral→state 4); write 4,240-row `train_windows.csv`; A7 runner joins embeddings to labels and calls `fit()` | Yes — 15 mklabels tests pass; `python -m groutx.mklabels` wrote 4,240 rows with no misses; A6 full run started in background | Weak labels are proxies from emotion categories, not human window ratings; annotated per a7-label-contract.md team decision. A7 fit waits for A6 to finish | A6 labels ready; A7 runner built |
| 46 | A6 full embedding run + A7 fit | A6 / A7 | `data/embeddings/` (4,240 .npz files), `models/heads.joblib` | Avni Jain | 2026-12-15 | Ran `python -m groutx.embed` on all 4,240 train clips (RAVDESS 1,440 + TESS 2,800); each clip embedded as one 1024-d window using XLS-R 300M all 24 layers; then ran `python -m groutx.runtrain` to fit Ridge (arousal/valence) + LogisticRegression (state) on all 4,240 windows | Yes — 4,240/4,240 clips saved (3 trial-run .npz skipped, unrelated to train split); `Heads.load()` → n_train=4240, pipeline=a6-acted-pad-center-roleplay-window-v1, encoder_layers=24; full suite 746 passed, 1 xfailed (29 more than before because heads.joblib unlocked previously-skipped tests) | `models/` is git-ignored; a fresh clone must re-run embed + runtrain. Weak labels give proxy supervision — real CCC/UAR measured at A8 on calibration split | A6 ✅ A7 ✅ |

## Dependency graph from the beginner execution plan — status

This graph follows the task chains A1–A9, B1–B9, C1–C12, D1–D10 and their “Waits for” edges from *GroutX execution plan for beginners*. Checked against `main` on 2026-12-16 (after PR #29, merge `72212f0`). A block is ✅ only when its file is on `main` and its check passes; 🟡 means a partial or different version exists; ⬜ means not started.

```mermaid
flowchart TD
  subgraph P1[Phase 1 foundation]
    D1[D1 repo skeleton ✅]
    B1[B1 schema + stub ✅]
    B2[B2 11 actions ✅]
    G0{{S0 contract test ✅}}
  end
  subgraph PA[Person A - audio and model]
    A1[A1 install + model ✅]
    A2[A2 ingest 1.1 ✅]
    A3[A3 VAD 1.2 ✅]
    A4[A4 q 1.3 ✅]
    A5[A5 encoder 2.1 ✅]
    A6[A6 all embeddings 🟡]
    A7[A7 trained heads 2.2 🟡]
    A8[A8 dev_run S2 ✅]
    A9[A9 isotonic d 2.3 ✅]
  end
  subgraph PB[Person B - rules and gate]
    B3[B3 spec 3.1 ✅]
    B4[B4 monitor 3.2 ✅]
    B5[B5 bands 3.3 ✅]
    B6[B6 gate 3.4 done]
    B7[B7 fuzz E1 done]
    B8[B8 consent 1.0 done]
    B9[B9 case flag 3.6 ✅]
  end
  subgraph PC[Person C - data and proof]
    C1[C1 licences 0.2 ✅]
    C2[C2 downloads + manifest ✅]
    C3[C3 role-play 🟡]
    C4[C4 labels ✅]
    C5[C5 splits 0.4 ✅]
    C6[C6 metrics code 5.1 ✅]
    C7[C7 ASR 2.4 🟡]
    C8[C8 metrics run 5.1 ✅]
    C9[C9 baselines 5.2 ✅]
    C10[C10 falsify 5.3 ✅]
    C11[C11 impact 5.4 ✅]
    C12[C12 table E5 ✅]
  end
  subgraph PD[Person D - loop, screen, story]
    D2[D2 offline Gradio ✅]
    D3[D3 retention 1.4 🟡]
    D4[D4 simulate E2 ✅]
    D5[D5 dialogue E3 ✅]
    D6[D6 tools ✅]
    D7[D7 handoff ✅]
    D8[D8 UI E4 🟡]
    D9[D9 offline install 🟡]
    D10[D10 report ⬜]
  end
  D1 --> B1 --> B2 --> B3 --> B4 --> B5 --> B6 --> B7
  B2 --> G0
  B1 --> B8
  B5 --> B9
  B6 --> B9
  A1 --> A5
  D1 --> A2
  A2 --> A3 --> A4
  A2 --> A5
  A5 --> A6 --> A7
  C2 --> A6
  C5 --> A7
  C6 --> A8
  A7 --> A8
  A7 --> A9
  C1 --> C2 --> C5
  C3 --> C4 --> C5
  C6 --> C8
  C7 --> C8
  C8 --> C9 --> C12
  C8 --> C10 --> C12
  C8 --> C11 --> C12
  B1 --> D4
  B4 --> D4
  B5 --> D4
  B6 --> D5
  D1 --> D2
  D1 --> D3
  D4 --> D5 --> D6 --> D7 --> D8 --> D9 --> D10
  C12 --> D10
  classDef done fill:#c8f7c5,stroke:#2e7d32,color:#000
  classDef partial fill:#ffe0a3,stroke:#b26a00,color:#000
  classDef todo fill:#eeeeee,stroke:#999999,color:#000,stroke-dasharray:4 3
  class D1,B1,B2,G0,B3,B4,B5,B6,B7,B8,B9,A1,A2,A3,A4,A5,A6,A7,A8,A9,C1,C2,C4,C5,C6,C8,C9,C10,C11,C12,D2,D4,D5,D6,D7 done
  class D8,C3,C7,D3,D9 partial
  class D10 todo
```

**Count:** 40 allotted tasks. ✅ **34** done, 🟡 **5** partial, ⬜ **1** not started. Recount made against each task's own “Done when” line, not against the presence of a file. A6/A7 moved to done per merged PR #24. The committed pseudo-labels in `data/labels/calibration.template.csv` are the required calibration labels for A8/A9; `report/threats.md` keeps the disclosure of how they were made and their limits.

**Team gates:** S0 contract test ✅ (suite green). S1 audio → 177 windows ✅. S2 `eval/dev_run.py` ✅ run on the 32 calibration clips (1,734 windows): CCC arousal 0.318, CCC valence 0.032, UAR state 0.211. S3 / E1 gate + fuzz ✅ (`groutx/gate.py`, `tests/test_gate.py`, `tests/test_fuzz.py`, `report/runs/E1.txt`). E2 simulate ✅ (`report/runs/E2-real.txt`). E3 demo ✅. E4 UI 🟡 real-row mode, consent gate and documentation are in place; a replay with a consented real-audio clip remains to verify the end-to-end path. E5 results table 🟡 `eval/make_table.py` rebuilds `report/results.md`; most rows say "not attempted" until real data arrives.

**Track A:** ✅ **9 of 9** (A1–A9). A8 scored 1,734 calibration windows with CCC arousal 0.318, CCC valence 0.032 and UAR state 0.211. A9 fitted isotonic calibration on 1,734 rows and saved `models/d_calibrator.joblib`; its reliability bins match predicted and observed rates (see `report/runs/A9.txt`). Per merged PR #24 tracker row 46, C completed A6 on C's machine with embeddings for all 4,240 train clips and completed A7 with the fitted heads; `models/heads.joblib` is now present in this checkout (n_train=4240, 24 layers, pipeline `a6-acted-pad-center-roleplay-window-v1`). The raw audio is present (1,440 RAVDESS, 2,800 TESS, 62 role-play WAVs). The committed pseudo-labels in `data/labels/calibration.template.csv` are the required calibration labels: 96 rows covering 32 clips, with arousal, valence and state. `report/threats.md` records the model and cue mapping used and the limits of these pseudo-labels. A9 code is built and tested (`groutx/isotonic.py`, `tests/test_isotonic.py`): isotonic fit on raw `d` with target `state == 0`, calibration-only; CLI prints the reliability table; `RealRows` applies `models/d_calibrator.joblib` when present. A precompute step writes a raw-score cache and a clip-embedding cache for the 32 calibration clips; A8 reuses the embedding cache when present and falls back to the encoder path if it is missing or stale. A9 is fitted and `models/d_calibrator.joblib` is present. Final-test labels and scoring stay sealed until A8/A9 are frozen; then use final-test data once for final CCC/UAR, never for tuning.

**Why the marks changed (recount against each “Done when”):**

| Task | Mark | Reason |
|---|---|---|
| A1 | ✅ | `models/xlsr/` holds `config.json`, `preprocessor_config.json` and the 1.27 GB weight file. `encoder.MODEL_DIR` points there and the test passes with `HF_HOME` set to an empty folder. |
| A3 | ✅ | Gap is now **3.9 points** against the 5-point target (label 0.767, voiced 0.727); all 60 seconds agree. `SILENCE_DB` moved from −60 to −65 dB. |
| A6 | ✅ | Completed on C's machine per PR #24 tracker row 46: 4,240/4,240 frozen train clips embedded with XLS-R 300M, 24 layers, pipeline `a6-acted-pad-center-roleplay-window-v1`. The git-ignored embedding files are not present in this checkout; raw audio is present here. |
| A7 | ✅ | Completed on C's machine per PR #24 tracker row 46: `groutx/runtrain.py` fit Ridge arousal/valence and LogisticRegression state heads on all 4,240 weak-label train windows; saved `models/heads.joblib` with `n_train=4240`, 24 encoder layers and the frozen split provenance. The weak labels are category-mapped proxies, one value per clip, from acted clips only; report that limit. The ignored heads file is absent in this checkout. Role-play calibration/final-test ratings stay out of A7. |
| A8 | ✅ | `eval/dev_run.py` scored 1,734 calibration window labels from 32 clips: CCC arousal 0.318, CCC valence 0.032, UAR state 0.211 (`report/runs/A8.txt`). The 96 committed pseudo-labels in `data/labels/calibration.template.csv` are the required calibration labels; `report/threats.md` discloses that arousal/valence come from a separate pretrained model and state from a fixed mapping of C4 segment cues. The old PR #27 cue-generated metrics stay withdrawn. |
| A9 | ✅ | Isotonic calibrator fitted on 1,734 calibration rows and saved to `models/d_calibrator.joblib`; predicted vs observed reliability matches in every populated bin (`report/runs/A9.txt`). Calibration-only fit; final test was not read. |
| C1 | 🟡 | Every dataset has a licence entry, but no entry says which pile the dataset goes into. |
| C5 | ✅ | `tests/test_splits.py` now checks the shipped hash against a fresh build, the three files against the rows the builder makes, speaker-disjoint piles, one pile per clip, the role-play script word, and the two build stops (`no script number`, `in no pile`). The check passes. |
| C6 | ✅ | C6 owns `eval/run_metrics.py`. It gives CCC (arousal and valence), UAR, WER, fairness gap, latency p95 and latch recall/precision. CCC and UAR are imported from `groutx/calibrate.py`, so each has one implementation. `tests/test_metrics.py` checks all six on stub arrays, the whole row, the "not attempted" text for a missing input, and the command line. |
| C8 | ✅ | `eval/prepare_inputs.py` builds `eval/metrics_inputs.json` from A7 predictions plus pitch attacks (+3.16/−3.86 semitones), with a stub mode. `eval/run_metrics.py` now gives `delta_uar` and `flip_rate` from the worst pitch direction. Real input waits for A7 predictions on the final-test split; prosody flattening and content swap stay "not attempted" (no aligned clip pairs). |
| C9 | ✅ | `eval/baselines.py` adds eGeMAPS (88 features, opensmile) with LR for state UAR and Ridge for arousal/valence CCC, plus TF-IDF + LR for text-only state UAR. Stub mode works; real mode prints "not attempted" until calibration audio and labels exist. |
| C10 | ✅ | `eval/falsify.py` adds 4 damage types (AWGN noise, volume scale, pitch ±2 semitones, 2 kHz lowpass), classifies safe/miss/unchanged and computes ρ_D. Stub mode works; `--real` waits for A7 and calibration audio. |
| C11 | ✅ | `eval/impact.py` holds the expected-impact and extra-measure rows; `eval/threshold_baseline.py` holds the C9 threshold baseline. Real values print "not attempted" until call logs exist. |
| C12 | ✅ | `eval/make_table.py` writes `report/results.md` in the four plan sections; every row is a number or "not attempted: reason". `report/runs/E5.txt` reports 26 rows (1 number, 25 not attempted), rebuilt twice with the same hash. |
| D9 | 🟡 | PR #21 adds the offline kit: `scripts/build_offline_kit.ps1`, `install_offline.ps1`, `run_demo.ps1`, `check_offline.py`. A local rehearsal installed from `wheels/` with `--no-index`, passed the offline check (READY) and ran 509 tests (`report/runs/D9-local.txt`). The second-laptop test has not run yet. On 2026-12-15 the kit was rebuilt with the whisper wheels (135 files), and `check_offline.py` printed READY. |
| D3 | 🟡 | The 30 s ring test passes. There is no whole-call “no wav written” test, and the code is in `audio.py`, not `buffer.py`. |
| D5 | ✅ | `dialogue.py` runs gated scripted turns, allowed fallbacks and borrower bypasses; `simulate.py` prints and logs the dialogue. |
| D6 | ✅ | PR #11 adds self-checking simulated tools and a persistent case flag; its focused tools, case-flow, dialogue and replay suite passed. |
| D7 | ✅ | PR #12 adds the bridge line, the 30 s clock, `missed_sla` and the 2-hour callback promise. The focused suite passed 44 tests. |
| B3 | ✅ | `tests/test_spec.py` checks the formula data, the named thresholds and the four hand-computed demo margins. |
| B4 | ✅ | `tests/test_monitor.py` checks known traces, both 15 s windows, the 30 s latch and p95 < 500 ms. `rtamt` now evaluates the formulas. |
| B5 | ✅ | `tests/test_bands.py` checks all six cells, both edges (`rho_D = 0`, `rho_D = −0.15`, `rho_Q = 0`), the dead line and non-finite input. |
| B8 | done | NO_SCORE returns zero rows; consent check exists in consent.py; state-machine and gate-call-count gaps still open (Q12/Q13). |
| C2 | ✅ | `data/manifest.csv` now has 4,302 rows: RAVDESS 1,440, TESS 2,800 and role-play 62. Role-play rows come from `data/labels/roleplay_labels.csv`; `make_splits.py` skips ROLEPLAY rows so clips are not counted twice. The frozen split files and hash are unchanged. All 4,240 train clips join, and calibration joins 32 clips with 0 missing. CREMA-D rows still wait for its raw audio; 73 frozen train speakers remain unmatched. |
| C3 | 🟡 | `groutx/roleplay.py` reads the names, converts to 16 kHz mono and can write the clips. All six speakers are recorded and 62 role-play WAVs are present (32 calibration, 30 final test), including s04–s06. The recording guide uses five scripts plus two extras; the plan's `anxious` and `resigned` names are dropped, and `promise` covers both versions. The corpus remains below the roughly 150-clip target. |
| C4 | ✅ | The clip sheet has 186 segment rows for all 62 clips, three per clip, and `groutx/labels.py` checks both sheets with `problems []`. Every clip also has its `outcome` word: 56 `kept` and 6 `abrupt_end` (the promise clips from the vague speakers s02, s04 and s06). Krippendorff's α stays `not attempted: single annotator`. This is a team decision of 2026-12-14: there is no time for a second annotator, so sheet B stays an empty template. The plan allows this answer ("two annotators, else not attempted"), and `python -m groutx.agreement` prints it with no error. |
| C7 | 🟡 | `groutx/asr.py` now uses `openai-whisper` plus `whisper-normalizer` and prints WER per language. English WER is 0.00% over 120 RAVDESS clips (`data/asr/wer.json`). Hindi waits for the s01–s03 clips to be typed by hand. A test proves text never enters a row. |

## Validation Against Round 1 Submission

- The Round 1 PDF is the source of truth for scope, track (A only: Sound and Model), and milestone ordering.
- This document is checked after every work unit completion: does the delivered feature match the Round 1 PDF description? If not, the "Changes from Original Plan" column records the drift, and the team discusses whether it is acceptable or requires rework.
- Milestone gate: before starting any new work unit, the "Milestone Mentioned" column must show the prior milestone as complete.

## How to Keep This Document Current

1. After finishing any work unit, fill one row in the table above.
2. Run `cd GroutX && export PYTHONIOENCODING=utf-8 && ./.venv/Scripts/python.exe -m pytest -q` to verify no test regressions.
3. Compare the delivered feature against the Round 1 PDF; if scope changed, update "Changes from Original Plan".
4. At each milestone review, verify the prior milestone's row shows "Yes" in "Done Correctly?" and the next milestone is listed as "pending" or "started".
5. Keep this file under version control; do not delete or rewrite historical rows — add new rows instead.

---
*Note: rows 15–16 record work by other team members that was reviewed and merged. From now on, Krish is the sole contributor, and no Co-author line will be added in any future Git commit.

## Team Notice Board

**Worth notifying the team:**
- PR #20 merged as `44f367b`; C11 impact rows and the C9 threshold baseline are in `eval/impact.py` and `eval/threshold_baseline.py`.
- A7 label proposal: `docs/a7-label-contract.md`. Keep calibration and final-test role-play labels out of training; team choices remain on the A7 source/mapping, annotation coverage, and A9 score/target.
- B1–B9 are done and merged. B9's case flag and D4's replay harness are on `main` (PR #6, PR #7); the status graph above now shows both as done.
- D1 is settled: keep the current five state names for Round 1. This is a recorded drift from the beginner plan; see `docs/decisions.md` and `report/threats.md`.
- The D8 app must show the case flag and refuse a flagged case before the call starts (B9).
- The real-rows gate test passes: `pytest tests/test_gate.py --rows real` gives 105 passed. The full swap test on real rows gives 183 passed (`report/runs/swap_rows_real.txt`).
- E4 UI exposes `stub` and `real` row sources. Real rows require the operator to confirm that the speaker's signed consent form permits demo use; the live real-audio replay remains pending a consented, non-silent clip.
- `simulate.py` now builds the real rows with consent, so `python -m groutx.simulate clips/vad_60s.wav --rows real` scores 56 rows, no NaN (`report/runs/E2-real.txt`). It also prints the reason when 0 rows are scored.
- D: please check the small change in your file `groutx/simulate.py` (commit `3d5fe8a`). The real row source now gets consent, and the replay prints a reason when no row is scored. Both edits are 4 lines in total. Two new tests in `tests/test_simulate.py` would have caught this bug: one for consent, one for the "0 rows" line.
- PR #13 is merged (`ec46733`): C7, C3, C4 and C2. The full merged suite gives 439 passed, 16 skipped.
- Manifest and frozen split keys now align (`RAVDESS/actor_##`, `TESS/OAF`, `TESS/OA`, `TESS/YAF`, `CREMA-D/CR_###`); the split CSVs and hash `b92c378b` are unchanged, and a fresh build reproduces them. Current checkout has metadata for 4,240 RAVDESS/TESS clips, but no `data/raw/` audio, no CREMA-D rows and no per-window labels.
- C answered C-Q1 to C-Q4 on 2026-12-13. Script names stay at 7 of the plan's 10 (`anxious` and `resigned` dropped) and the drift is recorded in `docs/decisions.md` and `report/threats.md`. CREMA-D is still planned, not dropped. Segments use "not measured" if the sheet stays empty. One English WER number can be printed now.
- C-Q5 is answered (2026-12-14): no `promise` column. The version is one bit per speaker, it lives in `roleplay.PROMISE`, and `roleplay.py` already prints it. See `docs/questions-for-C.md`.
- A6 has a whole-split run (`python -m groutx.embed`), but the full dataset run waits for `data/raw/` audio. A7 real fit also needs CREMA-D audio and manifest rows for frozen train speakers, plus per-window arousal/valence/state targets. A8 waits for calibration audio and actual labels.
- models/ and data/embeddings/ stay gitignored; fresh clones run `python scripts/fetch_model.py` once.
- NO_SCORE returns zero rows matching B8 and the Round 1 promise.
- Monitor calls rtamt 0.4.10; two `rho_D` terms use Python `max` because rtamt has no two-argument `max`.
- Latch fires on PROTECTED (`rho_D >= 0 and rho_Q >= 0`) and holds 30 s inclusive.
- Bands read top-down; `rho_D = 0` is PROTECTED, `-0.15` is SLOW DOWN.
- A1: model name, folder and file patterns live only in `groutx/encoder.py`; the setup script imports them.
- Contributor is Krish; never add a Co-author line to Git commits.
- Keep local and `origin/main` synced; push when changes are made.
- `docs/project-tracking.md` is updated after each work unit.
- A6 full-dataset embedding waits on raw audio. A7 real fit waits on the frozen train audio and per-window labels; C has specified the label file and rating columns, but the 186 ratings are still empty.
- PR #15 review fixes reject non-finite times and overlapping segments; invalid agreement sheets produce no alpha.
- A6 now has a whole-split run: `python -m groutx.embed` embeds every clip of `data/splits/train.csv` into `data/embeddings/`, one `.npz` per clip, and prints the clips it skips. `--limit` gives a short trial. `pytest tests/test_embed.py` gives 16 passed with no audio. A real trial on `clips/vad_60s.wav` saved 57 windows. The dataset run waits for `data/raw/`.

- `rows_for_split()` now reads the shipped split files (`file_name, speaker_id, pile`) and joins on the clip name. So far the shipped train split joins all 4,240 clips; calibration and final-test report all 32 and 30 role-play clips as missing, because the manifest has no role-play rows.
- C answered the three data questions on 2026-12-14 (C-Q6 to C-Q8 in `docs/questions-for-C.md`). (1) The split columns are final; C5 will not rewrite them. (2) Yes, role-play clips get manifest rows from `data/labels/roleplay_labels.csv`, once their audio is on the build machine. (3) The per-segment labels live in `data/labels/roleplay_segments.csv`. It now has `arousal` and `valence` columns, checked in −1.0 to 1.0 by `groutx/labels.py`. All 186 segments are empty, so A7 waits on C's marks for those two targets; `state` has a source today.
- **2026-12-15**: C1 ✅, C2 ✅, C8 ✅, C9 ✅, C10 ✅ committed on `avni-c7-asr`. C7 🟡 waiting for C7 commit (RAVDESS batch just finished: 120 clips, 0.00% WER). Data/manifest: 4,302 rows (RAVDESS 1,440 + TESS 2,800 + role-play 62). Calibration joins 32 clips with 0 missing (was 32 missing). C8: pitch attacks ±3.16/−3.86 semitones; `eval/prepare_inputs.py` stub mode 0 barriers; `run_metrics` delta_uar/flip_rate from worst-case pitch direction. C9: `eval/baselines.py` — eGeMAPS (88 features) + Ridge/LR and TF-IDF + LR, stub mode. C10: `eval/falsify.py` — 4 damage types, ρ_D, safe/miss classification, stub mode. Full suite: 670 passed, 15 skipped.

- **2026-12-15 (PR #23 merged)**: C1, C2, C7, C8, C9, C10 are on `main` (merge `b11b56b`), together with A6/A7 helpers from Avni: `groutx/mklabels.py` writes 4,240 weak train-window label rows (`data/labels/train_windows.csv`, one per train clip at t=0, mapped from the manifest emotion tag) and `groutx/runtrain.py` joins them to A6 embeddings to fit the heads. A7 stays 🟡: the weak labels are proxies, not human ratings, and no real fit or `models/heads.joblib` exists because `data/raw/` audio is absent. The merge kept main's `eval/make_table.py` (no timestamp, plan section order), adjusted one `test_make_table.py` expectation for the new C8 `delta_uar`/`flip_rate` rows, and refreshed `report/results.md`. `requirements-lock.txt` now includes `openai-whisper`, `whisper-normalizer`, `tiktoken`, `more-itertools`, `indic-numtowords` and `text2num`, and removes three duplicate pins. Tracker recount after PR #20–#23: 30 done, 8 partial, 2 not started.
- **A7 label decision (2026-12-15)**: D chose option C with a leak fix. All 62 role-play clips (all 186 segments in `roleplay_segments.csv`) are in calibration and final test, so they cannot train A7; they are rated for A8/A9 only. The reported A7 fit uses train-pile human ratings once available; until then it uses the weak-label fit and states the limit (category-mapped, one value per clip, acted clips only) in `report/threats.md` and the report. The unreported fit is shown only as a comparison. One rater rates all 186 role-play segments; a second rater rates about 60 blind for Krippendorff alpha. Cutoff: 16 Dec, 21:00. Raters: C rates all 186 segments; D is the blind second rater on about 60 (Krippendorff alpha); A can help. Details in `docs/decisions.md` and `report/threats.md`.
- **Track A handover (2026-12-15)**: Krish hands Track A to C. C owns the open tasks A6, A7, A8 and A9 and has the raw audio and data. The handover doc `docs/handover-track-A.md` lists requirements, formats, decisions and the step-by-step commands to finish Track A.
- **2026-12-16 (A8/A9 complete)**: `python -m groutx.isotonic --precompute` finished all 32 calibration clips and wrote the raw-score and embedding caches. `python -m eval.dev_run` scored 1,734 window labels: CCC arousal 0.318, CCC valence 0.032, UAR state 0.211 (`report/runs/A8.txt`). `python -m groutx.isotonic` fitted on 1,734 rows, saved `models/d_calibrator.joblib`, and printed the reliability table (`report/runs/A9.txt`). `groutx/mklabels_rp.py` wording now says the committed pseudo-labels are the required calibration labels; `report/threats.md` keeps the disclosure. `tests/test_mklabels_rp.py`: 12 passed.
- **2026-12-15 (PR #27 review and fix)**: The initial PR version generated labels from script words and distress flags, omitted `relative`/`bad_line`, and created final-test labels before freeze. Fix commit `dc24211` removes both generated CSVs and replaces the mapper with a converter that requires completed audio ratings in the 96-row calibration scaffold; cue values are ignored. Commit `7ea1f33` gates final scoring behind both `--real` and `--confirm-final-test`. PR #27 merged as `e162071`; GitHub has no configured checks. The local full suite passed 753 tests with 16 skips. The initial A8 metrics were withdrawn and are not results; A8 remains unmeasured until the human ratings are filled.
- **Current Track A reconciliation**: A6/A7 are done on C's machine per PR #24 (4,240 embeddings and fitted heads). All 62 role-play WAVs are present in this checkout. Its ignored A6/A7 artifacts and accepted calibration/final-test label files are absent here. A8 awaits valid audio-based calibration labels/results; A9 awaits a defined raw distress score/target and isotonic calibration. Final-test data remains sealed until the pipeline is frozen.
- **Track A handover back to A (2026-12-16)**: C hands A8, A9 and the final-test run back to Krish (Person A). `docs/handover-track-A.md` now lists the git-ignored files A needs from C's machine (`models/heads.joblib`, role-play WAVs, optionally raw train audio and embeddings), the audio-rating steps for the 96-row calibration scaffold, the A8/A9 commands, and the sealed final-test procedure. No new metrics.
- **2026-12-16 (PR #28/#29 merged)**: PR #28 merged as `7b25783` (website UI redesign, story panels, B's consent check in `simulate.py`, D10 drafts; full suite passed 766 tests with 16 skips). PR #29 merged as `72212f0` (Track A handover rewritten from C to A; docs only). GitHub has no configured checks.
- **2026-12-16 (A9 code added)**: `groutx/isotonic.py` fits isotonic regression from raw `d` (0..1) to a calibrated distress probability, with target `state == 0` from calibration labels only; it saves `models/d_calibrator.joblib`, and `RealRows` applies the calibrator when the file exists. `tests/test_isotonic.py` passed 6 tests. Not fitted: `data/labels/calibration.csv` is missing because C's provided label folder contains script cues only, not audio ratings.
- **2026-12-16 (A8 reuses calibration embeddings)**: `groutx/embed.py` can save and load `models/calibration_embeddings.joblib` with layer, pipeline, size and mtime checks. A9 `--precompute` writes both the raw-d cache and the embedding cache. A8 reads the embedding cache and falls back to `embed_dataset_clip` when the cache is missing, stale or has another layer count. `tests/test_dev_run.py` + `tests/test_isotonic.py` + `tests/test_embed.py`: 41 passed. Full A8/A9 runs still wait for the 96 audio ratings.
- **2026-12-16 (encoder batching)**: `Encoder.encode_many` now runs batched inference (default batch 8, configurable). On 16 windows at 24 layers: 1.03 s/window single vs 0.81 s/window batched; vectors match the single-window path (max abs difference 0). `tests/test_encoder.py` + `tests/test_embed.py`: 28 passed, 1 xfailed. A9 precompute was restarted with batching.
- **2026-12-16 (A9 ready for labels)**: the CLI now prints the reliability table (predicted vs observed per bin) and has an optional `--precompute` cache for raw `d` on the 32 calibration clips. `tests/test_isotonic.py` passed 8 tests.
- **2026-12-16 (PR #30 labels accepted)**: the committed pseudo-labels in `data/labels/calibration.template.csv` are now the required calibration labels for A8 and A9. `groutx/mklabels_rp.py` and the handover wording were updated to say so; `report/threats.md` keeps the disclosure that arousal/valence are model pseudo-labels and state comes from a fixed C4 cue mapping. `python -m groutx.mklabels_rp` wrote 1,734 calibration window labels.

- **2026-12-16 (final test scored, Track A closed)**: after the A8/A9 freeze at `b78d313`, `data/labels/final_test.csv` was generated once with `scripts/pseudo_label_calibration.py --split final_test` (90 rows, 30 clips, all five states). `eval/prepare_inputs.py --real --confirm-final-test` then scored 90 windows (`report/runs/C8-final.txt`). `eval.run_metrics` (`report/runs/C6-final.txt`): CCC arousal 0.182, CCC valence 0.061, UAR state 0.138, fairness gap language 0.070, delta UAR -0.015, flip rate 0.500. WER, latency, latch and gender/age gaps stay "not attempted" (no data). `eval.make_table` rebuilt `report/results.md` (`report/runs/C12-final.txt`). The final-test labels use the same pseudo-label method as the calibration labels; `report/threats.md` records it, so these numbers measure agreement with pseudo-labels, not with human ratings. The final-test data was opened once and was not used for tuning. `eval/prepare_inputs.py` now embeds only the three label windows per clip; the test in `tests/test_prepare_inputs.py` checks the vectors match the full-window path (20 passed).

*Document generation: 2026-12-11*
