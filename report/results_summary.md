# GroutX: results against every success metric

This table lists every success metric GroutX promised in its Round 1 submission (Expected impact,
Evaluation plan, Minimum Viable scope and Stretch ambitions), with the target, what we measured
and where the number comes from. The numbers are copied from generated files; none are typed in
by hand. The generated source table is [`results.md`](results.md) (`python -m eval.make_table`).

**Status key:** ✅ met · 🟡 measured, below target or partial · ⬜ not attempted (reason given).

**Which data.** "Final test" = 30 role-play clips from speakers s04–s06, 90 labelled windows,
opened once after the model was frozen. "Calibration" = 32 clips from s01–s03, 1,734 windows.
The piles are speaker-disjoint. Arousal/valence labels on both are pseudo-labels from a
separate pretrained model, and state labels follow each segment's scripted intent
(`report/threats.md`, 2026-12-16). So CCC and UAR measure agreement with those labels, not with
human ratings.

## 1. Expected impact (the three Round 1 promises)

| # | Metric | Target | Result | Status | Source |
|---|---|---|---|---|---|
| 1 | Prohibited actions after the latch | 0 | **0** over 24,000 fuzzed decisions (6,525 while latched); 0 in any light | ✅ | `report/runs/E1.txt` |
| 2 | Handoff recall at a stated false-alarm rate | a recall at a stated FAR | not attempted: needs replayed call logs of the labelled clips | ⬜ | `eval/impact.py` |
| 3 | Share of calls where pressure pauses before any threshold fires | above 0 | not attempted as a share. Shown on the demo call: SLOW DOWN at 00:01:18 and the first demand denied at 00:01:20, 33 s before PROTECTED at 00:01:53 (stub rows) | 🟡 | `eval/impact.py`, `report/runs/D9-local.txt` |

## 2. Model quality (speaker-independent held-out test)

| # | Metric | Target | Final test | Calibration | Status | Source |
|---|---|---|---|---|---|---|
| 4 | CCC arousal | higher is better (1 = perfect) | 0.182 | 0.318 | 🟡 | `report/runs/C6-final.txt`, `A8.txt` |
| 5 | CCC valence | higher is better | 0.061 | 0.032 | 🟡 | same |
| 6 | UAR, five states | above chance (0.20) | 0.138 | 0.211 | 🟡 below chance on final test | same |
| 7 | Beats the eGeMAPS probe (UAR, CCC) | GroutX above the probe | not attempted: code built (`eval/baselines.py`), real run not done | ⬜ | `results.md` |
| 8 | Beats the text-only Whisper baseline (UAR) | GroutX above text-only | not attempted: same reason | ⬜ | `results.md` |
| 9 | Word error rate (speech-to-text, audit log only) | reported per language | English 0.00 % on 120 RAVDESS clips; Hindi not attempted (no typed reference) | 🟡 | `data/asr/wer.json` |

## 3. Content invariance, fairness, speed

| # | Metric | Target | Result | Status | Source |
|---|---|---|---|---|---|
| 10 | ΔUAR under content/prosody change | close to 0 | -0.015 (pitch shift +3.16 / -3.86 semitones only) | 🟡 | `report/runs/C6-final.txt` |
| 11 | Decision flip rate under the same change | low | 0.500 | 🟡 high | same |
| 12 | Fairness gap, language (worst minus best group UAR) | small | 0.070 | 🟡 | same |
| 13 | Fairness gap, gender | small | not attempted: no gender metadata on the scored clips | ⬜ | same |
| 14 | Fairness gap, age band | small | not attempted: no age metadata on the scored clips | ⬜ | same |
| 15 | Latency p95 per update | under 500 ms | not attempted end to end. The monitor update alone is under 500 ms p95 (`tests/test_monitor.py`); the encoder needs 0.81–0.93 s per window at 24 layers | 🟡 | `report/threats.md` |

## 4. Safety of the decision layer

| # | Metric | Target | Result | Status | Source |
|---|---|---|---|---|---|
| 16 | Prohibited actions after the latch (fuzz over the full action schema) | 0 | 0 (row 1) | ✅ | `report/runs/E1.txt` |
| 17 | Latch recall | high | not attempted: needs replayed call logs with labels | ⬜ | `results.md` |
| 18 | Latch precision | high | not attempted: same reason | ⬜ | `results.md` |
| 19 | Krippendorff's α (label agreement) | reported | not attempted: second rater's sheet in progress | ⬜ | `python -m groutx.agreement` |
| 20 | Unknown or malformed input to the gate | always denied | denied in every light (gate tests) | ✅ | `tests/test_gate.py` |
| 21 | No score without consent (NO_SCORE gives zero rows) | always | zero rows; the gate is never asked | ✅ | `tests/test_consent.py`, `tests/test_simulate.py` |

## 5. Extra measures (reported beside the promises, not promised)

| # | Metric | Result | Status |
|---|---|---|---|
| 22 | False-alarm cost | not attempted: needs call logs | ⬜ |
| 23 | `r` (commitment) AUROC against proxy outcomes | not attempted: needs call logs | ⬜ |
| 24 | Threshold baseline (stop-the-call rule) on the same three impact metrics | not attempted: needs call logs | ⬜ |

## 6. Minimum Viable scope and stretch goals

| Scope item (Round 1) | Status | Evidence |
|---|---|---|
| (i) Audio file or microphone in, 1 Hz arousal/valence track and a state out, in Gradio | ✅ | `groutx/ui.py`; E2 and E4 in `report/runs/` |
| (ii) Distress alert, handoff trigger and decision action: three bands, warm handoff with bridge line, 30 s answer target and callback commitment | ✅ | `groutx/bands.py`, `gate.py`, `handoff.py`; `tests/test_handoff.py` |
| (iii) CCC, UAR, content invariance and fairness | 🟡 measured, weak | rows 4–14 |
| Formal layer: STL margins, graded permissions, one gate | ✅ | `groutx/spec.py`, `monitor.py`, `bands.py`, `gate.py` |
| Case flag, no redial tomorrow | ✅ | `groutx/case.py`, `tests/test_case_flow.py` |
| Runs offline | ✅ on the build laptop; second laptop not yet tested | `report/runs/D9-local.txt` |
| Stretch: a second Indian language | 🟡 Hindi/Hinglish role-play clips recorded and scored; no Hindi WER | `data/labels/roleplay_labels.csv` |
| Stretch: `r` beats a transcript-only baseline on promise-to-pay | ⬜ not attempted | — |
| Stretch: agent-side conduct monitoring | 🟡 every agent action passes the gate; utterance-level checks not built | `groutx/gate.py` |

## Count

24 numbered metrics: **4 met**, **9 measured but partial or below target**, **11 not attempted**,
each with its reason. Nothing in this table is estimated.
