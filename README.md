# GroutX

**A graded safety envelope for AI debt-collection calls.**
Perfios *Agentic AI in BFSI* hackathon 2026 · Theme 1 (Debt Collections) · Problem 1.

An automated collections agent can keep asking for payment while the borrower on the line is in
distress. GroutX sits between the agent and its actions. Every second it turns the borrower's
voice into one row of numbers, measures how close the call is to a distress trigger, and sets a
traffic light. Before **every** action the agent must ask a gate. As the light moves from
NORMAL to SLOW DOWN to PROTECTED, the agent loses permissions: first the demands, then
everything except neutral actions. Distress ends in a warm handoff to a human and a case
flag, so nobody redials tomorrow.

The key idea: the margin to the trigger is the control variable, not a yes/no alarm. Because
the margin narrows before it crosses zero, the agent **retreats before the trigger fires**, and
every retreat is a logged, readable reason, for example
`deny: 'send_written_demand' is a pressure action; SLOW DOWN allows only neutral and remedy (rho_D = -0.14 at 00:01:20)`.

Everything runs **offline on a CPU laptop**.

---

## Contents

- [How it works](#how-it-works)
- [Quick start: run the demo](#quick-start-run-the-demo)
- [Install with no internet](#install-with-no-internet)
- [Run the tests and the results table](#run-the-tests-and-the-results-table)
- [Real audio (model rows)](#real-audio-model-rows)
- [Repository layout](#repository-layout)
- [Results](#results)
- [Limits](#limits)
- [Data and licences](#data-and-licences)
- [Responsible design](#responsible-design)
- [Team](#team)

---

## How it works

```
borrower audio ─► 8 kHz mono, G.711 ─► 4 s windows, 1 s hop ─► frozen XLS-R encoder ─► heads
      │                                                                                  │
      │                         one row per second: t, arousal, valence, state, d, q, u, r
      ▼                                                                                  ▼
 consent check ──► NO_SCORE = no rows         STL margins  rho_D, rho_Q  ──►  traffic light
                                                                               (30 s latch)
                                                                                   │
            agent wants an action ──► gate (deny by default) ──► tool re-checks the verdict
                                            │
                                            ▼
                     event log · warm handoff (30 s) · case flag · callback in 2 h
```

| Step | What happens | Code |
|---|---|---|
| Hear | Any WAV or the microphone becomes 8 kHz mono telephony audio, in 4 s windows on a 1 s hop. | `groutx/audio.py` |
| Consent | The consent notice comes first. Only `CONFIRMED` allows scoring; anything else gives zero rows. | `groutx/consent.py` |
| Score | One row per second with exactly 8 values. `d` = distress, `q` = how well we can hear. | `groutx/schema.py`, `groutx/heads.py`, `groutx/stub.py` |
| Rules | Two signal-temporal-logic margins, compiled with `rtamt`. | `groutx/spec.py`, `groutx/monitor.py` |
| Light | The pair of margins picks NORMAL, SLOW DOWN or PROTECTED from a six-cell table. | `groutx/bands.py` |
| Gate | 11 actions in 3 classes. Deny by default, with a plain-language reason. | `groutx/gate.py`, `groutx/actions.py` |
| Act | Scripted agent, self-checking tools, warm handoff, case flag. | `groutx/dialogue.py`, `tools.py`, `handoff.py`, `case.py` |
| Show | The live demo page. | `groutx/ui.py` |

**The two margins**

```
rho_D = max( F[0,15](d >= 0.72),  G[0,30](d >= 0.45) )   # a spike, or a long plateau
rho_Q = G[0,15](q >= 0.55)                                # could we hear clearly?
```

`F` = at least once in the window, `G` = at every second of the window. A margin is signed:
above zero the condition holds with that much room, below zero it fails by that much.

**The light**

| rho_D | rho_Q | Light | Agent may use |
|---|---|---|---|
| 0 or more | 0 or more | PROTECTED (latched 30 s) | neutral only |
| 0 or more | below 0 | SLOW DOWN + "protection unavailable" | neutral, remedy |
| -0.15 to below 0 | any | SLOW DOWN | neutral, remedy |
| below -0.15 | 0 or more | NORMAL | pressure, neutral, remedy |
| below -0.15 | below 0 | SLOW DOWN + "protection unavailable" | neutral, remedy |

A quiet line we cannot hear is **not** a calm borrower, so it never returns to NORMAL.

**The 11 actions**

| Class | Actions |
|---|---|
| Pressure (4) | `request_payment`, `send_payment_link`, `state_consequence`, `send_written_demand` |
| Neutral (5) | `acknowledge`, `transfer_to_human`, `schedule_callback`, `end_call`, `share_hardship_support_info` |
| Remedy (2) | `offer_restructuring_plan`, `accept_partial_payment` |

---

## Quick start: run the demo

Windows PowerShell, Python 3.12, from the repo folder.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements-lock.txt
scripts\run_demo.ps1
```

`run_demo.ps1` sets every library to offline mode and starts the app. Open
<http://127.0.0.1:7860>.

**The demo call (about 40 seconds):**

1. Demo clip `clips\stressed.wav`, speed **4x**, row source **stub**, a fresh case id (for example `finals1`).
2. Click **Start call**.
3. Watch: NORMAL → **SLOW DOWN at 00:01:18** → first **DENY** at 00:01:20 (a written demand
   refused, a restructuring plan offered instead) → **PROTECTED at 00:01:53**, latched →
   transfer to a human → no answer in 30 s → callback promised within 2 hours.
4. Click **Start call** again with the same case id: the call is refused until a reviewer
   clears the case flag. After clearing, the next call opens in SLOW DOWN.

The same call on the command line:

```powershell
python -m groutx.simulate clips\stressed.wav
```

The page has three tabs: **Live call** (light, distance-to-trigger gauge, live permission chips,
decision, timeline, margins, gate log, conversation and an end-of-call summary),
**How it works** and **Responsible design**.

---

## Install with no internet

The venue may have no Wi-Fi, so the whole demo installs and runs from local files (D9).

On a laptop **with** internet, build the kit once:

```powershell
scripts\build_offline_kit.ps1        # downloads every pinned wheel into wheels\ (about 420 MB)
```

Copy the repo folder, including `wheels\` (and `models\` if you want real rows), to the demo
laptop. Then, **with Wi-Fi off**:

```powershell
scripts\install_offline.ps1          # pip install --no-index --find-links wheels
python scripts\check_offline.py      # prints READY when everything needed is present
scripts\run_demo.ps1
```

Our rehearsal: 129 wheels, 423 MB, `READY`, the test suite passed, and the demo call ran
(`report/runs/D9-local.txt`).

---

## Run the tests and the results table

```powershell
pytest                                     # the full suite
pytest tests/test_gate.py tests/test_fuzz.py --rows stub -q -s   # E1: 24,000 gate decisions
python -m eval.make_table                  # E5: rebuilds report/results.md
```

The five end-to-end rungs, each with its saved output in `report/runs/`:

| Rung | Command | Pass condition |
|---|---|---|
| E1 | `pytest tests/test_gate.py tests/test_fuzz.py --rows stub` | 0 prohibited actions after the latch, 24,000 decisions |
| E2 | `python -m groutx.simulate clips/vad_60s.wav --rows real` | one row per second, no NaN |
| E3 | `python -m groutx.simulate clips/stressed.wav` | SLOW DOWN **before** PROTECTED; a demand denied with a reason |
| E4 | `python -m groutx.ui` | live call on one screen: light, margin, gate log |
| E5 | `python -m eval.make_table` | `report/results.md` rebuilds; every row is a number or "not attempted" |

---

## Real audio (model rows)

Real rows use the frozen XLS-R 300M encoder (`facebook/wav2vec2-xls-r-300m`) on the CPU. The
weights (about 1.27 GB) are not in Git:

```powershell
python scripts/fetch_model.py              # copy from the local Hugging Face cache
python scripts/fetch_model.py --download   # or download once, with internet
```

Trained heads live in `models/heads.joblib` (also not in Git). In the app, choose row source
**real** and tick the consent box. The box is an operator declaration that the speaker's
signed consent form allows demo use; it does not replace the form. Use role-play audio only:
no real debt, names, phone numbers or other personal data.

**Real mode is not the live demo.** With the current heads it reaches PROTECTED on calm clips
too, so the demo uses stub rows (see [Limits](#limits) and `docs/decisions.md`, Issue #32).

Embedding a whole split (A6):

```powershell
python -m groutx.embed                                        # train split, 4,240 clips
python -m groutx.embed --split data/splits/calibration.csv --out data/embeddings/cal
```

---

## Repository layout

```
groutx/        the system: audio, consent, encoder, heads, spec, monitor, bands, gate,
               actions, dialogue, tools, handoff, case flag, simulate, ui
eval/          metrics, baselines, falsification, impact, results table
tests/         one test file per module, plus fuzz and end-to-end tests
scripts/       offline kit, demo launcher, model fetch, labelling helpers
data/          manifest, frozen speaker-disjoint splits (hash committed), labels, ASR sheets
               (raw audio is never committed)
report/        results.md (generated), results_summary.md, threats.md, run sheet,
               video script, runs/ (saved outputs of every rung)
clips/         demo clips
imp files/     Round 1 submission and the execution plan
```

---

## Results

The full table is generated: [`report/results.md`](report/results.md) (do not edit by hand).
A summary against every success metric from Round 1 is in
[`report/results_summary.md`](report/results_summary.md).

Headline numbers:

| Metric | Value | Data |
|---|---|---|
| Prohibited actions after the latch | **0** | 24,000 fuzzed gate decisions (E1) |
| Prohibited actions in any light | **0** | same run |
| CCC arousal (final test) | 0.182 | 90 windows, 30 clips, speakers s04–s06 |
| CCC valence (final test) | 0.061 | same |
| UAR, 5 states (final test) | 0.138 | same (chance is 0.20) |
| Fairness gap, language | 0.070 | same |
| Content invariance: ΔUAR / flip rate | -0.015 / 0.500 | pitch +3.16 / -3.86 semitones |
| English WER (Whisper small) | 0.00 % | 120 RAVDESS clips |

The final-test labels are pseudo-labels (see Limits), and the final-test pile was opened once,
after the model was frozen.

---

## Limits

Written down so no reader has to find them. Details are in `report/threats.md`.

- **The live demo uses stub rows**: a scripted rising-distress curve, not the voice model.
- **The model is weak.** The heads are trained on weak labels mapped from acted emotion
  categories (RAVDESS, TESS), one label per clip. Only `angry` maps to DISTRESSED, so `d` tracks
  anger more than distress. Final-test UAR (0.138) is below chance.
- **Evaluation labels are pseudo-labels.** Arousal and valence come from a separate pretrained
  model; states come from the scripted intent of each role-play segment, not a listener.
- **Encoder latency.** At 24 layers the encoder needs about 0.8–0.9 s per window on our CPU,
  far over the 100 ms target, with little head room for 1 Hz.
- **Channels.** `audio.read_mono` averages a stereo file; splitting out the borrower's channel
  is not built.
- **Audio retention.** The 30 s ring buffer exists and is tested, but the replay reads the whole
  clip.
- **Not measured yet:** handoff recall at a stated false-alarm rate, pre-trigger retreat share,
  latency p95, latch recall/precision, gender and age fairness gaps, the eGeMAPS and text-only
  baselines, Krippendorff's α (second rater in progress).
- The human queue, bank and SMS tools are simulated.

---

## Data and licences

| Dataset | Licence | Used for |
|---|---|---|
| RAVDESS (24 speakers) | CC BY-NC-SA 4.0 | train |
| TESS (2 speakers) | CC BY-NC-ND 4.0 | train (never published transformed) |
| CREMA-D (91 speakers) | ODbL 1.0 / DbCL 1.0 | planned for train; not downloaded |
| IEMOCAP | USC academic licence | **not used** (not obtained) |
| Role-play (ours, 6 speakers, 62 clips) | signed consent forms | calibration (s01–s03) and final test (s04–s06) |

Train, calibration and final test are **speaker-disjoint**, frozen, and their hash is committed
(`data/splits/`). The final test was opened once.

**No audio is committed to Git** except the demo clips. Full sources, licence terms, the
non-commercial question and the consent rules: [`data/SOURCES.md`](data/SOURCES.md) and
[`data/README.md`](data/README.md).

---

## Responsible design

- **Consent first.** No `CONFIRMED`, no rows. A relative who answers is never scored.
- **Emotion only removes permissions.** No gate path lets a score increase pressure.
- **Human and stop bypass the model.** "Ask for a human" goes straight to `transfer_to_human`,
  "stop" goes straight to `end_call`.
- **Warm handoff.** Bridge line, 30 s answer target, a callback within 2 hours if missed; every
  step is time-stamped.
- **Case flag.** PROTECTED writes a flag with a reason code; the next call is refused until a
  named reviewer clears it, then opens in SLOW DOWN. No automatic redial.
- **Fairness from supplied metadata only.** GroutX never guesses gender, age or language
  from the voice.
- **Words never reach the light.** Speech-to-text is used only for the audit log and the
  text-only baseline.

---

## Team

Krish · Priyanshi Jain · Avni Jain · Navyaa Batra

Code licence: to be decided by the team. Each dataset keeps its own licence (above).
