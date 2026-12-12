# GroutX — each module explained, and every term we used

Companion to `docs/modules-diagram.md`. Written for someone who has to build, demo or defend this in December 2026 without a machine-learning background.

> **Version note.** Sections 1–7 are the v1 description, kept as written. A review against the Round 1 submission added **six** modules; they are in **§11**, and the build order is `docs/execution-plan.md`. Nothing here is dropped — §11 adds to it and corrects one table (bands, now 3.3).
>
> **Module IDs in this file now match `docs/execution-plan.md` and `docs/modules-diagram.md`:** block number, then index. 1.x hear · 2.x understand · 3.x decide · 4.x talk · 5.x prove · 6.x show. Before 10 December this file used a series one higher (2.1 ingest, 3.2 heads, 4.3 bands, 5.1 dialogue, 6.1 metrics). The old→new pairs are in `docs/discrepancy-log.md`.

Every module has the same five lines: **what it does · in and out · why we need it · how it fails · how we know it is done.**

At the bottom (§9) is the full term list: what each term means, why we use it here, and what we could have used instead and why we did not.

---

## 0. The whole thing in six sentences

1. A collections call is recorded audio. GroutX listens to the borrower's side only.
2. Every second, a model writes one row of eight columns about that second: a timestamp, how aroused the voice is, how positive it is, which of five states it is in, and four house-keeping columns about distress, audibility, uncertainty and how firm a promise sounds.
3. Two of those numbers go into a small formal rule that looks back 15 and 30 seconds and returns a signed number: how far we are from the point where the agent must stop applying pressure.
4. That distance picks one of three bands: NORMAL, SLOW DOWN, PROTECTED.
5. Before the agent says anything or calls any tool, one function checks the band. If the band does not allow it, the action does not happen, and a line is written with the reason.
6. We then measure how well steps 2–5 work, against a simple baseline, on data we never tuned on, and show it on a laptop with no internet.

---

## 1. B0 · Setup — the block that decides if our numbers count

| Module | What it does | In → out |
| --- | --- | --- |
| 0.1 repo | The skeleton in `docs/round2-plan.md` §5, committed on day one | nothing → a tree that builds |
| 0.2 licences | Reads the licence of every dataset we touch and records it in the **Data** section of `README.md` | dataset names → allowed / not allowed |
| 0.3 env lock | Pins Python, torch, numpy, gradio into a requirements file and caches model weights | environment → one command that installs |
| 0.4 frozen split | Chooses the held-out speakers *before* any tuning, hashes the list, commits the hash | dataset → a list we cannot quietly change |

**Why we need it.** The rules discount results that cannot be reproduced, and they forbid non-public data. A licence mistake or a split we tuned on destroys the 30% metrics score and the 15% rigour score at the same time.

**How it fails.** Someone tunes on the dev split, the number looks good, and the held-out result is 10 points lower on the day. Or a dataset turns out not to allow redistribution and we have to rebuild the table on Saturday.

**Done when** `pip install -r requirements.txt` works on a clean machine, and the **Data** section of `README.md` names every source with its licence and a consent note.

---

## 2. B1 · Hear — clean audio and a trust score

### 1.1 `ingest` (`groutx/audio.py`)
Takes a `.wav` file or the microphone, converts to mono, resamples to 8 kHz, applies a G.711 µ-law round trip and a 300–3400 Hz band filter, then cuts the stream into 4-second windows that move forward 1 second at a time.
**In:** file or mic → **Out:** a stream of windows, 1 per second.

**Why.** Collections calls are narrowband. A model trained on clean 16 kHz studio audio meets a phone line at the venue and the numbers move. We make the phone the default condition instead of a test we run later.

**Fails when** the file is stereo, has a different sample rate, or is clipped at the top. We reject or repair it and say so in the log.

**Done when** a 3-minute file produces exactly 1 + (180 − 4) ≈ 177 windows and the timestamps line up with the audio.

### 1.2 `vad` — voice activity detection
Marks which windows contain speech, and which part of each 4-second window does.

**Why.** Silence, hold music and the agent's own voice must not be scored as a calm or a distressed borrower. Energy-based detection is enough at this bandwidth.

**Fails when** background noise is loud enough to look like speech. We log the voiced fraction; a window under 20% voiced is passed forward as low-audibility, not as calm.

**Done when** voiced fractions on our test files match a hand-labelled 60-second clip to within a few percent.

### 1.3 `quality` (`groutx/quality.py`) — the trust score `q`
Combines signal-to-noise ratio, clipping rate and voiced fraction into one number in [0,1] per second. **This is the only place `q` is computed.** 2.2 and 3.3 read it; neither re-estimates it.

**Why.** The model can be wrong about audio it cannot hear, and the system must know that. `q` is what stops a dead line from being read as either calm or distress.

**Fails when** the line is clean but the borrower is far from the microphone: `q` is low and we lose protection we should have had. This is the false-alarm cost we report.

**Done when** `q` separates our clean role-play clips from deliberately degraded ones (8 kHz, added noise, clipping) with a clear gap.

---

## 3. B2 · Understand — eight numbers per second

### 2.1 `encoder` (`groutx/encoder.py`)
A frozen self-supervised speech model, XLS-R as primary, `indicwav2vec` for Indian English and Hindi, HuBERT as the English baseline. "Frozen" means we never change its weights; we only read its output vector for each window.

**In:** one 4-second window → **Out:** one vector of about 1024 numbers.

**Why.** Training a speech model from scratch needs thousands of hours and many GPUs. A frozen encoder gives us a strong representation of voice quality on day one, and it is legal under the rules (pretrained models are allowed). Freezing also means the 30% numbers are about *our* layer, not about a lucky fine-tune.

**Fails when** the speaker is code-mixed Indian English and the encoder was trained mostly on read English. That is why XLS-R is primary.

**Done when** one window returns a fixed-size vector in under 100 ms on CPU.

### 2.2 `heads` (`groutx/heads.py`)
Small trainable layers on top of the frozen vector. Eight columns per second, in this order:

| Column | Range | Meaning |
| --- | --- | --- |
| `t` | seconds, 1 Hz | timestamp from call start, written by 1.1 |
| arousal | −1 … +1 | how activated the voice is |
| valence | −1 … +1 | how positive it sounds |
| state | one of five | distressed, resigned, anxious, cooperative, neutral — **one column**, five values |
| `d` distress | 0 … 1 | probability this second is genuine hardship |
| `q` audibility | 0 … 1 | **read from 1.3, not recomputed** |
| `u` uncertainty | 0 … 1 | how unsure the heads are |
| `r` commitment | 0 … 1 | how credible a promise to pay sounds |

Five states are one column because the abstract says five states, not five numbers. The five per-state probabilities go in a side table, `state_probs`, keyed by `t`. A side table is allowed. A ninth column is not.

**Why.** The brief asks for emotional state, a distressed-versus-cooperative call, and a decision. These heads are the smallest set that answers all three without inventing an emotion we cannot measure at 8 kHz. That is why we use five states, not the brief's seven: distressed and resigned are indistinguishable at this bandwidth, and cooperative is folded into `r`.

**Fails when** labels are subjective: two annotators disagree, and the heart of the number is that disagreement. We report Krippendorff's α for it.

**Done when** the heads train on the dev split and produce a full eight-column table, one row per second, with no NaNs.

### 2.3 `calibrate`
Maps raw head outputs to calibrated probabilities **on the calibration set**, so that "0.72" means 72 out of 100 such seconds really are distress.

**Why.** The thresholds 0.72 and 0.45 are only meaningful if the score means the same thing on a new speaker. Calibration is the step that makes a threshold portable.

**Fails when** the new speaker is unlike the calibration speakers — the "exchangeability" assumption. We state where it breaks rather than hiding it.

**Done when** the reliability curve is close to the diagonal on the calibration set, the conformal sets have the coverage we asked for, and a test asserts that no final-test speaker appears in the training or calibration split.

### 2.4 `asr` — speech to text
Whisper or similar, used **only** for the audit log and for the text-only baseline. No transcript enters the distress path.

**Why.** Text is easier, so a judge will ask why we did not use it. The answer is in the abstract: the words "I lost my job" may never be said, and the tone still carries the state. We keep text as a comparison, not as the input.

**Fails when** code-mixed speech and names produce a poor transcript. It does not matter for the distress path, and we show it as the baseline that loses.

**Done when** WER is reported per language and the text-only baseline has a CCC and a UAR next to ours.

---

## 4. B3 · Decide — the block that is the submission

### 3.1 `spec` (`groutx/spec.py`)
The two formulas, stored as data, not as prose:

```
rho_D = max( F[0,15]( d >= 0.72 ), G[0,30]( d >= 0.45 ) )
rho_Q = G[0,15]( q >= 0.55 )
```

**Why.** A policy written as a sentence cannot be tested. Written this way it can be compiled, unit-tested and shown to a judge. It also forces us to state our thresholds in public, which is the honest thing to do.

**Fails when** someone edits a threshold inside the monitor code instead of the spec. The test suite reads the spec, so the two cannot drift.

**Done when** the four demo cases in `tonight/rho_demo.py` give the hand-computed margins.

### 3.2 `monitor` (`groutx/monitor.py`)
Evaluates the two formulas once per second over the last 15 and 30 seconds, and returns two signed numbers, plus a latch that holds for 30 seconds after a fire.

**Why.** `F` (eventually) catches a short spike of distress; `G` (always) catches a long low plateau. Both are real patterns and one operator cannot see both. The margin is signed, so we can act *before* the trigger, which is the whole novelty.

**Fails when** the window is shorter than the formula needs — at second 5 we have no 15-second history. Early margins are therefore weak, and we say so.

**Done when** known traces give known margins (unit test), and one second of processing takes under 500 ms at p95.

### 3.3 `bands` (`groutx/bands.py`)
Turns the pair `(rho_D, rho_Q)` into one of three bands:

| `rho_D` | `rho_Q` | Band | Note |
| --- | --- | --- | --- |
| `>= 0` | `>= 0` | **PROTECTED** | distress present, audio trusted |
| `>= 0` | `< 0` | **SLOW DOWN** | `protection_unavailable = true` — we may be missing it |
| `0 > rho_D >= −0.15` | `>= 0` | **SLOW DOWN** | narrowing |
| `0 > rho_D >= −0.15` | `< 0` | **SLOW DOWN** | narrowing, unheard |
| `rho_D < −0.15` | `>= 0` | **NORMAL** | clear |
| `rho_D < −0.15` | `< 0` | **SLOW DOWN** | quiet and unheard is not "calm" |

Six cells, three band names. The rows are **half-open**, so no `rho_D` matches two rows: `rho_D = 0` is PROTECTED and the middle rows stop just below it. Read the table top-down and stop at the first match. The last row is the correction: v1 returned NORMAL on a dead line with no distress seen, which is the silent-line-read-as-calm failure the two margins exist to prevent.

**Why.** Protection needs both: distress present *and* audio we can trust. Without `rho_Q`, a silent phone line reads as calm and a noisy one reads as distress. This conflation is the failure we found by testing, and it is the strongest thing we can show a judge.

**Fails when** `rho_Q` drops on a good line: band falls to SLOW DOWN, and protection is withheld for 15 seconds after the drop is gone. We report that as a false alarm.

**Done when** every cell of the six-row table above is asserted in `tests/test_bands.py`, and a dead-line trace never returns NORMAL.

### 3.4 `gate` (`groutx/gate.py`)
One function. It receives an action and the current band, and returns allow or deny with a reason string such as `deny: pressure action in SLOW DOWN, rho_D = -0.04 at 00:02:14`.

**Why.** This is the difference between a monitor and a control. A probability is not a permission; the gate is the place where the math becomes a legal act or no act. It is deny-by-default: an action runs only if the band lists it, so a bug can only block, never release.

**Fails when** the schema grows and someone forgets to classify a new action. The schema is a closed set and a test asserts every action has a class.

**Done when** 24,000 random decisions over the full schema release zero prohibited actions after a latch. The demo already reaches 0.

### 3.5 `actions` (`groutx/actions.py`)
The 11 things the agent can do, each in one of three classes: pressure (request payment, state consequence, written demand), neutral (acknowledge, transfer to human, end call), and remedy (offer restructuring, accept partial payment).

**Why.** Safety needs a closed world. If the agent can invent an action, the gate cannot be total. Eleven actions are enough for a collections call and small enough to sit in one table in the report.

**Fails when** the product needs a twelfth action two days before the finals. It gets added as pressure by default, which is the safe direction.

**Done when** the table is in the report and printed by the app as the legend.

---

## 5. B4 · Talk — the call loop

### 4.1 `dialogue` (`groutx/dialogue.py`)
Turns the loop: hear the borrower, update the state, decide what to say next, ask the gate, speak. Also handles two bypasses: a human request and a stop request go straight through, with no model in the path.

**Why.** Without a loop the demo is a chart. With it, a judge can talk into a microphone and watch the band move and the agent refuse.

**Fails when** speech recognition is slow enough to break the turn taking. We keep a file-replay mode for the stage, so the demo cannot die on a bad microphone.

**Done when** one full call runs at 1 Hz with the band, the margin and the gate log on one screen.

### 4.2 `tools` (`groutx/tools.py`)
The three side effects: send a payment link, register a restructuring offer, warm-transfer to a human with a bridge line and a callback commitment.

**Why.** These are the real acts of a collections call, and they are what the gate must control. A plan is also the reason a bank would deploy this: SLOW DOWN blocks demands, not help.

**Fails when** the queue is simulated and a judge asks what happens after the transfer. We say it is simulated, and we show the case flag and the reason code.

**Done when** each tool refuses to run outside the gate and the refusal is visible in the log.

---

## 6. B5 · Prove — the numbers

### 5.1 `metrics` (`eval/run_metrics.py`)
Computes CCC for arousal and valence, UAR for the five states, WER for the transcript, ΔUAR and decision flip rate under content swap and prosody attacks, fairness gaps across supplied gender, age band and language, latency p95, latch recall and precision, and the count of prohibited actions after latch.

**Why.** 30% of the score is this file. Each number maps to a line in the Round 1 evaluation plan; if we cannot produce one, we write "not attempted" and say why.

**Fails when** a metric needs labels we do not have. Then it becomes "not attempted", which is honest and cheap; a fake number is a disqualification.

**Done when** `report/results.md` regenerates from the repo with one command.

### 5.2 `baselines` (`eval/baselines.py`)
Two simple comparisons: the same heads with no monitor and no gate; and a rule-only threshold with no margin and no bands.

**Why.** The rules demand at least one baseline, and the honest comparison is not "our model versus nothing" but "our decision layer versus a plain threshold". That is where our claim lives.

**Done when** both baselines have their own row in the table.

### 5.3 `falsify` (`eval/falsify.py`)
Searches audio conditions — noise, level, pitch shift, distant speech — for the clip that keeps `rho_D` low while a human would call the borrower distressed. Every hit becomes a test or a new threshold.

**Why.** This is the claim a judge will remember: we do not show that the policy works, we look for the case where it breaks and show what happens first. It also tells us our real false-negative rate.

**Done when** the search has run over the held-out set and the worst clip is on the demo laptop.

---

## 7. B6 · Show — offline, on time

### 6.1 `app` (`groutx/ui.py`, Gradio)
One page: upload or microphone, the arousal/valence track, the current band, the margin trace, and the gate log with reasons.

**Why.** Gradio needs no front-end work, and it runs offline once the weights are cached. The demo must survive a venue with no Wi-Fi.

**Fails when** a dependency tries to download at start-up. We pre-fetch weights and install with `--no-index` from vendored wheels, then test with the network off.

**Done when** the app starts on a clean laptop with the network disabled.

### 6.2 `report`
Six-page PDF, `results.md`, the three-minute video, and the 20-minute run sheet.

**Why.** Presentation is 15%, the video is the backup, and the report is where the assumptions and the limits are stated so they cannot be used against us.

**Done when** the video plays on two laptops and a phone, and the report fits six pages.

---

## 8. What we deliberately do not build

| Not built | Why not |
| --- | --- |
| Agent-side conduct monitoring | Stretch goal; the borrower channel already proves the gate |
| A second Indian language | Cut first if a day is lost |
| Real dialer integration | No bank data is provided, and the rules forbid it |
| Voiceprint identity | It is biometric processing under DPDP, and a scripted name check is more auditable |
| Training our own encoder | Weeks of GPU time for a worse result than a frozen model |
| Cloud inference | No internet at the venue, and paid APIs must be declared |

---

## 9. Terms and techniques — what, why here, and what we did not use

### 9.1 Sound and signal

**Audio window (4 s) with a hop (1 s).** We look at 4 seconds of sound and move forward 1 second. The overlap gives a stable picture without a long delay. *Alternative:* one huge window per call — no live trace. *Alternative:* 20 ms frames — too short to carry the pitch and rhythm that stress lives in.

**8 kHz / G.711 / 300–3400 Hz.** The bandwidth of a phone call, and the codec most Indian telephony still uses. We make it the default because the venue and the bank both run on phones. *Alternative:* 16 kHz clean audio — better numbers, wrong conditions; a judge would rightly call the results optimistic.

**16 kHz working rate.** Internally we upsample to 16 kHz so standard pretrained models accept the input. The narrowband limit is already applied, so no detail comes back.

**F0 (fundamental frequency).** The pitch of the voice, measured per frame. Higher and more variable F0 is a marker of arousal. We use it to *test* fairness: if our errors follow F0, the model is reacting to the voice, not the state. *Alternative:* none needed; this is a measurement, not a design choice.

**Spectrogram.** A picture of energy across frequency over time. We use it to check that the pipeline sees a phone-like signal and to explain the demo to a non-specialist.

**VAD (voice activity detection).** Decides which parts are speech. Cheap and essential: without it, silence is scored. *Alternative:* a neural VAD — more accurate, more to install; not worth it at this bandwidth.

**SNR (signal-to-noise ratio) and clipping.** Two easy measures of a bad line. They feed `q`. *Alternative:* a learned quality head — we may still add one, but a rule is auditable on stage.

**Prosody.** The tune of speech: pitch movement, energy, rhythm. Stress shows here even when the words do not. *Alternative:* text-only analysis — cannot see a sigh.

**Telephony simulation.** Applying the band limit and the codec to clean audio so training matches deployment. *Alternative:* collect real calls — forbidden without consent and a bank.

### 9.2 Model

**Self-supervised pretrained encoder (XLS-R, indicwav2vec, HuBERT).** A large model trained on unlabelled speech that turns a window into a rich vector. We freeze it and read the vector. *Alternative:* train from scratch — impossible in two weeks. *Alternative:* hand-made features (eGeMAPS) — we keep this as the baseline precisely because it is the fair, simple comparison.

**Frozen weights.** We never update the encoder. Why: the numbers then measure our decision layer, not a lucky fine-tune, and the demo is reproducible. *Alternative:* fine-tune the whole model — maybe +2 CCC, but risk of overfitting 150 clips and a much slower demo.

**Head.** A small trainable network on top of the frozen vector. Why: cheap to train on small data, easy to explain. *Alternative:* a single multi-task head — fewer outputs to align, but harder to calibrate one output without disturbing another.

**Arousal and valence.** Two axes of emotion: how activated, how positive. Why: they are the standard way to describe a voice continuously, and they match the brief. *Alternative:* seven discrete emotions — we tried; at 8 kHz two of them merge.

**Class imbalance, macro-average, UAR.** Distressed seconds are rare, so plain accuracy would be high by always saying "not distressed". UAR averages the recall of each class so every state counts. *Alternative:* plain accuracy — misleading and easy for a judge to spot.

**CCC (concordance correlation coefficient).** Measures how well a continuous prediction tracks a continuous label, punishing both scatter and bias. Why: arousal and valence are continuous, so accuracy is the wrong tool. *Alternative:* RMSE — ignores correlation; Pearson r — ignores bias.

**WER (word error rate).** How many words the transcript gets wrong. We report it because we compare against a text-only baseline.

**Calibration and conformal prediction.** Calibration makes a score mean what it says; conformal prediction gives a set with a guaranteed coverage under an assumption. Why: a threshold is only transferable if the score is calibrated. *Alternative:* raw softmax — over-confident on new speakers. We state where the exchangeability assumption breaks.

**Krippendorff's α.** Agreement between annotators, corrected for chance. Why: emotion labels are subjective, and α is the honest way to report that.

**Content invariance / ΔUAR / flip rate.** We keep the words the same and change the tone, then measure how much the decision moves. Why: a model that listens to words is a keyword matcher; a model that listens to voice should not care what the sentence is. *Alternative:* report only overall UAR — hides the failure.

**Ablation.** Removing one part to see what it was worth. Why: it separates the encoder's contribution from the decision layer's.

**Fairness gap.** Difference in error rate between groups, using metadata given with the dataset. Why: the brief asks us to *report*, not to infer; we never guess gender or age from a voice.

### 9.3 Logic and control

**STL (Signal Temporal Logic).** A formal language for statements about signals over time, with operators for "always" and "eventually" and time bounds. Why: it turns a policy sentence into something a machine checks and a test can break. *Alternative:* plain `if` statements — no notion of duration or of how close we are. *Alternative:* a rule engine — no arithmetic distance, and one more dependency.

**Past-time evaluation.** The monitor only looks backward. Why: a live call has no future, so future-time formulas are impossible at run time. *Alternative:* future-time offline — useful for research, useless on stage.

**`G[a,b]` (always) and `F[a,b]` (eventually).** `G` catches a long plateau; `F` catches a brief spike. We need both because hardship shows as either. *Alternative:* one operator plus a filter — one of the two patterns is then invisible.

**Robustness margin ρ.** A signed number: positive means the condition holds with that much room, negative means it fails by that much. Why it is the core idea: it lets us retreat *before* the threshold, and every retreat has a number a judge can check. *Alternative:* a boolean alarm — no early warning, no audit trail.

**`min` over a conjunction.** When two conditions must both hold, the margin of the pair is the smaller one. Why: that is what makes `rho_Q` able to veto `rho_D`.

**Latch (30 s).** Once protection fires, it holds. Why: pressure must not resume one second after a peak. *Alternative:* hysteresis with two thresholds — more parameters, no fixed hold. *Alternative:* no latch — the agent resumes as soon as it is quiet, which is exactly the failure we are preventing.

**Bands.** Three states instead of a boolean. Why: a boolean loses the recovery — a bank will not deploy a system that stops every call at the first sign of stress. *Alternative:* four or five bands — harder to explain and to test in a day.

**Deny by default (allow-list).** An action runs only if the band permits it. Why: a bug then fails safe. *Alternative:* deny-list — a new action silently runs.

**Total function over a closed schema.** The gate has an answer for every action in every band. Why: a partial function has holes, and holes are exactly where a prohibited action escapes.

**Fuzz testing.** Thousands of random action sequences, checking an invariant. Why: it finds the sequence a human would not write, and the invariant it checks — zero prohibited actions after a latch — is the headline number.

**Falsification.** Searching for the input that breaks the policy, not the one that shows it working. Why: it is the honest form of validation, and it is what no other team will demo.

### 9.4 Evaluation

**Three splits, speaker-independent.** *Train* fits the model. *Calibration* fits the probability mapping and picks the thresholds. *Final test* is opened once, at the end. Calibration and final-test speakers never overlap. Why: "tuned on held-out speakers" and "never tuned on the test set" cannot both be true of one set, and a threshold chosen on the test set makes the test number a training number.

**Baseline.** A simple method to compare against. Why: required, and it stops us claiming credit for what a threshold already does.

**Latency p95.** The 95th-percentile time for one update. Why: an average hides the stalls, and 500 ms is the stated target.

**Reproducibility.** One command per table row, from a fresh clone. Why: "results that cannot be reproduced may be discounted".

### 9.5 Delivery, privacy, regulation

**Gradio.** A Python web page for a demo. Why: no front-end work, runs offline, easy to screen-record. *Alternative:* a React app — days of work for no marks. *Alternative:* a CLI — a panel cannot see the trace.

**Vendored wheels / `--no-index`.** Installing from files instead of the internet. Why: the venue network is unknown.

**DPDP Act.** India's data protection law. Why it shapes the design: no biometric processing, no inference of protected traits, minimal retention.

**Informed written consent, role-play corpus.** Our own recordings, made by teammates acting a borrower, with signed consent and no real debt. Why: it demonstrates the pipeline without touching a real person's data, and it answers the "your data is acted" critique with data of a different kind.

**Audio retention: 30 s buffer, then deleted; case flag with a reason code.** Why: the minimum that lets the system work, and a record the dialer must respect.

**Bypass path.** A human request or a stop request skips the model. Why: some things must not depend on a classifier being right.

---

## 10. If you only remember five things

1. `rho_D` is *how close we are* to distress, not a yes/no.
2. `rho_Q` is *how well we can hear*, and it can veto.
3. The band is the permission, and the gate is the only door.
4. Every refusal is a printed number with a timestamp.
5. The table, the baseline and the held-out split are 45% of the score.

---

## 11. The six modules added in v2

Same five lines. Each one closes a sentence in the Round 1 submission that v1 did not build. Reasons in `docs/plan-debate.md`; the count correction is in `docs/discrepancy-log.md`.

### 0.5 `contract` (`groutx/schema.py`, `groutx/stub.py`)
The eight column names, their ranges, the row order and the band names, written as code. A stub produces plausible rows so the decision layer, the call loop and the metrics can be built before the model exists.
**In:** a number of seconds → **Out:** that many rows, or the field definition.
**Why.** Without it, four people wait for one encoder. With it, four tracks run in parallel and the model later drops in behind the same interface.
**Fails when** someone adds a column for a new feature. The rule: features add a side table, not a row column.
**Done when** `tests/test_contract.py` passes and the gate test passes with both stub rows and real rows.

### 1.0 `consent` (`groutx/consent.py`)
The state before any inference: recording notice given, then account holder confirmed. Until both are true the pipeline returns **no rows**. A relative who answers produces nothing to score and hears no collections content.
**In:** notice flag, confirmation result → **Out:** `CONFIRMED`, or `NO_SCORE` with a reason.
**Why.** The abstract says inference starts only after notice and confirmation. A checkbox in a web page is not a guarantee; a state machine that emits nothing is.
**Fails when** the name on the account differs from the person speaking: we stop, we do not guess. That is a false stop, and it is the correct direction to fail.
**Done when** the `NO_SCORE` path is tested and it never reaches `bands` or `gate`.

### 1.4 `retention` (`groutx/audio.py`)
A ring buffer that holds 30 seconds of audio and deletes what falls off.
**In:** audio stream → **Out:** the last 30 s only.
**Why.** The abstract promises thirty seconds buffered and raw audio deleted. Memory that quietly grows is a retention breach found by an auditor, not by us.
**Fails when** a debug path keeps a copy on disk. The test asserts that no file is written outside the declared folder.
**Done when** the buffer size is asserted in a test, and the delete path is exercised.

### 3.6 `caseflag` (`groutx/case.py`)
On entering PROTECTED, writes a record for the call: timestamp, band, margin, reason code. At the start of the next call the record is read, and the call opens in SLOW DOWN.
**In:** band transition → **Out:** a stored flag, and a starting band for the next call.
**Why.** The abstract says protection outlives the call so the dialer cannot redial tomorrow. A 30-second latch dies with the process; the flag is the part that survives.
**Fails when** the flag is written but never read. The test starts a second call and asserts the opening band.
**Done when** the flag is visible in the app, and a second call on the same case opens in **SLOW DOWN** — pressure blocked, margin still shown, not PROTECTED. Test: `tests/test_case.py` starts call two and asserts the opening band string.

The 30-second latch and the case flag are different things and must not be confused in code. The **latch** is a controller state inside one call: 30 s after a fire, then it clears. The **case flag** is a stored record that outlives the process: it sets the opening band of the next call and nothing else.

### 4.3 `handoff` (`groutx/handoff.py`)
The warm transfer, timed. When the agent transfers, the module speaks a bridge line, starts a 30-second clock for a human to answer, and writes a callback commitment if no one answers. Every step is a timestamp in the event log.
**In:** transfer decision from 3.4 → **Out:** bridge line, `handoff_at`, `answered_at`, `callback_due`, one log row per handoff.
**Why.** Round 1 promises "a warm handoff with bridge line, 30 s answer target and callback commitment". v1 had no module for the clock, so the promise could not be tested. A timer inside the dialogue loop would be re-written by the next turn; a module with its own clock is testable on replay.
**Fails when** the human never answers: the call must end with a callback time, not with silence. That is a `missed_sla` row, and we report the share of handoffs that miss 30 s rather than hiding it.
**Done when** a replayed call with no human shows `missed_sla` at 30 s, and one with a human shows `answered_at − handoff_at < 30`.

### 5.4 `impact` (`eval/impact.py`)
Two of the three Round 1 promises, plus two extra measures. The first promise is counted in 5.1, not here.

**The two Round 1 impact promises this module owns:**

| Promised number | Meaning | Row in `results.md` |
| --- | --- | --- |
| handoff recall at a stated false-alarm rate | of the calls that needed a human, how many got one; the false-alarm rate is printed beside it | `handoff_recall@FAR` |
| share of calls where pressure pauses before a threshold fires | calls where pressure paused **before** any threshold fired | `pretrigger_retreat_share` |

The third promise, **prohibited actions after the latch**, is measured by **5.1** from the gate log. 5.4 does not compute it again.

**Two extra evaluation measures (not Round 1 promises):**

| Extra measure | Meaning | Row in `results.md` |
| --- | --- | --- |
| false-alarm cost | protection withheld on good calls | `false_alarm_cost` |
| `r` AUROC vs proxy outcomes | `r` against kept / cancelled / complaint / abrupt end | `r_auroc` |

**In:** event log + labels → **Out:** four rows in the table.
**Why.** The "Expected impact" paragraph is read before the table. v1 measured only one of its three numbers, and left `r` built but unmeasured, though the Minimum Viable lists `r` as an output.
**Fails when** the proxy outcomes are too few to separate. Then we report the count and mark the row "not attempted at n = …".
**Which promise lands where.** The three Round 1 promises map to exactly three rows: `prohibited_after_latch` (5.1), `handoff_recall@FAR` (5.4), `pretrigger_retreat_share` (5.4). The two extra measures sit below them and are never counted as promised numbers.

**Done when** the four rows appear in `report/results.md`, and the three promised rows are printed under the "Expected impact" heading in the report.
