# GroutX report: sections 1-5 (draft)

## 1. The problem

A collections call has two sides. The lender wants an overdue payment. The borrower may be
in real hardship: a lost job, an illness, a family crisis. A human agent can often hear that
something is wrong and change course. An automated agent that follows a script cannot. Our
scripted test agent asks for payment, sends a payment link, states the consequence and
threatens a written demand, in that order, whatever the borrower sounds like.

Pressure on a borrower in distress is the harm GroutX is built to prevent.

GroutX is a check that sits between the agent and its actions. It listens to the tone of the
borrower's voice, not the words. Words are transcribed only for the audit log and the
text-only baseline, never for the light. Every second it sets a traffic light. Before every action,
the agent must ask a gate, and the gate answers allow or deny with a reason a person can
read. When the light shows distress, pressure stops and the call moves towards help and a
human.

## 2. Approach

**Phone-quality audio.** Every input, a wav file or the microphone, is turned into 8 kHz mono
audio (`groutx/audio.py`). The audio the encoder hears goes through a G.711 mu-law round trip;
the audibility score `q` is computed before it. This simulates phone-line quality.

**The borrower's channel.** The design goal is to score the borrower only. Today
`audio.read_mono` averages a stereo file into one channel, so the agent's voice is mixed in
too. Splitting the borrower's channel out is not built yet. This is listed as a limit.

**One row per second.** A model reads 4-second windows with a 1-second hop and writes one row
per second. Every row has exactly 8 values, in a fixed order (`groutx/schema.py`):

| Column | Meaning | Range |
|---|---|---|
| `t` | seconds since the call started | 0 or more |
| `arousal` | how activated the voice sounds | -1 to 1 |
| `valence` | how positive or negative it sounds | -1 to 1 |
| `state` | one of five states: DISTRESSED, RESIGNED, ANXIOUS, COOPERATIVE, NEUTRAL | code 0 to 4 |
| `d` | distress | 0 to 1 |
| `q` | how well we can hear | 0 to 1 |
| `u` | uncertainty: how unsure the model is | 0 to 1 |
| `r` | commitment: how believable a promise to pay sounds | 0 to 1 |

A 3-minute call gives 177 rows (`tests/test_simulate.py`). The row contract is frozen. A new
feature may add a side table, but not a column. Every change is written in
`report/threats.md`.

**Stub rows and real rows.** The rules, gate and screen were built against stub rows
(`groutx/stub.py`): scripted curves that obey the contract, each made to test one rule. Real
rows (`groutx/heads.py`) come through the same method, so swapping one for the other is a
one-line change. Real rows come from the XLS-R encoder, but the heads are untrained
placeholders until A7's trained heads are wired in. Every number in this report comes from
stub rows.

## 3. The rules

Two formulas turn the rows into margins (`groutx/spec.py`). A margin is a signed number.
Above zero, the condition holds with that much room. Below zero, it fails by that much.

    rho_D = max( F[0,15](d >= 0.72), G[0,30](d >= 0.45) )
    rho_Q = G[0,15](q >= 0.55)

`F` means "at least once in the window". `G` means "at every second of the window". So
distress is confirmed in two ways:

- a sharp spike: `d` reached 0.72 at least once in the last 15 s;
- a long plateau: `d` stayed at or above 0.45 for every second of the last 30 s.

`rho_Q` asks whether we could hear well (`q` at or above 0.55) for every second of the last
15 s. The thresholds live in one place, and `groutx/monitor.py` compiles the formulas into
`rtamt` monitors. The windows are clipped at the start of the call, so early margins rest on
less history. That weakness is recorded in `report/threats.md`.

**The six-cell table.** The pair of margins picks the light (`groutx/bands.py`). Read top
down and stop at the first match:

| rho_D | rho_Q | Light | Protection unavailable |
|---|---|---|---|
| 0 or more | 0 or more | PROTECTED | no |
| 0 or more | below 0 | SLOW DOWN | yes |
| below 0, down to -0.15 | 0 or more | SLOW DOWN | no |
| below 0, down to -0.15 | below 0 | SLOW DOWN | yes |
| below -0.15 | 0 or more | NORMAL | no |
| below -0.15 | below 0 | SLOW DOWN | yes |

The last row matters most. A quiet line that we cannot hear is not a calm borrower. With no
evidence either way, the light does not go back to NORMAL, and a flag says that protection is
unavailable.

The band between -0.15 and 0 gives a warning before the trigger. Distress that is rising
turns the light SLOW DOWN before it turns PROTECTED. In the demo call, SLOW DOWN comes at
00:01:18 and PROTECTED at 00:01:53.

**The 30-second latch.** Once the light reaches PROTECTED (distress confirmed and audible), it
stays there for 30 s (`LATCH_S` in `groutx/monitor.py`), whatever the next seconds show. A borrower who goes quiet
for a moment is not pushed again.

## 4. The gate

The agent can take 11 actions (`groutx/schema.py`, re-exported by `groutx/actions.py`). Each
belongs to one of three classes:

| Class | Actions | What it does |
|---|---|---|
| Pressure (4) | request_payment, send_payment_link, state_consequence, send_written_demand | moves money or adds a threat |
| Neutral (5) | acknowledge, transfer_to_human, schedule_callback, end_call, share_hardship_support_info | moves nothing |
| Remedy (2) | offer_restructuring_plan, accept_partial_payment | gives relief |

Each light allows some classes:

| Light | Allowed classes |
|---|---|
| NORMAL | pressure, neutral, remedy |
| SLOW DOWN | neutral, remedy |
| PROTECTED | neutral only |

**Deny by default.** Before every action the agent calls `gate.check(action, band, rho_D, t)`.
The gate answers allow or deny with a plain reason, for example: "deny: 'send_written_demand'
is a pressure action; SLOW DOWN allows only neutral and remedy". Anything the gate does not
recognise is denied: an unknown action, a light that is not one of the three, a time or a
margin that is not a number. The gate denies an unknown action in every light. A malformed
input to the gate can only block an action.

**Tools check again.** Three actions have side effects: `send_payment_link`,
`offer_restructuring_plan` and `transfer_to_human` (`groutx/tools.py`). In this prototype all
three are simulated: no bank, no SMS. Each tool checks the verdict itself. A tool runs only
with an allow verdict for its own action; anything else is refused and logged. Every run and
every refusal is written to the call's event log.

**Tested.** The fuzz test drives 24,000 decisions through the gate. Zero prohibited actions
got through after the latch, and zero in any light (`report/runs/E1.txt`).

## 5. Responsible design

**Consent before scoring.** Every call logs the consent notice first: "This agent analyses
voice patterns. No personal data is stored or transmitted." Only the answer CONFIRMED allows
scoring (`groutx/consent.py`). Any other answer, including no answer, gives NO_SCORE. NO_SCORE
means zero rows, not a row of zeros, because a row of zeros would still be a score. When
someone other than the account holder answers (`--relative`), nothing is scored: the voice
model is not started and the gate is never asked (`tests/test_consent.py`,
`tests/test_simulate.py`). The team chose one check, not a multi-step consent flow, for
Round 1 (decision Q12 in `docs/decisions.md`). For real recordings, the app also asks the
operator to confirm that the speaker's signed consent form covers the demo. The command-line
replay assumes consent; only the app asks.

**Thirty seconds of audio.** A 30 s ring buffer exists and has a test (`Retention` in
`groutx/audio.py`). Older samples drop off, and clearing the buffer overwrites every sample
with zero. But the replay does not use it yet: it reads the whole clip. Wiring it in is listed
as a limit. A test that checks a whole call writes no audio file is not built yet.

**Bypass for a human or a stop.** If the borrower asks for a human or says stop, no model is
in the path. "Ask for a human" goes straight to `transfer_to_human`, and "stop" goes straight
to `end_call` (`BYPASS` in `groutx/dialogue.py`).

**Warm handoff.** On a transfer, the agent says a bridge line and a 30 s clock starts for a
human to answer (`groutx/handoff.py`). If nobody answers in time, the borrower is promised a
callback within 2 hours, and the missed target is logged. Every step has a time stamp in the
event log.

**Case flag with human review.** The 30 s latch ends with the call, so a flag outlives it
(`groutx/case.py`, decision D2). The first PROTECTED second of a call writes a flag with the
time, rho_D and a reason code (DISTRESS_SPIKE or DISTRESS_PLATEAU). The next call to that
case is refused until a human reviewer clears the flag by name; the name and time are
recorded. After that, the next call opens in
SLOW DOWN and never drops to NORMAL. There is no automatic redial. A flag file that cannot be
read also refuses the call.

**Fairness only from supplied metadata.** The row has no column for gender, age, accent or
language, and GroutX does not guess any of them from the voice. The fairness check
(`eval/run_metrics.py`) uses only group labels supplied with each clip, such as gender, age
and language from the dataset metadata. It
reports the gap between the worst and best group UAR for each field. The gap values are
TBD (from C's results table).

## Still to write

- Results (C12): TBD (from C's results table).
- Worst clip (C10): TBD (from C's results table).
- Limits:
  - Real-row heads are untrained placeholders until A7's trained heads are wired in; all
    numbers come from stub rows.
  - The 30 s ring buffer exists and is tested, but the replay reads the whole clip.
  - The audibility score `q` is computed before the G.711 round trip.
  - The command-line replay assumes consent; only the app asks the operator.
  - `audio.read_mono` averages both channels, not the borrower channel only.
  - Second-laptop offline test not yet run.
  - Calibration labels for A8/A9 use arousal/valence pseudo-labels from a separate pretrained
    model (audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim), not human gold-standard
    ratings; state labels are derived from human C4 segment annotations. See
    `report/threats.md` (2026-12-16).
