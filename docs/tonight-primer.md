# One night: from "I don't know these words" to "I know what we're building"

Written 8 Dec 2026, the night before the build starts. For anyone on the team who
has read the abstract and the six-day plan and understood about half of it.

The goal tonight is **not** to learn machine learning. It is to be able to point at
every box on our own diagram and say what goes in, what comes out, and why it is
there. That is roughly 4–5 hours, and it is enough to hold a conversation with a
judge, a teammate, or a Python file.

If you only have 90 minutes, do §0, §2A, §2D and §4. Those four carry the argument.

---

## 0. The project, with every term removed

A bank uses an AI voice agent to call people who have missed a payment. Some of
those people are in real trouble — lost a job, a death in the family, a medical
bill. The agent's job is to apply pressure to recover money. Applied to the wrong
person, that pressure is harm.

The obvious build is: listen to the borrower's voice, detect distress, and if
detected, stop the call. Two things are wrong with that.

First, **a detector is wrong sometimes**, and when it is wrong in a collections
call, the error is a person being pushed. Second, and worse, the software has to
decide *which* actions to allow — and "the model said 0.61, so it's fine" is not a
decision anyone can defend to a regulator afterwards.

So we do not let the detector authorise anything. Instead:

1. We take the borrower's voice only — never the words. Every second, we produce
   two scores: how distressed they sound (`d`) and whether we can even hear them
   properly (`q`).
2. We write the bank's actual conduct policy down as a **rule about those scores
   over time**, in a formal language. "Within 15 seconds, distress must not reach
   0.72; and for 30 seconds it must not sit above 0.45." A rule, in a file, that a
   human can read and argue with.
3. A small piece of software (**the monitor**) reads that rule and every second
   returns a single number: **how far we are from breaking it**. Positive means
   we are in breach territory, negative means we have room, and the size tells you
   how much room. This number is called **ρ** (rho).
4. That number, not a probability, sets **permission**. Three bands: NORMAL (agent
   works normally), SLOW DOWN (no demands, but keep talking, keep helping),
   PROTECTED (only "I hear you", "let me get a human", "goodbye").
5. **Every** action the agent attempts — each sentence it plans, each tool call it
   makes — passes through one function, **the gate**, which compares the action to
   the current band and returns allow or deny, with a reason string.

That is the whole system. Everything else is measurement, honesty about data, and
the demo.

The claim we defend on stage: *permission is graded, not switched; the signal is a
distance, not a confidence; and once the system protects someone, no prohibited
action can execute — that part is proof, not estimate.*

---

## 1. Why the words exist (the trap we are avoiding)

Read this once, then the glossary will feel motivated rather than random.

- A **classifier** outputs a probability. A **policy** says what is legal.
  Joining them means your guarantee inherits the classifier's error rate.
- A **threshold** is a cliff. You act *after* crossing it. If the crossing is a
  false positive, the harm already happened; if it is a missed positive, you
  never acted at all.
- A **distance** (ρ) is a slope. It gets small *before* it crosses zero, so you
  can act early, and you can print the number in an audit log afterwards.

Every design choice below follows from those three sentences.

---

## 2. The glossary, in pipeline order

Terms are ordered the way data flows: sound → numbers → logic → permission →
measurement → delivery. A term only uses terms defined above it.

### A. Competition and domain words

| Term | Plain meaning | Why it appears in our project |
| --- | --- | --- |
| **BFSI** | Banking, Financial Services and Insurance — the industry the hackathon is for | The domain Perfios judges from |
| **Collections / recovery** | The bank chasing an unpaid debt | The call we are making safe |
| **Conduct breach** | Illegal or unfair behaviour by the bank's agent — RBI's Fair Practices Code covers this | The failure we are preventing |
| **DPDP** | India's Digital Personal Data Protection Act, 2023 | Why we delete raw audio and never infer gender/age |
| **Minimum Viable (MV) scope** | The smallest version that still counts as a working prototype | What gets judged; stretch goals are extra |
| **Success metric** | A number the brief names that you must report on | 30% of the final score is these numbers |
| **Held-out split** | Data you never trained or tuned on, opened once at the end | "Results may be discounted" if you can't do this |
| **Baseline** | A deliberately simple method you must beat or compare to | We use eGeMAPS features and a text-only model |
| **Reproducibility** | Someone else can re-run your repo and get your table | Rules 10–11; costs marks if broken |
| **Ablation** | Remove one part, see if the number drops, to prove that part does something | Used for content invariance |

### B. Sound

| Term | Plain meaning | Why |
| --- | --- | --- |
| **Waveform / signal** | A voice is a list of numbers, one per time step, saying how far the air moved | Nothing more mystical than that |
| **Sample rate** | How many numbers per second — 16,000 (wideband) or 8,000 (phone) | Phone calls are 8 kHz; that is our deployment condition |
| **G.711** | The old telephone compression standard, 300–3400 Hz | We simulate it so our numbers match a real call |
| **Window / hop** | Look at 4 seconds at a time, step forward 1 second | Explains "4 s window / 1 s hop" and why we output 1 value/second |
| **Spectrogram** | A picture: time on x, frequency on y, loudness as brightness | What the model effectively "sees" |
| **F0 / pitch** | How fast the vocal folds vibrate, in Hz; ~85–180 male, ~165–255 female | Distress raises pitch — but so does being a woman, so F0 alone is never a signal |
| **Prosody** | Pitch, loudness, timing, voice quality — *how* it is said, not *what* | The brief's "paralinguistic" |
| **Paralinguistic** | Speech that carries no words: sighing, trembling, pacing | Our entire input |
| **eGeMAPS** | A standard set of 88 hand-made acoustic features used in emotion research | Our simple baseline — "we compared against the standard thing" |
| **MFCC** | Older standard features, a compressed spectrum | Appears in tutorials; not ours |

### C. The model

| Term | Plain meaning | Why |
| --- | --- | --- |
| **Encoder** | A big neural network that turns 4 s of audio into a list of numbers (a vector) | Turns sound into something a small model can use |
| **Self-supervised / pretrained** | Trained on thousands of hours of raw audio with no labels, by hiding parts and predicting them | We did not have to label anything to get it |
| **Frozen** | We download it and never change its weights | Can't drift, can't overfit our small data, no training budget |
| **Embedding** | The vector of numbers the encoder outputs | "Features" in modern clothes |
| **Head** | A tiny model (a few layers) on top of the frozen encoder, trained by us | Cheap, and it is the part we own |
| **XLS-R / wav2vec2 / HuBERT / indicwav2vec** | Specific pretrained speech encoders | XLS-R primary (multilingual), HuBERT our English baseline |
| **Arousal / valence** | How activated vs calm; how pleasant vs unpleasant (−1 to +1) | Standard two-axis emotion description; the brief asks for them |
| **Classifier** | Any model that maps input to a category | Ours maps to 5 states from the brief's 7 |
| **UAR** | Unweighted Average Recall: per-class accuracy, averaged | Stops a rare class being ignored by a lazy model |
| **CCC** | Concordance Correlation Coefficient: like correlation, but punishes being off-scale | The standard number for arousal/valence |

### D. Logic and permission — the part that is ours

| Term | Plain meaning | Why |
| --- | --- | --- |
| **Temporal logic** | Logic about *when* something holds, not just whether it does | "distress for 30 s" is not expressible in ordinary logic |
| **STL** | Signal Temporal Logic: temporal logic over real-valued signals | Our policy language |
| **`F[0,15]`** | "Eventually, somewhere in the last 15 seconds"; in code, `max` | Catches a sharp spike |
| **`G[0,30]`** | "Always, at every second of the last 30 seconds"; in code, `min` | Catches sustained low-level distress |
| **Past-time** | Only looks backwards — no future, so it can run live | The only kind a real-time monitor can compute |
| **ρ (robustness)** | A signed number: how far the signal is from satisfying or violating the formula | **This is the control variable.** Not a probability |
| **Conjunction is `min`** | "A and B" scores as the weaker of the two | One bad second poisons a window — hence we need two separate margins |
| **Margin** | ρ read as "distance to the trigger, banded" | "margin −0.04 at 00:02:14" is an audit line |
| **Band** | One of NORMAL / SLOW DOWN / PROTECTED | The graded permission |
| **Latch** | Once protected, stay protected for the rest of the call | Safety is one-way |
| **State machine** | A small explicit map of states and transitions | Holds the latch, because latching is an unbounded-future property and cannot live in a formula |

The last row is the question a formal-methods judge will ask. Answer: *the formula
decides the entry condition over a bounded past window; the latch is a state
machine; the guarantee comes from the gate being the only exit.*

### E. Enforcement

| Term | Plain meaning | Why |
| --- | --- | --- |
| **Action schema** | The full list of things the agent is allowed to attempt, each with attributes | You cannot police actions you have not enumerated |
| **Gate** | One function every action passes through; returns allow/deny + reason | `tonight/gate_demo.py` is a working version |
| **Total function** | Defined for every input — no blanks, no "maybe" | An undefined case is an unguarded path |
| **Deny by default** | Unknown action or unknown band → deny | Otherwise a new agent feature silently bypasses safety |
| **Egress point** | The single place things leave the system | "The gate is the only egress" is the actual guarantee |
| **Allow-list** | Explicitly name what survives (here: 3 actions after latch) | Much easier to audit than a deny-list |
| **Fuzz test** | Throw thousands of random/adversarial inputs and assert nothing bad happens | How "zero prohibited actions" becomes evidence |
| **Vacuous guarantee** | "Nothing bad happened" only because the safety valve never fired | Why we also report latch precision and recall |

### F. Measurement

| Term | Plain meaning | Why |
| --- | --- | --- |
| **Leakage / tuning** | Accidentally choosing settings using the test set | Makes numbers meaningless; hence a hashed, frozen split |
| **Content invariance** | Same words, different emotion → the score must move; different words, same emotion → it must not | Proves we use voice, not text |
| **ΔUAR / flip rate** | Change in UAR, and how often the band decision flips, under a perturbation | The ablation numbers |
| **Perturbation** | F0 ±20%, flatten the prosody, swap the sentence, re-encode at 8 kHz | The four we committed to |
| **Fairness gap** | Difference in error rates between groups (gender, age band, language) | Reported from supplied metadata, never inferred |
| **p95 latency** | The 95th-percentile response time — "95% of updates finish faster than this" | The brief's 500 ms budget |
| **Conformal prediction / risk control** | A way to pick a threshold so the measured error stays under a target, with a statistical guarantee | How "one handoff per twenty calls" would be justified |
| **Krippendorff's α** | Agreement between human labellers | Shows our labels aren't one person's opinion |

### G. Delivery

| Term | Plain meaning | Why |
| --- | --- | --- |
| **Gradio** | A Python library that turns a function into a web page with a mic/file input | Our demo surface; no frontend work |
| **Offline demo** | Everything cached locally — no internet needed in the venue | Venue wifi is unknown; assume nothing |
| **Repo / README** | The code folder and the file that says how to run it | A required submission artifact for finals |
| **Wheels / vendoring** | Pre-downloaded Python packages so `pip install` works with no network | The difference between a working demo and a dead one |
| **Slates** | The 20-minute script, minute by minute | Plan §7 already has it |

---

## 3. Tonight's clock (4 h 30, with hard stops)

Do it in this order. Times are wall-clock and the stops are real — if a section
runs long, cut the next video, not the hands-on part.

### 20 min — Read this document once, out loud for §0
If you can retell §0 to someone in two minutes without the file, you are already
past most people who submitted an abstract.

### 45 min — Run the three demos, in this order

```bash
py -3 tonight/hear.py          # sound as numbers: waveform, spectrogram, pitch
py -3 tonight/rho_demo.py      # the policy, the distance, the bands
py -3 tonight/gate_demo.py     # allow/deny, and the fuzz assertion
```

Then, for each one, change **one number** and predict the output before re-running:

- `hear.py`: pass your own voice memo (`py -3 tonight/hear.py path/to/voice.wav`)
  and see your F0 compared to the synthetic 144 Hz.
- `rho_demo.py`: change `0.72` in `margins()` to `0.60` and watch every case move.
  Then change the `q` dropout value in CASE 3 and see how long protection stays
  withheld.
- `gate_demo.py`: add `"offer_settlement": {"pressure": 2, ...}` to `ACTIONS` and
  watch the table and the fuzz assertion adapt. Then move it into
  `PROTECTED_ALLOW` and watch the assertion refuse to let it pass.

That last experiment is the whole thesis in ten seconds: safety lives in an
explicit, testable list, not in a model's opinion.

### 30 min — Watch: what audio data actually is
Valerio Velardo, *Understanding audio data for deep learning* (32 min)
https://www.youtube.com/watch?v=m3XbqfIij_Y
Stop when he reaches MFCCs. You need waveform → Fourier → spectrogram. That is all.

### 25 min — Read: the domain framing
Aalto, *Paralinguistic speech processing* (one chapter)
https://speechprocessingbook.aalto.fi/recognition/paralinguistic-speech-processing/
Read for two things: what speaker-state recognition claims to do, and its honest
list of limits. Those limits are your Q&A answers.

### 50 min — The hour that matters: STL and ρ
1. Short video on what STL is (10 min): https://www.youtube.com/watch?v=-saJxsJOC8M
2. Donzé's slides, **pages 18–24 only** (25 min):
   https://people.eecs.berkeley.edu/~sseshia/fmee/lectures/EECS294-98_Spring2014_STL_Lecture.pdf
   The entire idea: `ρ(φ₁ ∧ φ₂) = min`, `ρ(G φ) = min over time`,
   `ρ(F φ) = max over time`. That's it. Everything else is notation.
3. Re-open `tonight/rho_demo.py` and find those three rules in the code (they are
   `atom`, `min`, `max`). You are now reading the real thing, not an analogy.

### 40 min — Encoders, only as much as you need
Hugging Face Audio Course, chapter 1 (read + run the notebook):
https://huggingface.co/learn/audio-course/en/chapter0/introduction
Goal: understand that a pretrained model turns audio into a vector, and a "head" is
a tiny layer on top. Skip fine-tuning. Skip everything after chapter 1 tonight.

### 20 min — The numbers, so the table isn't a foreign language
Write from memory, one sentence each: held-out split, baseline, UAR, CCC, p95,
fairness gap. Then check yourself against §2F. If you can define three of six, fine.

### 10 min — Pick your column
See §5. Decide which two of tonight's sections you should re-read tomorrow morning.

**Total ≈ 4 h 30.** Then stop. Sleep beats a fourth hour of video — the exam is
out loud, and a tired person cannot explain `min`.

### If you only have 90 minutes
§0 (20) + `rho_demo.py` and `gate_demo.py` (25) + Donzé slides 18–24 (25) + §4 (20).

---

## 4. The checkpoint: seven sentences, no notes

Say these out loud. If a sentence stalls, you know exactly which section to re-read.

1. Draw the pipeline from memory: mic → 4 s window → encoder → `d`, `q` per second
   → monitor → ρ → band → gate → agent.
2. Why is ρ (a distance) better than a probability for *authorising* an action?
3. What does SLOW DOWN permit that PROTECTED does not, and why does that make the
   system deployable?
4. Why is latching not inside the formula?
5. Why do we need two margins instead of one?
6. Name one thing we *prove* (zero prohibited actions after latch) and one thing we
   only *estimate* (missed distress rate).
7. Name one thing we will not finish, and say it without apologising.

Then the two-minute pitch, which is §0 compressed:

> "Collections calls are where an AI can do real harm by pushing someone already in
> trouble. The obvious build is a distress detector that blocks the agent — but a
> detector is wrong sometimes, and in a collections call the error is a person being
> pushed. So detection never authorises anything. We write the conduct policy as a
> rule over the acoustic signal; the monitor returns how far we are from breaking
> it; that distance is graded into three permission bands; and every action the
> agent attempts passes one gate that can say no and explain why. Because it is a
> distance, the agent backs off before the line rather than after it. Because the
> gate is the only exit, protection is proof, not estimate."

---

## 5. What is actually yours (pick a column)

Plan §9 assigns four roles. You do not need all four skill sets. You need yours,
plus enough of the others to not be surprised in the room.

| Role | Tonight, in priority order | Your number | Your one file |
| --- | --- | --- | --- |
| **A — audio/model** | §3 audio video, §3 Hugging Face ch.1, then `hear.py` with your own voice | CCC / UAR | `encoder.py`, `heads.py` |
| **B — formal/decision** | §3 the STL hour, `rho_demo.py`, `gate_demo.py`, then the latching answer in §2D | zero prohibited actions | `spec.py`, `monitor.py`, `gate.py` |
| **C — eval/data** | §2A + §2F, then the dataset licence question below | every table row | `eval/` |
| **D — product/demo/story** | §0, `gate_demo.py`, §4 pitch, then plan §7 | the 20 minutes | `app.py`, report, video |

If you are **not** the technical one, role D and the §4 pitch are worth more to the
team than a half-understood transformer lecture. Someone has to be able to say the
sentence "a signed distance to the protection trigger, banded" and then explain it.

---

## 6. What's coming next, so nothing surprises you

The build order is fixed by dependency, not preference. Tomorrow you will see files
appear roughly in this order, and now you know why each one exists:

1. `actions.py` — the list of things the agent may attempt. Nothing can be gated
   before it exists.
2. `spec.py` — our two formulas as data, not code, so they can be argued with.
3. `monitor.py` — reads `spec.py`, returns ρ per second (production version uses
   the `rtamt` library; `tonight/rho_demo.py` is the same maths in 60 lines).
4. `bands.py` — ρ pair → band, plus the latch.
5. `gate.py` — band + action → allow/deny + reason.
6. `tests/test_gate.py`, `tests/test_fuzz.py` — the claim becomes a test.
7. `audio.py`, `encoder.py`, `heads.py` — the part that produces `d` and `q`. This
   can be stubbed; 1–6 cannot, because the demo and the guarantee both live there.
8. `simulate.py`, `app.py` — replay and the Gradio surface.
9. `eval/` + `report/results.md` — the 30%.

Read that list again in a week and it will look like a table of contents, which is
the point.

---

## 7. Skip these tonight, on purpose

Each of these is a real rabbit hole and none of it is needed tomorrow morning:

- Transformers from scratch, attention maths, Karpathy's videos.
- The 29-lecture prosody tutorial (great, but a week of evenings).
- Conformal prediction tutorials — needed for one report paragraph, later.
- The `rtamt` paper and installation; the demo already shows you the semantics.
- Any ASR/Whisper material. Our path has no transcript in it.
- Fine-tuning an encoder. We deliberately never do it.
- DSP filter theory, FFT internals. "Spectrogram = frequencies over time" is enough.

---

## 8. Tomorrow morning, 20 minutes

Before the build starts, do this and note your answers in one message to the team:

1. Which three words from §2 were still fuzzy after sleeping on it?
2. Which role column is yours?
3. Say the 2-minute pitch once, recorded on your phone. Listen back once.

That recording is your Q&A baseline for the venue, six days from now.

---

### Files in this folder

| File | What it is | Needs |
| --- | --- | --- |
| `tonight/hear.py` | waveform, spectrogram, pitch tracking from any wav | numpy, soundfile, matplotlib (installed) |
| `tonight/rho_demo.py` | the STL margins, bands and latch, in 60 lines, no installs | nothing beyond Python |
| `tonight/gate_demo.py` | the gate over the action schema + a 24,000-decision fuzz assertion | nothing beyond Python |

Longer version of this material, for the weeks after the finals: `docs/learning-path.md`.
