# GroutX — execution plan v2

No dates in this file. It is a dependency order, not a schedule: **which work unit can start, what it needs before it starts, and what must be true before the next one may start.**

Companion: `docs/plan-debate.md` (why v2 exists), `docs/modules-explained.md` (what each module does), `docs/modules-diagram.md` (the picture).

v1 had 19 modules in one chain. v2 has **25 modules** — 29 work units once the four setup steps are counted — in **seven stages, four parallel tracks**, joined by one frozen contract.

> **Count, once, for all four documents.** A *work unit* is any row in §3: 29 of them. Four are setup steps (0.1–0.4). The other **25 are modules**: 0.5 · 1.0, 1.1–1.4 · 2.1–2.4 · 3.1–3.6 · 4.1–4.3 · 5.1–5.4 · 6.1–6.2. v1 had 19. **Six are new: 0.5, 1.0, 1.4, 3.6, 4.3, 5.4.**

---

## 1. The one idea that makes it fit in three days

> **The row is the contract. Build the row first, then build the four tracks against it in parallel.**

Everything downstream of the model — the formulas, the bands, the gate, the call loop, the screen, the metrics — consumes the same thing: **one row per second, eight columns, from `schema.py`**. If that row exists as code on the first day, and a stub can produce it, then:

- track A works on sound and the model,
- track B works on formulas, bands and the gate,
- track C works on the metrics harness and the table,
- track D works on the call loop and the screen,

and none of them waits for the others. The model arrives later and **replaces the stub behind the same interface**. Nothing else in the plan changes when it lands.

That is the whole execution strategy. The rest of this file is detail.

### 1.1 The row, fixed once

Eight columns, in this order, one row per second. This table is the contract. `groutx/schema.py` writes it as a typed record.

| # | Column | Type | Range / values | Comes from |
| --- | --- | --- | --- | --- |
| 1 | `t` | float | seconds from call start, 1 Hz | 1.1 |
| 2 | `arousal` | float | −1 … +1 | 2.2 |
| 3 | `valence` | float | −1 … +1 | 2.2 |
| 4 | `state` | int | 0 distressed · 1 resigned · 2 anxious · 3 cooperative · 4 neutral | 2.2 |
| 5 | `d` | float | 0 … 1, calibrated | 2.2, 2.3 |
| 6 | `q` | float | 0 … 1, calibrated | **1.3 only** |
| 7 | `u` | float | 0 … 1 | 2.2 |
| 8 | `r` | float | 0 … 1 | 2.2 |

The five states are **one column with five values**, because Round 1 says *five states*, not five numbers. The per-state probabilities live in a side table, `state_probs`, keyed by `t`. A side table is allowed; a ninth column is not.

---

## 2. Stages and gates

A stage is a group of work units that share a gate. **A stage is open when its gate passes, not when its units are "mostly done".** A gate is a command plus a pass condition. No opinion.

| Stage | Name | Blocks | Opens when | Gate (command → pass) |
| --- | --- | --- | --- | --- |
| **S0** | Contract | B0 | nothing | `pytest tests/test_contract.py` → stub emits 8 columns per second, no NaN; every action has a class |
| **S1** | Signal | B1 | S0 | `python -m groutx.audio clip.wav` → 8 kHz mono, 177 windows for 180 s |
| **S2** | Numbers | B2 | S0 + S1 | `python -m eval.dev_run` → CCC and UAR printed on the dev split, even if bad |
| **S3** | Permission | B3 | S0 (stub) — *not* S2 | `pytest tests/test_gate.py tests/test_fuzz.py tests/test_bands.py` → 0 prohibited after latch over 24,000 decisions |
| **S4** | Loop + screen | B4, B6.1 | S3 (on stub) | one call runs at 1 Hz on screen with band, margin and gate log |
| **S5** | Proof | B5 | S1 + S2 + S3 | `python -m eval.make_table` → `report/results.md` regenerates, every metric row present or marked "not attempted" |
| **S6** | Story | B6.2 | S5 | report ≤ 6 pp, video plays on two laptops, run sheet timed |

The one line to protect: **S3 must not wait for S2.** The gate is the submission. It is testable against stub rows, and it stays testable that way after the model lands, because the row shape does not change.

---

## 3. Blocks, work units, dependencies

### B0 · Setup — the block that decides whether our numbers count

| ID | Work unit | File | Needs | Exit test |
| --- | --- | --- | --- | --- |
| 0.1 | repo skeleton | tree per `round2-plan.md` §5 | — | `git clone` + `pytest` runs |
| 0.2 | licence check | `data/README.md` | — | every dataset has source, licence, split, consent note |
| 0.3 | env lock | `requirements.txt`, cached weights | 0.1 | install works from files, network off |
| 0.4 | frozen splits | `data/splits/`, hash committed | 0.1 | three speaker-disjoint sets — train / calibration / final test; hash in repo, split cannot change silently |
| **0.5** | **row contract + stub** | `groutx/schema.py`, `groutx/stub.py` | 0.1 | `stub.rows(180)` → 180 rows × 8 columns |

**Three splits, not two.** *Train* fits the model. *Calibration* fits the probability mapping and picks the thresholds. *Final test* is opened once, at the end, and no threshold is ever chosen on it — not even by eye. Calibration speakers and test speakers do not overlap. A number computed on the calibration set is never printed as a test number.

**0.5 is the keystone.** It defines: the eight column names and ranges of §1.1, the row order, and the band enum. Everything downstream imports it. It is written by one person, reviewed by two, and **frozen** — a change after freeze needs a note in `report/threats.md`.

### B1 · Hear

| ID | Work unit | File | Needs | Exit test |
| --- | --- | --- | --- | --- |
| **1.0** | **consent + identity state** | `groutx/consent.py` | 0.5 | `NOTICE → CONFIRMED` else `NO_SCORE`; `NO_SCORE` emits no rows and never reaches the gate |
| 1.1 | ingest | `groutx/audio.py` | 0.5 | stereo/resample/clip repaired; 177 windows for 180 s |
| 1.2 | vad | `groutx/audio.py` | 1.1 | voiced fraction within a few % of a hand-labelled 60 s clip |
| 1.3 | quality `q` | `groutx/quality.py` | 1.2 | `q` separates clean from degraded clips; **this is the only place `q` is computed** |
| **1.4** | **retention** | `groutx/audio.py` | 1.1 | ring buffer never exceeds 30 s; delete is asserted in a test |

`1.0` gates everything: in `NO_SCORE` the pipeline returns nothing. That is the only way the sentence "a relative is never scored" is true by construction and not by promise.

### B2 · Understand

| ID | Work unit | File | Needs | Exit test |
| --- | --- | --- | --- | --- |
| 2.1 | encoder | `groutx/encoder.py` | 1.1 | one window → fixed vector, < 100 ms CPU |
| 2.2 | heads | `groutx/heads.py` | 2.1, 1.3, 0.5 | full 8-column table, no NaN, same schema as the stub; `q` is read from 1.3 and never recomputed |
| 2.3 | calibrate | `groutx/heads.py` | 2.2, 0.4 | reliability curve near the diagonal **on the calibration set**; final test set untouched |
| 2.4 | asr | `groutx/asr.py` | 1.1 | WER per language; **no path into the steady state** |

**The swap test.** After 2.2 lands, the same `pytest tests/test_gate.py` must pass with `--rows real` and `--rows stub`. If it does not, the schema leaked and someone will pay for it on the last day.

### B3 · Decide — the submission

| ID | Work unit | File | Needs | Exit test |
| --- | --- | --- | --- | --- |
| 3.1 | spec | `groutx/spec.py` | 0.5 | formulas stored as data; thresholds in one place; four demo cases give hand-computed margins |
| 3.2 | monitor | `groutx/monitor.py` | 3.1 | known traces → known margins; < 500 ms p95 per update |
| 3.3 | bands | `groutx/bands.py` | 3.2 | all cells of the 6-cell table map as promised |
| 3.4 | gate | `groutx/gate.py` | 3.3, 3.5 | total over schema; deny by default |
| 3.5 | actions | `groutx/actions.py` | 0.5 | 11 actions, 3 classes, every action classified |
| **3.6** | **case flag** | `groutx/case.py` | 3.4 | PROTECTED writes flag + reason code; next call reads it and opens in **SLOW DOWN** (pressure blocked, not PROTECTED) |

**3.3 is the changed module.** The pair `(ρ_D, ρ_Q)` maps to six cells:

| ρ_D | ρ_Q | Band | Note |
| --- | --- | --- | --- |
| `≥ 0` | `≥ 0` | PROTECTED | distress present, audio trusted |
| `≥ 0` | `< 0` | SLOW DOWN | `protection_unavailable = true` — we may be missing it |
| `0 > ρ_D ≥ −0.15` | `≥ 0` | SLOW DOWN | narrowing |
| `0 > ρ_D ≥ −0.15` | `< 0` | SLOW DOWN | narrowing, unheard |
| `ρ_D < −0.15` | `≥ 0` | NORMAL | clear |
| `ρ_D < −0.15` | `< 0` | SLOW DOWN | **the hole v1 had**: quiet and unheard is not "calm" |

Three band names stay, because Round 1 names three. The flag carries the rest.

**Read the table top-down and stop at the first match.** The ranges are written so that no ρ_D belongs to two rows: `ρ_D = 0` is PROTECTED, and the middle rows are `0 > ρ_D ≥ −0.15`. `tests/test_bands.py` asserts `ρ_D = 0`, `ρ_D = −0.15`, `ρ_D = −0.15001` and both `ρ_Q = 0` sides.

### B4 · Talk

| ID | Work unit | File | Needs | Exit test |
| --- | --- | --- | --- | --- |
| 4.1 | dialogue | `groutx/dialogue.py` | 3.4 | one call at 1 Hz; **no action reaches a tool without a gate verdict** |
| 4.2 | tools | `groutx/tools.py` | 4.1, 3.6 | payment link, plan, transfer each refuse outside the gate; refusal in the log |
| **4.3** | **handoff SLA** | `groutx/handoff.py` | 4.2 | 30 s answer target, bridge line and callback commitment logged as timestamps; a breach is reported, not hidden |

### B5 · Prove

| ID | Work unit | File | Needs | Exit test |
| --- | --- | --- | --- | --- |
| 5.1 | metrics | `eval/run_metrics.py` | 2.2, 3.4, 0.4 | CCC, UAR, WER, ΔUAR, flip rate, fairness gaps, p95, latch recall/precision, prohibited count, Krippendorff's α (two annotators, else "not attempted") |
| 5.2 | baselines | `eval/baselines.py` | 5.1 | eGeMAPS probe and text-only each have a row |
| 5.3 | falsify | `eval/falsify.py` | 5.1 | worst held-out clip found and on the demo laptop |
| **5.4** | **impact + `r`** | `eval/impact.py` | 5.1 | two promises — pre-trigger retreat share, handoff recall at a stated false-alarm rate; plus two extra measures — false-alarm cost, `r` AUROC vs proxy outcomes |

**5.4 exists because Round 1 promised three numbers and v1 measured one.** The "Expected impact" paragraph is read by judges before the table.

**The mapping is fixed, so no promise can go missing again:**

| Round 1 promise ("Expected impact") | Metric | Module | Row in `results.md` |
| --- | --- | --- | --- |
| prohibited actions after the latch | count after any latch, fuzzed over the full schema | 5.1 (+ 3.4) | `prohibited_after_latch` |
| handoff recall at a stated false-alarm rate | recall at the stated FAR, plus the FAR itself | 5.4 | `handoff_recall@FAR` |
| share of calls where pressure pauses before a threshold fires | pre-trigger retreat share | 5.4 | `pretrigger_retreat_share` |

The cost side is reported beside them as **extra measures, not promises**: `false_alarm_cost`, and `r_auroc` for `r` against proxy outcomes (kept / cancelled / complaint / abrupt end). A missing row is written "not attempted" with the reason.

### B6 · Show

| ID | Work unit | File | Needs | Exit test |
| --- | --- | --- | --- | --- |
| 6.1 | app | `groutx/ui.py` | 4.1, 3.3 | starts with the network off |
| 6.2 | report | `report/` | 5.1–5.4 | 6 pp, `results.md`, video ≤ 3 min, run sheet |

---

## 4. Dependency graph

```mermaid
flowchart LR
  subgraph T0["S0 · one person, first"]
    C["0.5 contract + stub"]
    R["0.1–0.4 repo · licence · env · split"]
  end
  subgraph TA["track A · sound + model"]
    A1["1.1 ingest"] --> A2["1.2 vad"] --> A3["1.3 q"]
    A1 --> A4["1.4 retention"]
    A1 --> A5["2.1 encoder"] --> A6["2.2 heads"] --> A7["2.3 calibrate"]
    A1 --> A8["2.4 asr"]
  end
  subgraph TB["track B · permission"]
    B1["3.5 actions"] --> B2["3.1 spec"] --> B3["3.2 monitor"] --> B4["3.3 bands"] --> B5["3.4 gate"] --> B6["3.6 case flag"]
  end
  subgraph TC["track C · proof"]
    K1["5.1 metrics"] --> K2["5.2 baselines"]
    K1 --> K3["5.3 falsify"]
    K1 --> K4["5.4 impact"]
  end
  subgraph TD["track D · room"]
    D1["4.1 dialogue"] --> D2["4.2 tools"] --> D3["4.3 SLA"]
    D1 --> D4["6.1 app"]
    D4 --> D5["6.2 report"]
  end
  R --> C
  C --> A1
  C --> B1
  C --> K1
  C --> D1
  A3 --> A6
  A3 --> K1
  A6 --> K1
  B5 --> D1
  B6 --> D2
  K1 --> D5
  A9["1.0 consent"] --> A1
  C --> A9
```

**The `q` edge.** `A3` (1.3 quality) feeds **`A6` (2.2 heads)** only. `q` is computed in 1.3 once, and 2.2 reads it; the encoder 2.1 never sees `q`. The second edge `A3 --> K1` is the metrics harness reading `q` for its quality rows, not a second computation.

**The critical path is four units deep: contract → ingest → encoder → heads.** Everything else can be built in parallel against the stub, and everything else is testable before the model exists.

**Two hand-offs only.** Track B hands the gate's verdict-and-reason string to track D. Track A hands the row to everyone. If a third hand-off appears, the schema leaked.

---

## 5. What "tested end to end" means — five rungs

Each rung is one command and one pass condition. A rung runs in order. A rung that has not run is reported as not run, including at the venue.

| Rung | Name | Command | Pass condition |
| --- | --- | --- | --- |
| **E1** | stub through gate | `pytest tests/test_gate.py --rows stub` | 0 prohibited after latch, 24,000 decisions |
| **E2** | wav to band | `python -m groutx.simulate clips/calm.wav` | 177 rows, band trace printed, no NaN |
| **E3** | wav to refusal | `python -m groutx.simulate clips/stressed.wav --speak` | band reaches SLOW DOWN **before** any threshold fires; one demand denied with a reason string |
| **E4** | mic to screen | `python -m groutx.ui` | live call at 1 Hz: track, band, margin, gate log on one screen |
| **E5** | full report | `python -m eval.make_table` | `report/results.md` regenerates from a fresh clone; every row is a number or "not attempted" |

**E3 is the demo.** It is also the falsification claim: it shows the retreat happening before the trigger. If E3 passes with the stub and again with the real model, the submission is safe in both worlds.

---

## 6. Tracks, owners, and what each owes the others

| Track | Owner | Owns | Owes |
| --- | --- | --- | --- |
| A · sound + model | A | 1.x, 2.x | the row, at the schema, no extra fields, no NaN |
| B · permission | B | 3.x, tests | a verdict string a non-engineer can read |
| C · proof | C | 5.x, 0.4, 5.4 | the table, and a row for every metric or a marked "not attempted" |
| D · room | D | 4.x, 6.x | 20 minutes that work when the mic fails |

**The frozen interface is `schema.py`.** Two rules:

1. A change to a field name or range is a **contract change**: note it in `report/threats.md`, tell all four, re-run E1.
2. A new feature may add a side table. It may not add a column to the row.

---

## 7. Order of work when something must give

Not a cut list — the cut list is `round2-plan.md` §10. This is the **dependency-safe** order. Each line can be dropped without breaking the line above it.

1. Contract, stub, repo, split hash. (Nothing works without this.)
2. Ingest, consent, actions, spec. (Cheap, and everything reads them.)
3. Gate + bands + fuzz. (**Never drop.** This is the 25% + 15%.)
4. Monitor + E3 on stub. (The demo's spine.)
5. Encoder + heads + dev numbers. (Feeds 30%.)
6. Loop + screen. (Feeds 25%.)
7. Metrics + baselines + table. (Feeds 30% + 15%.)
8. Calibrate, ASR, falsify, impact, case flag, SLA, retention.
9. Report, video, run sheet.

The six v2 modules (contract, consent, retention, case flag, handoff SLA, impact) sit at the top of this order on purpose. They are small, and each one is a sentence in the Round 1 submission.

---

## 8. Done, defined once

The project is done when all five are true, in this order, and not before:

1. `pytest` is green on a fresh clone, with no network.
2. E1–E5 have each run at least once, with the output saved.
3. `report/results.md` has one row per success metric, and no row is invented.
4. Every sentence in `docs/round1-abstract.md` is either built and tested, or listed as "not attempted" with the reason.
5. The 20 minutes run twice without notes, and the video plays on a machine that is not ours.

**A module is done when its exit test in §3 passes.** Not when the file exists.
