# GroutX — block and module diagram

Round 1 submission → Round 2 build. Blocks B0–B6, modules named by file.
Companion document: `docs/modules-explained.md` (one section per module, and the term list at the bottom).

Built from: `docs/round1-abstract.md` (approach), `docs/round2-plan.md` §5–§6 (repo layout), `docs/execution-plan.md` (stages and gates).

> **Version note.** v1 = 19 modules. Review (`docs/plan-debate.md`, then `docs/discrepancy-log.md`) added **six** modules: 0.5 contract + stub, 1.0 consent, 1.4 retention, 3.6 case flag, 4.3 handoff SLA, 5.4 impact. **v2 = 25 modules, 29 work units with 0.1–0.4.** Build order and gates: `docs/execution-plan.md`. Module IDs here and in `modules-explained.md` are the same.

---

## 1. One picture, top level

Rendered: `docs/groutx-blocks.svg` · source: `docs/groutx-blocks.mmd`

```mermaid
flowchart TB
  classDef setup fill:#f8fafc,stroke:#64748b,color:#000,stroke-dasharray: 4 3
  classDef io fill:#eef2ff,stroke:#4f46e5,color:#000
  classDef m fill:#f0fdf4,stroke:#15803d,color:#000
  classDef s fill:#fff7ed,stroke:#c2410c,color:#000
  classDef c fill:#fef2f2,stroke:#b91c1c,color:#000
  classDef o fill:#f8fafc,stroke:#334155,color:#000

  B0["B0 · SETUP<br/>0.1 repo · 0.2 licences · 0.3 env<br/>0.4 three splits · 0.5 row contract + stub"]:::setup

  subgraph B1["B1 · HEAR — clean audio + trust score"]
    A0["1.0 consent<br/>no confirm → no score"]:::c
    A1["1.1 ingest<br/>wav / mic → 8 kHz G.711"]:::io
    A2["1.2 vad<br/>speech frames only"]:::m
    A3["1.3 quality<br/>SNR · clipping · voiced → q"]:::m
    A4["1.4 retention<br/>30 s ring buffer, then delete"]:::m
    A0 --> A1
    A1 --> A2 --> A3
    A1 --> A4
  end

  subgraph B2["B2 · UNDERSTAND — one row per second"]
    C1["2.1 encoder<br/>frozen XLS-R / indicwav2vec"]:::m
    C2["2.2 heads<br/>t · arousal · valence · state · d · q · u · r"]:::m
    C3["2.3 calibrate<br/>calibration split only"]:::m
    C4["2.4 asr<br/>text for audit + baseline only"]:::m
    C1 --> C2 --> C3
  end

  subgraph B3["B3 · DECIDE — the submission"]
    D1["3.1 spec<br/>rho_D, rho_Q as formulas"]:::s
    D2["3.2 monitor<br/>past-time STL, 1 Hz"]:::s
    D3["3.3 bands<br/>NORMAL · SLOW DOWN · PROTECTED"]:::c
    D4["3.4 gate<br/>deny by default + latch"]:::c
    D5["3.5 actions<br/>11-item schema"]:::s
    D6["3.6 case flag<br/>survives the call"]:::c
    D1 --> D2 --> D3 --> D4 --> D6
    D5 --> D4
  end

  subgraph B4["B4 · TALK — the call loop"]
    E1["4.1 dialogue<br/>listen → decide → speak"]:::o
    E2["4.2 tools<br/>payment · plan · transfer"]:::o
    E3["4.3 handoff SLA<br/>30 s answer, bridge, callback"]:::o
    E1 --> E2 --> E3
  end

  subgraph B5["B5 · PROVE — numbers"]
    F1["5.1 metrics<br/>CCC · UAR · WER · α · p95"]:::io
    F2["5.2 baselines<br/>eGeMAPS · text-only"]:::io
    F3["5.3 falsify<br/>search for the unprotected clip"]:::s
    F4["5.4 impact<br/>2 promises + 2 eval metrics"]:::io
  end

  subgraph B6["B6 · SHOW — offline demo"]
    G1["6.1 app<br/>Gradio, offline"]:::o
    G2["6.2 report<br/>6 pp · table · video"]:::o
  end

  B0 -.-> B1
  B0 -.-> B3
  B0 -.-> B5
  A3 --> C2
  A1 --> C4
  C3 --> D1
  D4 -->|verdict + reason| E1
  E1 -->|asks| D4
  D6 -->|opening band| E1
  E2 --> H1["tool result"]:::o
  H1 --> E1
  E1 --> L["event log"]:::io
  D2 --> L
  D4 --> L
  D6 --> L
  E3 --> L
  L --> F1
  L --> F3
  F1 --> F2
  F1 --> F4
  F1 --> G2
  F4 --> G2
  F3 --> G2
  D3 --> G1
  E1 --> G1
```

Read it top to bottom as a chain of custody: **permission is checked (B1), sound is captured and scored (B1–B2), the numbers become a permission (B3), and only then may the system act (B4). B5 checks the chain, B6 shows it.**

The one arrow that matters: in B4, the dialogue manager does not call a tool. It *asks* 3.4's gate. The gate returns allow or deny with a reason string. No other path to a payment link, an offer, or a demand exists.

## 2. Blocks

| Block | Purpose in one line | Work units | Stage | Owner |
| --- | --- | --- | --- | --- |
| **B0 Setup** | Make the work legal, reproducible and runnable | 0.1 repo · 0.2 licences · 0.3 env · 0.4 three splits · **0.5 row contract + stub** | S0 | C |
| **B1 Hear** | Refuse to score a stranger, then get audio we can trust | **1.0 consent** · 1.1 ingest · 1.2 vad · 1.3 quality · **1.4 retention** | S1 | A |
| **B2 Understand** | Turn 1 s of sound into 8 columns | 2.1 encoder · 2.2 heads · 2.3 calibrate · 2.4 asr | S2 | A |
| **B3 Decide** | Turn numbers into a permission, then enforce it | 3.1 spec · 3.2 monitor · 3.3 bands · 3.4 gate · 3.5 actions · **3.6 case flag** | S3 | B |
| **B4 Talk** | Run the call and route every action through the gate | 4.1 dialogue · 4.2 tools · **4.3 handoff SLA** | S4 | B + D |
| **B5 Prove** | Produce the numbers the judges score | 5.1 metrics · 5.2 baselines · 5.3 falsify · **5.4 impact** | S5 | C |
| **B6 Show** | Offline demo, report, video, pitch | 6.1 app · 6.2 report | S4 → S6 | D |

No dates in this table. The order is a dependency order, and it is the same one as `docs/execution-plan.md` §2. Which unit can start when is in that file; this file only says what belongs where.

## 3. Module map — names to files

| ID | Module | File | Emits |
| --- | --- | --- | --- |
| 0.1 | repo *(setup step)* | `tree per round2-plan.md` §5 | a repo that builds |
| 0.2 | licences *(setup step)* | `README.md` → Data section | source, licence, split, consent note |
| 0.3 | env lock *(setup step)* | `requirements.txt` | one install command, offline |
| 0.4 | three splits *(setup step)* | `data/splits/`, hash committed | train / calibration / final test, hashed |
| 0.5 | contract + stub | `groutx/schema.py`, `groutx/stub.py` | the 8-column row, frozen; `stub.rows(n)` |
| 1.0 | consent | `groutx/consent.py` | `NOTICE → CONFIRMED`, else `NO_SCORE` (no rows) |
| 1.1 | ingest | `groutx/audio.py` | frames, 4 s window / 1 s hop, 8 kHz |
| 1.2 | vad | `groutx/audio.py` | speech mask |
| 1.3 | quality | `groutx/quality.py` | `q` ∈ [0,1] per second — computed here only |
| 1.4 | retention | `groutx/audio.py` | 30 s ring buffer, then delete |
| 2.1 | encoder | `groutx/encoder.py` | 1024-d vector per window |
| 2.2 | heads | `groutx/heads.py` | arousal, valence, state, `d`, `q` (passed in), `u`, `r`, `t` |
| 2.3 | calibrate | `groutx/heads.py` | calibrated probabilities, conformal sets |
| 2.4 | asr | `groutx/asr.py` | transcript, timestamps |
| 3.1 | spec | `groutx/spec.py` | `rho_D`, `rho_Q` formula data |
| 3.2 | monitor | `groutx/monitor.py` | margin per second, latch state |
| 3.3 | bands | `groutx/bands.py` | band per second + `protection_unavailable` |
| 3.4 | gate | `groutx/gate.py` | allow/deny + reason |
| 3.5 | actions | `groutx/actions.py` | 11 actions, 3 permission classes |
| 3.6 | case flag | `groutx/case.py` | flag + reason code, read at next call |
| 4.1 | dialogue | `groutx/dialogue.py` | turns, speech |
| 4.2 | tools | `groutx/tools.py` | payment link, plan, transfer |
| 4.3 | handoff SLA | `groutx/handoff.py` | 30 s answer timer, bridge line, callback timestamps |
| 5.1 | metrics | `eval/run_metrics.py` | CCC, UAR, WER, gaps, p95, latch recall/precision, α |
| 5.2 | baselines | `eval/baselines.py` | eGeMAPS probe, text-only |
| 5.3 | falsify | `eval/falsify.py` | worst clip + margin trace |
| 5.4 | impact | `eval/impact.py` | 2 promises (retreats, handoff recall) + 2 extra (cost, `r` AUROC) |
| 6.1 | app | `groutx/ui.py` | screen |
| 6.2 | report | `report/` | pdf, `results.md`, `demo.mp4` |

**29 work units = 4 setup steps (0.1–0.4, marked *setup step*) + 25 modules.** Every ID in `docs/execution-plan.md` §3 appears here once, and every ID here appears there once. No module has two files, and no file has two modules. The setup steps have no row in the picture because they produce no runtime data — they make the other 25 buildable.

## 4. Build order, shortest path to a demo

```
0.5 ──► 1.1 ──► 1.2 ──► 2.1 ──► 2.2 ──► 3.1 ──► 3.2 ──► 3.3 ──► 3.4 ──► 6.1
        (S1)                  (S2)              (S3)              (S4)
```

That line is a working demo: a wav goes in, a band and a refusal come out. 1.0, 1.3, 1.4, 2.3, 2.4, 3.5, 3.6, 4.x, 5.x and 6.2 hang off it and each one can be cut without breaking the line. If a day is lost, cut from the ends inward — never 3.4.

**This is the critical path, not the only path.** 0.5 comes first and lets B3, B4 and B5 be built and tested before the model exists. Four tracks, one frozen row. See `docs/execution-plan.md` §1–§4.

## 5. Data inside the diagram

| Path | Where it flows | Licence note |
| --- | --- | --- |
| RAVDESS, CREMA-D, TESS | B2 train, B2 calibration | acted; licence check in 0.2 before use |
| IEMOCAP | B2 calibration only | gated; do not redistribute |
| Role-play, 150 clips, 2 languages | B2 calibration, B5 final test, B6 demo | written consent on file |
| Telephony transform (8 kHz G.711) | B1 → B2 → B5 | our code, no data licence |

Calibration and final test are speaker-disjoint. Nothing is tuned on the final test set — see `docs/execution-plan.md` §3, B0.

## 6. What each block proves, and to whom

- **B1 + B2** prove *we measured something*, not that we diagnosed a person. 1.0 proves we measured only a person who agreed.
- **B3** proves *the measurement cannot be skipped*. This is the 15% responsible-design and the 25% demo.
- **B3.6 + B4** prove *the system cannot act around B3, today or tomorrow*. One gate, no side door.
- **B5** proves *the numbers are real and reproducible*. This is 30% plus 15% rigour.
- **B6** proves *it runs on a laptop with no internet, in front of a panel*. This is 15% presentation.

See `docs/modules-explained.md` for each module's inputs, outputs, failure mode and done-test, and for the term list.
