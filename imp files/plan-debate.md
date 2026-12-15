# GroutX — Planner vs Validator: is the plan final?

Two agents, one question. **Planner** defends the build plan in `docs/modules-diagram.md` and `docs/modules-explained.md`. **Validator** checks that plan against the scope and the promises of `docs/round1-abstract.md` and the rules in `docs/round2-plan.md` §1.

Read this as a working record, not a verdict from Perfios. Both agents are role-play inside this project, the same as `docs/agent-debate.md`.

**Date:** 10 December 2026 · **Version reviewed:** v1 (19 modules, blocks B0–B6) · **Result:** v1 rejected, 12 findings, 4 blocking → v2 in `docs/execution-plan.md`.

**Status note (same day, after review of v2).** The team reviewed v2 against the same abstract and found 12 further discrepancies — one of them a finding this fight missed (F12, the handoff timer), and one a count error in §4 below. Their record and my answer are in `docs/discrepancy-log.md`; the short version is in §8.

---

## 0. Rules of the fight

1. No timing is allowed as an argument. "We have no time" is not a defence. Only scope, logic and dependency count.
2. A finding is **blocking** only if it breaks a sentence the Round 1 submission promises, or a rule the judges score.
3. A finding is **major** if it costs marks or blocks another block.
4. A finding is **minor** if it is a missing test or a missing row.
5. Planner must answer every finding with *accept*, *accept with change*, or *reject with reason*. Silence is a reject.

---

## 1. Round 1 — scope coverage

Validator walks the abstract, line by line, and asks: which module builds this sentence?

| # | Round 1 promise | Planned module (v1) | Verdict |
| --- | --- | --- | --- |
| 1 | Borrower channel only | 1.2 `vad` + channel select | covered |
| 2 | 8 kHz G.711, 300–3400 Hz primary | 1.1 `ingest` | covered |
| 3 | 4 s window, 1 s hop | 1.1 `ingest` | covered |
| 4 | Frozen XLS-R / indicwav2vec encoder | 2.1 `encoder` | covered |
| 5 | Row each second: arousal, valence, 5 states, `d`, `q`, `u`, `r` | 2.2 `heads` | covered |
| 6 | No transcript in the distress path | 2.4 `asr` | covered |
| 7 | `ρ_D = max(F[0,15](d≥.72), G[0,30](d≥.45))` | 3.1 `spec`, 3.2 `monitor` | covered |
| 8 | `ρ_Q = G[0,15](q≥.55)` | 3.1, 3.2 | covered |
| 9 | Three bands, PROTECTED at `ρ_D ≥ 0` | 3.3 `bands` | **broken — see F3** |
| 10 | Gate checks every utterance and tool call | 3.4 `gate`, 3.5 `actions` | covered |
| 11 | Deny by default, closed schema | 3.4 `gate` | covered |
| 12 | Human and stop requests bypass the model | 4.1 `dialogue` | built, **not tested — see F8** |
| 13 | Warm handoff: bridge line, **30 s answer target**, callback commitment | 4.2 `tools` | **partial — the 30 s timer has no module** |
| 14 | **Protection outlives the call: case flag + reason code, dialer cannot redial** | none | **missing — F2** |
| 15 | **Inference starts only after notice + account-holder confirmation; a relative is never scored** | none | **missing — F1** |
| 16 | Thirty seconds buffered, raw audio deleted | none | **missing — F10** |
| 17 | Fairness uses supplied metadata only, never inference | 5.1 `metrics` | covered |
| 18 | CCC, UAR, content invariance, fairness, latency p95, latch recall/precision, zero prohibited after latch | 5.1 `metrics` | covered |
| 19 | **Impact: prohibited actions after latch · handoff recall at a stated false-alarm rate · share of calls where pressure pauses before any threshold fires** | 5.1 covers the first | **two of three missing — F5** |
| 20 | `r` calibrated on proxy outcomes (kept, cancelled, complaint, abrupt end) | 2.2 builds `r` | **no evaluation — F6** |
| 21 | Krippendorff's α | 3.2 prose | **not in 5.1 output list — F11** |
| 22 | Search for the audio condition that keeps the agent unprotected | 5.3 `falsify` | covered |
| 23 | eGeMAPS probe + text-only baseline | 5.2 `baselines` | covered |
| 24 | Runs on a laptop, offline | 6.1 `app` | covered |

**Validator, opening statement.** Six promises have no module. One promise has a module that contradicts it. The block diagram is clean; the scope is not closed.

---

## 2. Round 2 — the logic attacks

**V2.1 — F3, the band table has a hole (blocking).**
`docs/modules-explained.md` §4.3 by the v1 numbering (now §3.3) says: PROTECTED needs `ρ_D ≥ 0` *and* `ρ_Q ≥ 0`; SLOW DOWN at `ρ_D ≥ −0.15`; else NORMAL.
Put `ρ_D = −0.9` (no distress seen) and `ρ_Q = −0.9` (line is dead). The table returns **NORMAL**.
That is a silent line scored as calm. The abstract says this exact conflation is the failure we found by testing silence and fixed with two margins. Our own table brings it back on the one cell a judge will pick.
**Planner:** accepted. This is a real hole, not a wording issue.

**V2.2 — F1, consent and identity run nowhere (blocking).**
The abstract: *"Inference starts only after the recording notice and account-holder confirmation; a relative who answers is never scored."* The plan starts at `ingest`. `scripts/record_clips.py` name-checks our own data collection, not a runtime call. So the promise is a claim about our recording day, not about the product.
`app.py` has no state before B1. The gate cannot express "no score exists yet", because it only sees bands.
**Planner:** accepted. A pre-gate state is needed, and it must be a state, not a check-box in the UI.

**V2.3 — F2, the case flag is promised and unbuilt (blocking).**
Abstract change 3: *"PROTECTED writes a case flag with a reason code; latching is a controller state and a persistent record the dialer respects."* No module, no file, no test. A 30 s latch dies with the process.
**Planner:** accepted. This is also the strongest responsible-design line in the deck, so it cannot be the one we drop.

**V2.4 — F8, the invariants have no tests (major).**
`tests/` covers gate, monitor, fuzz. Nothing covers: the band table, the latch expiry, the two bypasses, the case flag, the contract schema. The headline number ("zero prohibited actions after latch") is proved; "a relative is never scored" is not.
**Planner:** accepted.

**V2.5 — F9, `rtamt` is named in the submission and never installed (major).**
The abstract says *"Policy is past-time STL, monitored in `rtamt`"*. The project Python is 3.14. `rtamt` is not installed and is not known to support 3.14. If it does not install, the report cites a library the repo does not run.
**Planner:** accepted with change. Keep `rtamt` as the reference implementation in a separate environment, and ship our own past-time evaluator (`spec.py` → `monitor.py`) as the runtime. A test compares the two on the same trace. Then the sentence stays true either way.

**V2.6 — the three-band question.**
**Planner, on the attack "add a fourth band UNHEARD":** rejected. The abstract names three bands and tells the judge so. A fourth band is a new claim, not a fix, and it makes the deck harder in 20 minutes. The fix is a **flag**, not a band: the pair `(ρ_D, ρ_Q)` maps to a 6-cell table, and the cell "distress seen, cannot hear" returns SLOW DOWN with `protection_unavailable = true`. Three band names stay. The reason string says why.

---

## 3. Round 3 — the execution attacks

**V3.1 — F4, no data contract and no stub (blocking).**
B3, B4 and B5 all consume the row from 2.2. None of them can start until the model trains and a real wav is scored. That makes one chain: audio → model → decision → loop → numbers. One slow block stops three people.
There is no `schema.py`. "Eight numbers per second" exists only as a table in a Markdown file.
**Planner:** accepted. This is the most expensive finding in the review and the cheapest to fix: freeze the row as code, and write a stub that emits plausible rows. Then the decision layer, the loop and the metrics harness are all testable on day one, without a model.

**V3.2 — F7, three modules share one file (major).**
`groutx/app.py` is listed as 4.1 `dialogue`, 4.2 `tools` and 6.1 `app`. Owners B and D both write it. `groutx/simulate.py` is listed as 2.4 `asr`, but `round2-plan.md` §5 defines `simulate.py` as the replay harness. Two documents, two meanings, one file.
**Planner:** accepted. Split into `dialogue.py`, `tools.py`, `ui.py`, `asr.py`, `simulate.py`.

**V3.3 — the "tested end to end" question.**
**Validator:** "Tested" is not a state. Name the rungs.
**Planner:** accepted. Five rungs, E1–E5, each with one command and one pass condition. They are in `docs/execution-plan.md` §5. A rung that has not run is reported as not run.

**V3.4 — F5 and F6, the impact numbers.**
Two of the three numbers in "Expected impact" are absent from 5.1. And `r` is a built head with no evaluation row, while the Minimum Viable lists it as one of three outputs.
**Planner:** accepted. New module 5.4 `impact`. The 30% is the numbers mark; the abstract's own three numbers must be in the table.

**V3.5 — F10, F11.**
Retention: 30 s buffer, then delete — promised, unbuilt, untested. Krippendorff's α needs two annotators and the plan has no annotation step, so α would be computed from one label set and mean nothing.
**Planner:** accepted on retention. On α: accept with change — report α only if two annotators label a 100-clip subset; otherwise write "not attempted: single annotator".

---

## 4. Verdict

**The plan is not final.** v1 is a good block diagram and an incomplete scope.

| ID | Finding | Class | Fix in v2 |
| --- | --- | --- | --- |
| F1 | Consent + identity before inference | blocking | new module 1.0 `consent` (`groutx/consent.py`) |
| F2 | Case flag + reason code | blocking | new module 3.6 `caseflag` (`groutx/case.py`) |
| F3 | Band table hole: unheard reads as calm | blocking | 6-cell table + `protection_unavailable` flag |
| F4 | No row contract, no stub | blocking | new module 0.5 `contract` (`groutx/schema.py` + `stub.py`) |
| F5 | 2 of 3 impact numbers missing | major | new module 5.4 `impact` |
| F6 | `r` unmeasured | major | one row in 5.4 |
| F7 | File collisions | major | split app.py and simulate.py |
| F8 | No band, latch, bypass, e2e tests | major | 4 new test files |
| F9 | `rtamt` unproven on this Python | major | own evaluator + cross-check test |
| F10 | Retention untested | minor | 1.4 `retention` + test |
| F11 | α needs two annotators | minor | stated as conditional |
| F12 | Handoff 30 s answer target has no module | blocking | new module 4.3 `handoff` (`groutx/handoff.py`) |

**19 modules become 25** (29 work units with the four setup steps 0.1–0.4). Six are new: 0.5, 1.0, 1.4, 3.6, **4.3**, 5.4. No block is removed. Nothing in the abstract is dropped.

F12 was visible in row 13 of §1 as "the 30 s timer has no module" and was **not counted** in the v1 total. That was an error in my own accounting, not a new discovery.

---

## 5. What the Planner conceded, in one list

1. The row is code, not a table. `schema.py` first, before any model.
2. A stub feeds B3, B4, B5 from the start. Four tracks, not one chain.
3. Consent and identity are a state machine before B1, not a UI checkbox.
4. The band table becomes 6 cells and gains a flag. Still three band names.
5. The case flag is written on every PROTECTED entry and reads back at call start.
6. The abstract's own three impact numbers get their own module.
7. `rtamt` becomes the reference, our evaluator becomes the runtime, one test joins them.
8. "Tested" means one of five named rungs, each with a command.

## 6. What the Planner refused, and why

| Refused | Reason |
| --- | --- |
| A fourth band, UNHEARD | The abstract names three. A flag carries the same truth without a new claim. |
| A voiceprint for identity | Biometric processing under DPDP; a scripted name check is auditable. Already decided in Round 1. |
| Real dialer integration | No bank data is provided and the rules forbid it. The case flag is the interface, simulated. |
| Monitoring the agent's own speech | Stretch goal. The borrower channel already proves the gate. |
| Fine-tuning the encoder | Turns a 45%-of-score table into a fine-tune lottery on 150 clips. |

## 7. Is the plan final now?

**Final on structure.** Blocks, modules, owners, dependencies and gates are closed in v2.

**Not final on three facts only the team can settle.** They are not plan problems; they are unknowns that change a row of the report, not a line of code:

1. **Dataset licences** — which corpora we may cite numbers from. Decide by reading `data/README.md` before training.
2. **`rtamt` on 3.11/3.12** — try the install once. If it fails, the cross-check test is skipped and the report says so.
3. **Role-play clip count** — 150 is the target. Report the number we actually collect, and the language split.

Until those three are written down, the plan is final and the *report* is not.
