# Discrepancy log — review of v2 by the team, 10 December 2026

Twelve discrepancies were raised against `docs/modules-diagram.md`, `docs/modules-explained.md`, `docs/execution-plan.md` and `docs/plan-debate.md`. Each one was checked against the files.

**Result: 10 valid, 2 partly valid, 0 wrong.** Every one is fixed. No claim was invented to defend a document.

How to read a row: **claim** · **what I found** (quote and file) · **verdict** · **what changed** · **why it was raised**.

Legend: **valid** = the documents say this and it is wrong. **partly valid** = something is wrong, but not for the reason given.

---

## D1 — Eight outputs, seven fields (valid)

**Claim.** Documents say eight outputs per second, the table lists seven.

**Found.** `docs/execution-plan.md` §0.5: "the eight field names and ranges". `docs/modules-explained.md` §3.2 heads table had 7 rows: arousal, valence, 5 states, `d`, `q`, `u`, `r`. The timestamp `t` existed nowhere, and "5 states" was one row covering five values. So both "8" counts were unstated arithmetic.

**Why it was raised.** A reader counting rows gets 7. A reader counting values gets 11. Neither is 8. A contract that cannot be counted by hand is not frozen.

**Verdict.** Valid. The count was never written down.

**Fix.** The row is now defined once, in `docs/execution-plan.md` §1.1, as 8 columns: `t`, arousal, valence, state, `d`, `q`, `u`, `r`. `state` is one column with five values (the abstract says *five states*). The five per-state probabilities are a side table, `state_probs`. The same 8-column list is now in `modules-explained.md` §2.2 and `modules-diagram.md` §3 (2.2 heads).

---

## D2 — `q` computed in two places (partly valid)

**Claim.** 1.3 computes `q`, but 2.3 also describes it and heads re-estimate it.

**Found.** Two separate problems.
1. **A real double computation.** `modules-explained.md` heads table: "`q` audibility | 0 … 1 | **from 2.3, re-estimated from the signal**". A value that is re-estimated is a second estimate, and the two can disagree with no rule for which wins.
2. **The "2.3" is not a second module.** It was the same quality module under a different number. `modules-explained.md` numbered by section (2.1 ingest, 2.2 vad, **2.3 quality**, 3.2 heads), while the diagram and execution plan numbered by block (1.1, 1.2, **1.3**, 2.2). One module, two IDs. So the reviewer saw two modules where there was one — plus one genuine duplicate.

**Why it was raised.** The file column made it look like 1.3 and 2.2 shared `groutx/heads.py` (they did), which reads as "heads owns quality".

**Verdict.** Partly valid. The double computation is real. The "two modules" is a numbering defect, not a design defect.

**Fix.** `q` is computed in **1.3 only**, in its own file `groutx/quality.py` (SNR, clipping rate, voiced fraction). 2.2 and 3.3 read it and never recompute it. Both documents say so. Module IDs in `modules-explained.md` were renumbered to the block scheme, so one ID now means one module in all four files.

---

## D3 — Calibration on held-out speakers vs never tuning on held-out (valid)

**Claim.** Calibration uses held-out speakers, but the docs also say held-out speakers are never used for tuning.

**Found.** `modules-explained.md` §§2.3 and 9.4: "Maps raw head outputs to calibrated probabilities **against held-out speakers**". And the same file, §9.4: "Test speakers never seen in **training or tuning**". Both sentences are in the same document. Fitting a calibration map **is** tuning. There were two splits where there must be three.

**Why it was raised.** If the thresholds are chosen on the set the test number comes from, the test number is a training number. That is a 30% metrics problem and a 15% rigour problem, and a judge can find it in one question.

**Verdict.** Valid. This is the most serious of the twelve.

**Fix.** Three speaker-disjoint splits, named everywhere: **train** (fits the model), **calibration** (fits the probability map, picks thresholds), **final test** (opened once, at the end). `execution-plan.md` 0.4, 2.3 and the new §3 note; `modules-explained.md` §§2.3 and 9.4; `modules-diagram.md` §5. A test asserts that no final-test speaker appears in another split.

---

## D4 — Module count (valid)

**Claim.** v1 → v2 is "19 to 24", but 4.3 exists and is not one of the five additions.

**Found.** Three counts were in use at once.
- **19** = the 18 module rows in `modules-diagram.md` §3 map, before v2. It never included 0.1–0.4 (setup).
- **24** = the same map after v2, plus 6.2 report.
- **29** = every row in `execution-plan.md` §3, which does include 0.1–0.4 and 4.3.

So 24 excluded 4.1–4.3's new sibling and the four setup steps, and 4.3 was added by the fix for row 13 of the scope table without being counted. The reviewer is right: `19 + 5 = 24` does not describe the file set.

**Why it was raised.** One cannot check a plan whose denominator moves.

**Verdict.** Valid. My own arithmetic, not a design flaw.

**Fix.** One count, in every file: **29 work units = 4 setup steps (0.1–0.4) + 25 modules**. Six modules are new: 0.5, 1.0, 1.4, 3.6, **4.3**, 5.4. The map in `modules-diagram.md` §3 now carries 0.1–0.4 as *setup step* rows, so the map and the plan have the same 29 IDs and `scripts/check_module_ids.py` compares them directly. `plan-debate.md` §4 gained F12 and the corrected sentence. `modules-explained.md` §11 is now "the six modules".

---

## D5 — Next-call band: SLOW DOWN or PROTECTED (valid)

**Claim.** The case flag opens the next call in SLOW DOWN in one file and PROTECTED in another.

**Found.** The contradiction is inside one file. `modules-explained.md` §11, 3.6: "the call opens in SLOW DOWN", then, four lines later, "Done when … the next call starts **protected**". `execution-plan.md` says SLOW DOWN. "Protected" reads as the band PROTECTED, because the band is named that.

**Why it was raised.** A done-test must name a string. "Protected" names a feeling and two states.

**Verdict.** Valid. Wording, but a test would have been written against the wrong one.

**Fix.** 3.6 opens the next call in **SLOW DOWN**, always. Both files say it, and the test asserts the opening band string. The same section now separates the two objects: the **latch** is 30 s of controller state inside a call; the **case flag** is a stored record that outlives the process and sets the opening band only.

---

## D6 — Module 6.2 depends on 5.5 (valid)

**Claim.** 6.2 needs 5.5, which does not exist.

**Found.** `execution-plan.md` §3 B6: "| 6.2 | report | `report/` | **5.5** |". The evaluation block ends at 5.4. 5.5 was never defined. The reviewer is right.

**Why it was raised.** A dependency on a missing module is either a missing module or a typo, and both stop work.

**Verdict.** Valid. A typo from the v2 edit.

**Fix.** 6.2 needs **5.1–5.4**. No module now points at a module that is not in the list; the ID sets of the map and the plan were diffed and match (see checks below).

---

## D7 — Diagram does not show the new modules (valid)

**Claim.** `docs/groutx-blocks.mmd` / `.svg` do not show 0.5, 1.0, 1.4, 3.6, 4.3, 5.4.

**Found.** The mermaid source still had the v1 blocks: B0 with no 0.5, B1 with 1.1–1.3 only, B3 ending at 3.5, B4 ending at 4.2, B5 ending at 5.3. The Markdown map in `modules-diagram.md` §3 already listed 0.5, 1.0, 1.4, 3.6, 5.4 — so the picture and the table disagreed.

**Why it was raised.** The picture is what a judge and a new teammate read first. It showed 19 modules while the text said 24, then 25.

**Verdict.** Valid. I updated the text and not the picture.

**Fix.** `groutx-blocks.mmd` rewritten with all 25 modules and their edges: 1.0 before 1.1, 1.4 off 1.1, 3.6 after 3.4 and feeding the opening band into 4.1, 4.3 after 4.2, 5.4 fed by 5.1. The SVG was re-rendered (82,543 B) and viewed: all 25 modules show, the picture is tall but readable, and the only overlap is the "B6 · SHOW" subtitle over one edge — no text is hidden. The Markdown copy of the same diagram in `modules-diagram.md` §1 matches, and the map in §3 has 29 rows (25 modules + 4 setup steps).

---

## D8 — Outdated dates in the diagram document (valid)

**Claim.** `modules-diagram.md` still has Tue 8 – Sun 13, while the plan is a dependency order.

**Found.** §2 block table, "Days" column: "Tue 8 – Wed 9", "Wed 9", "Thu 10", "Fri 11", "Sat 12", "Fri 11 – Sun 13". Those are the v1 six-day plan, and 13 December is wrong anyway — the finals end on 18 December.

**Why it was raised.** A date in a document that claims to hold no dates is a contradiction a judge reads in five seconds.

**Verdict.** Valid. Left over from the v1 diagram.

**Fix.** The "Days" column became **Stage** (S0–S6, the same gates as `execution-plan.md` §2) plus an owner. The build-order block in §4 lost its "(day 1)" labels and shows stages instead. The file now states the rule: "No dates in this table. The order is a dependency order."

---

## D9 — No explanation for 4.3 (valid)

**Claim.** 4.3 is in the plan but not in `modules-explained.md`.

**Found.** §11 held five modules: 0.5, 1.0, 1.4, 3.6, 5.4. 4.3 was missing, and §5 (B4 Talk) described only 4.1 and 4.2.

**Why it was raised.** Every other module has five lines: what it does, in/out, why, how it fails, done when. A module without those lines cannot be built by someone else.

**Verdict.** Valid. A direct consequence of D4: it was added and not counted, so it was not documented.

**Fix.** New §11 entry `4.3 handoff (groutx/handoff.py)` with the five lines. It states what the module does, how the 30-second answer target is timed, what the bridge line is, how a callback commitment is recorded, and that every step is a timestamp in the log. Failure mode: `missed_sla` is reported as a share, not hidden.

---

## D10 — Overlapping band boundaries (valid)

**Claim.** PROTECTED at `ρ_D ≥ 0` and SLOW DOWN at `−0.15 ≤ ρ_D ≤ 0` overlap at `ρ_D = 0`.

**Found.** Both band tables wrote the middle rows as "`−0.15 … 0`", which includes 0 and so matches the PROTECTED row as well. Row order decided the answer, and row order was never stated.

**Why it was raised.** This is the same class of bug as F3 (the hole v1 had), one boundary over. If two rows claim one value, one implementation gives PROTECTED and another gives SLOW DOWN, and a demo can disagree with the test.

**Verdict.** Valid. An ambiguous range, not a wrong policy.

**Fix.** Both tables are half-open and say so: `0 > ρ_D ≥ −0.15` for the middle rows, `ρ_D ≥ 0` for PROTECTED, `ρ_D < −0.15` for NORMAL and the corrected cell. Rule added: "Read the table top-down and stop at the first match." `tests/test_bands.py` must assert `ρ_D = 0`, `−0.15`, `−0.15001`, and both sides of `ρ_Q = 0`.

---

## D11 — Krippendorff's α not in the metrics list (partly valid)

**Claim.** α is promised but absent from the evaluation metrics.

**Found.** `plan-debate.md` F11 answered it: "report α only if two annotators label a 100-clip subset; otherwise write not attempted". But the **metric list that a builder reads** — `execution-plan.md` 5.1 exit test — did not include α, and no results row was named. A decision recorded in the debate and missing from the build list does not get built.

**Why it was raised.** The abstract's Evaluation plan ends with "with Krippendorff's α". A promise with no row is a missing row.

**Verdict.** Partly valid. The rule existed; the row did not.

**Fix.** `execution-plan.md` 5.1 exit list now ends with "Krippendorff's α (two annotators, else \"not attempted\")". `modules-diagram.md` §3 5.1 emits α. The conditional wording stays exactly as F11 decided — we do not report an α computed from one label set.

---

## D12 — Impact metrics not aligned (partly valid)

**Claim.** The three Round 1 impact numbers are split across 5.1 and 5.4 without an explicit map.

**Found.** `execution-plan.md` 5.4's exit test lists pre-trigger retreat share, handoff recall at a stated false-alarm rate, false-alarm cost and `r` AUROC. The **first** promised number — prohibited actions after the latch — is a 5.1 metric. So the three promises live in two modules and no table said which is which. The numbers themselves were all covered; the map was not.

**Why it was raised.** "Expected impact" is read before the table. If a reader cannot find the three numbers in three rows, the promise looks unmet even when it is met.

**Verdict.** Partly valid. Coverage was complete after v2; traceability was not.

**Fix.** A map is now in `execution-plan.md` §3 B5 and in `modules-explained.md` §11:

| Round 1 promise | Metric | Module | Row |
| --- | --- | --- | --- |
| prohibited actions after the latch | count after any latch, fuzzed | 5.1 (+3.4) | `prohibited_after_latch` |
| handoff recall at a stated false-alarm rate | recall at the stated FAR, plus the FAR | 5.4 | `handoff_recall@FAR` |
| pressure pauses before a threshold fires | pre-trigger retreat share | 5.4 | `pretrigger_retreat_share` |

`r` is `r_auroc` against kept / cancelled / complaint / abrupt end, in 5.4.

---

## What the review changed in my own answers

Three of the twelve were my errors of **accounting**, not of design: D4 (count), D6 (a dangling ID), D7 (text updated, picture not). One was an error of **method**: D3, two splits where three are needed — the same class of mistake the plan claims to catch in others. I do not defend any of them.

Two were **ambiguous wording** that a test would have caught: D5 and D10. The fix is a stated rule, not a new idea.

Two were **traceability**, not coverage: D11 and D12. The decisions existed; the rows a builder reads did not.

One was a **real duplicate computation**: D2.

One was a **real missing definition**: D1.

One was **stale material** from v1: D8.

## Checks run after the fixes

```
python scripts/check_module_ids.py           exit 0
  execution-plan.md: 29 unique IDs (29 rows)
  modules-diagram.md: 29 unique IDs (29 rows)
  ID sets equal: 0.1 … 6.2
  no stale strings (5.5 / Tue 8 / Sun 13 / re-estimated from the signal)
mmdc docs/groutx-blocks.mmd → .svg           exit 0, 82,543 B, viewed
headings in modules-explained.md             1.1 … 6.2, no old (block+1) numbers
```

No code exists yet, so nothing else could be run. `groutx/` is still empty: the fixes above are documents only.
