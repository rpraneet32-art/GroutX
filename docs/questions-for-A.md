# Questions for A (from Person B)

Hi A, this file collects my open questions, so nothing gets lost in chat.
Write your answer under each one (or reply in the PR).

**I never change `schema.py`.** Everything below is a question, not a change.

---

# Round 2: the gate, the fuzz test and the case flag (B6, B7, B9)

## 7. Where should the "Controller" live? (please confirm)

**The issue.** The beginner plan puts a `Controller` in `bands.py`. It is the
part that turns the monitor and the six-cell table into the light that is
actually used, by adding two rules on top:

- **the latch:** for 30 s after distress is confirmed, the light stays
  PROTECTED, even if the six-cell table already says NORMAL again;
- **the opening light:** a call that opens in SLOW DOWN (a cleared case flag)
  never drops back to NORMAL.

Your `bands.py` has the six-cell table (`classify`) but no `Controller`, and
your monitor reports `latched` but nothing turned it into a light yet.

**What I did.** So I don't edit your file, I put `Controller` in my
`groutx/gate.py`. It uses your `Monitor` and `classify` exactly as they are.

**Question.** Is that OK, or would you rather it moved into `bands.py`?

**A's answer:**

---

## 8. Decision D2 is not written down anywhere (please confirm)

**The issue.** `docs/decisions.md` is empty, so the answer to D2 ("what
happens the day after a call reaches PROTECTED?") is not recorded.

**What I did.** The case flag (`groutx/case.py`) follows the plan's
recommended answer:

1. The first time a call reaches PROTECTED, it writes `cases/<case_id>.json`.
2. The next call to that case is **refused** (`NO_CALL ... needs human review`).
3. After a human clears the flag, the next call is allowed but opens in
   **SLOW DOWN**.

**Question.** Is this the team's answer? If yes, can it go into
`docs/decisions.md`?

**A's answer:**

---

## 9. A plateau call is PROTECTED from the very first second

**The issue.** At second 0 there is only one second of history. So the rule
"distress stayed at or above 0.45 for the whole last 30 s" is judged on that
single second. A call whose first second is 0.50 is PROTECTED immediately.
Your `spec.py` already says this ("early margins rest on less history").

**Why it matters.** It's the safe direction (it protects too early, never
too late), but it means one noisy first second can block pressure for a
whole 30 s latch and write a case flag.

**Question.** Keep it as it is and mention it in `report/threats.md`, or
wait for a full window before the plateau rule can fire?

**A's answer:**

---

## 10. One heads test fails on a laptop without the model files

**The issue.** On a fresh laptop with Python 3.12 and `requirements.txt`,
`tests/test_heads.py::test_confirmed_consent_scores_normally` **fails** when
`models/xlsr/` is empty. The 14 other model tests **skip** in that case.

**Question.** Can you add the same skip to that one test?

**A's answer:**

---

# Round 1: answered in the review of PR #3

| # | Question | A's answer |
|---|---|---|
| 1 | Two action lists disagree | ✅ Fixed: all 11 now in `schema.ACTIONS`, `actions.py` re-exports them |
| 2 | Two state names don't match the Round 1 PDF | ⏳ **Still open**: decision D1, the team decides, A edits `schema.py` |
| 3 | `row.validate()` vs `row_problems(row)` | ✅ Use `row_problems(row)` |
| 4 | `Band.SLOW_DOWN != "SLOW DOWN"` | ✅ Intended. Compare with `.value` |
| 5 | `RealRows` name, method and row count | ✅ Same as `StubRows`: 177 rows for 180 s |
| 6 | Python 3.12 | ✅ Now run on 3.12.10: see the PR for the result |
