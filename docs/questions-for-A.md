# Questions for A (from Person B)

Hi A, this file collects my open questions, so nothing gets lost in chat.
Write your answer under each one (or reply in the PR).

**I never change `schema.py`.** Everything below is a question, not a change.

## Status at a glance

| # | Question | Status |
|---|---|---|
| 2 | D1: the five state names | ✅ keep current five for Round 1; drift recorded |
| 7 | Controller in `gate.py` | ✅ accepted |
| 8 | D2 written down | ✅ in `docs/decisions.md` |
| 9 | Plateau fires at second 0 | ✅ accepted, in `report/threats.md` |
| 10 | Skip guard in `test_heads.py` | ✅ skip guard added |
| 11 | `check_consent(None)` crashes | ✅ non-text answer returns False; xfail removed |
| 12 | Consent state machine | ✅ one check for Round 1; steps recorded as a limit |
| 13 | `StubRows` ignores consent | ✅ now takes `consent_response`; default `CONFIRMED` |

---

# Round 2: the gate, the fuzz test, the case flag and consent (B6 to B9)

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

**A's answer (review of PR #6):** ✅ Accepted in `gate.py` for now.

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

**A's answer (review of PR #6):** ✅ Confirmed. Now written in `docs/decisions.md`.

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

**A's answer (review of PR #6):** ✅ Keep it: it is the safe direction. Now noted in `report/threats.md`.

---

## 10. One heads test fails on a laptop without the model files

**The issue.** On a fresh laptop with Python 3.12 and `requirements.txt`,
`tests/test_heads.py::test_confirmed_consent_scores_normally` **fails** when
`models/xlsr/` is empty. The 14 other model tests **skip** in that case.

**Question.** Can you add the same skip to that one test?

**A's answer (2026-12-13):** ✅ Done. `test_confirmed_consent_scores_normally` now skips with the same message as the other model tests when `models/xlsr/config.json` is absent.

---

## 11. `check_consent(None)` crashes instead of saying "no consent"

**The issue.** If the answer is missing (`None`) instead of text,
`consent.check_consent` crashes with an error, because it calls `.strip()` on
it. It's still safe today (a crash means no rows either), but the plan's rule
is "when in doubt, say no", not "crash".

**What I did.** `tests/test_consent.py` has a test for this marked as a known
issue (`xfail`). If you fix it, that test will say so and we can drop the mark.

**Suggestion.** In `check_consent`, return `False` when the answer is not text.

**A's answer (2026-12-13):** ✅ Fixed. `check_consent` returns False for any non-text answer. The strict `xfail` marker is removed and the test passes.

---

## 12. The consent "state machine" from the plan was not built (please confirm)

**The issue.** The beginner plan (B8) describes consent as steps:
START → (recording notice played) → NOTICE → (account holder confirmed by
name and date of birth) → CONFIRMED, and anything else → NO_SCORE.
`consent.py` is a simpler yes/no check on one answer.

**Question.** Is the simple check the team's final design (then I'll note it
in `report/threats.md`), or should the step-by-step version still be built?
If so, who builds it: me (B8) or D (the call loop)?

**A's answer (2026-12-13):** ✅ Keep one check for Round 1. The app shows the notice and passes the answer to `check_consent`. The step machine is not built, and `report/threats.md` records that limit.

---

## 13. Fake rows ignore consent

**The issue.** `RealRows` returns zero rows without CONFIRMED, but `StubRows`
(my fake rows) always returns rows. So in `--rows stub` mode a call without
consent would still be scored. Tests that check consent only work with
`--rows real`.

**Question.** Should `StubRows` also take a `consent_response` and return
zero rows without CONFIRMED, the same as yours? It's my file, so I can do it,
but I'd like us to agree on the default first, because every existing test
calls `StubRows()` with no answer.

**A's answer (2026-12-13):** ✅ Agreed. `StubRows` now takes `consent_response`, defaults to `CONFIRMED`, and returns zero rows for any other answer. A test in `tests/test_consent.py` covers it.

---

# Round 1: answered in the review of PR #3

| # | Question | A's answer |
|---|---|---|
| 1 | Two action lists disagree | ✅ Fixed: all 11 now in `schema.ACTIONS`, `actions.py` re-exports them |
| 2 | Two state names don't match the Round 1 PDF | ✅ Decision D1: keep the current five names for Round 1. The plan drift is in `docs/decisions.md` and `report/threats.md`. |
| 3 | `row.validate()` vs `row_problems(row)` | ✅ Use `row_problems(row)` |
| 4 | `Band.SLOW_DOWN != "SLOW DOWN"` | ✅ Intended. Compare with `.value` |
| 5 | `RealRows` name, method and row count | ✅ Same as `StubRows`: 177 rows for 180 s |
| 6 | Python 3.12 | ✅ Now run on 3.12.10: see the PR for the result |
