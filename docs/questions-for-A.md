# Questions for A (from Person B's B1 + B2 pull request)

Hi A, while building the fake rows and the action list on top of your
`schema.py`, I found a few things that don't line up between the schema,
the beginner plan and our Round 1 PDF.

**I have not changed `schema.py`.** It is exactly as you committed it.
These are questions, not changes.

Please write your answer under each question (or reply in the PR).
Questions 1 and 2 are the important ones. The rest are quick confirmations.

---

## 1. There are two action lists, and they disagree

**The issue.** There are now two lists of "things the agent is allowed to do":

- `schema.py` (yours) has **8** actions, plus 3 empty placeholders
  (`todo_action_09`, `10`, `11`).
- `actions.py` (mine, this PR) has the full **11** from the beginner plan,
  task B2 / decision D6.

Two names are different, and three are missing from the schema list:

| In `schema.py` | In `actions.py` |
|---|---|
| `written_demand` | `send_written_demand` |
| `offer_restructuring` | `offer_restructuring_plan` |
| *(missing)* | `send_payment_link` |
| *(missing)* | `schedule_callback` |
| *(missing)* | `share_hardship_support_info` |

**Why it matters.** If someone later checks an action against the
`schema.py` list instead of `actions.py`, any action it doesn't know
counts as "pressure". So `schedule_callback` (just booking a call back) and
`offer_restructuring_plan` (helping the borrower) would be **blocked** when
the borrower is distressed. That's the opposite of what we want.

**My suggestion.** Keep one list only, in `actions.py`, and remove the
action list from `schema.py`. Or, if you prefer it in the schema, copy the
11 names over. Either way it's a change to the frozen file, so it needs a
line in `report/threats.md`.

**A's answer:**

---

## 2. Two of the five state names don't match our Round 1 PDF

**The issue.** The schema has the right number of states (5), but the names
don't match what we submitted.

Our Round 1 PDF (page 1) says: *"five states from the brief's seven
(distressed and resigned merge at 8 kHz; cooperative folds into r)"*.
So the two states we said we **removed** were *resigned* and *cooperative*.

The schema keeps exactly those two:

| Code | In `schema.py` | What the PDF says |
|---|---|---|
| 0 | DISTRESSED | keep |
| 1 | RESIGNED | removed (merged into distressed) |
| 2 | ANXIOUS | keep |
| 3 | COOPERATIVE | removed (became the `r` column) |
| 4 | NEUTRAL | keep |

**Why it matters.** A judge reading the PDF and the code side by side will
see the mismatch. It also changes what your state model is trained to predict.

**What I need.** The two states from the brief that should replace RESIGNED
and COOPERATIVE. None of our plan files list the brief's seven, so I can't
fill this in myself. This is decision D1 in the beginner plan.

**Does it block this PR?** No. My fake rows only use DISTRESSED and NEUTRAL.

**A's answer:**

---

## 3. The plan says `row.validate()`, but the schema has `row_problems(row)`

**The issue.** The beginner plan's code (including your own task, the part
about `rows_from_file`) says *"then call row.validate()"*. Your schema has no
`validate()`. It has `row_problems(row)` instead, which returns a list of
problems (an empty list means the row is fine).

**What I did.** My fake rows use `row_problems(row)`, and stop with an
error if the list is not empty.

**Question.** Should everyone use `row_problems(row)` (then the plan text is
just out of date), or do you want to add `validate()` to the schema?

**A's answer:**

---

## 4. The light names: `Band.SLOW_DOWN` is not equal to the text "SLOW DOWN"

**The issue.** In the schema, `Band` is a plain `Enum`. So
`Band.SLOW_DOWN == "SLOW DOWN"` is **False**. You have to write
`Band.SLOW_DOWN.value == "SLOW DOWN"`. The beginner plan used a version where
both work (`class Band(str, Enum)`).

**Why it matters.** It's an easy mistake for D (screen and logs) or C
(metrics) to compare against the text and silently get False.

**Question.** Is a plain `Enum` intended? If yes, we just tell everyone to use `.value`.

**A's answer:**

---

## 5. Swapping fake rows for your real model: same name and method?

**The issue.** `pytest --rows real` will load your model as
`from groutx.heads import RealRows`, then call
`RealRows().rows_from_file(path)`, the same method the fake rows have.

The fake version returns **1 + (whole seconds − 4)** rows, so **177 rows for
a 180-second file**. That matches your audio window count.

**Question.** Will your real model use exactly this name (`RealRows` in
`groutx/heads.py`), this method, and the same row count?

**A's answer:**

---

## 6. Which Python version?

**The issue.** `requirements.txt` says **Python 3.12 only** (because of
`rtamt`). My laptop doesn't have 3.12, so I ran the tests on **3.13**. They
all pass (90 passed), but that isn't the version we promised.

**Question.** Can you run `pytest` on your 3.12 setup once to confirm?

**A's answer:**
