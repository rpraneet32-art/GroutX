# Role-play label agreement

This file holds the agreement number for the role-play labels. Agreement tells us
how much two people agree. If two people pick the same state for the same second
by luck, the number is low.

Run the check with:

```bash
.venv/Scripts/python -m groutx.agreement
```

The check reads `data/labels/roleplay_segments.csv` (labeller A) and
`data/labels/roleplay_segments_b.csv` (labeller B). It counts one unit per second
of audio. A second that only one side labels is skipped.

## Result

Krippendorff's α: not attempted: single annotator

## Why the number is missing

Sheet B has no state words, and it stays empty. The team decided on 2026-12-14
that there is no time for a second annotator before the deadline. So sheet B is
kept as an empty template for a later round.

The check needs two people. With one person it prints no number. This follows the
execution plan, which says "two annotators, else not attempted".

A low α (below 0.667) would mean the guide words are too loose. Then read the
seconds where the two people disagree, and make the guide in `README.md` clearer.
