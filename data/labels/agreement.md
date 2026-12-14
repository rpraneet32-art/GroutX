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

Sheet B has no state words yet. The check needs two people. When sheet B has the
words for its 36 clips, run the command again and replace the line above with the
new α value.

A low α (below 0.667) means the guide words are too loose. Then read the seconds
where the two people disagree, and make the guide in `README.md` clearer.
