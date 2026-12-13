import csv
from pathlib import Path

SHEET = Path("data/labels/roleplay_labels.csv")
ORDER = ("calm", "angry", "rising", "distress", "promise")
NEEDS = {"rising", "distress"}

rows = list(csv.DictReader(SHEET.open(newline="", encoding="utf-8")))
have = {row["file"] for row in rows}

new = []
for speaker in ("s04", "s05", "s06"):
    for scenario in ORDER:
        for lang in ("en", "hi"):
            name = f"rp_{speaker}_{lang}_{scenario}_1.wav"
            if not (Path("data/raw/roleplay") / name).exists():
                print("skip, no clip:", name)
                continue
            if name in have:
                continue
            new.append({
                "file": name,
                "speaker": speaker,
                "language": lang,
                "scenario": scenario,
                "needs_human": "yes" if scenario in NEEDS else "no",
                "outcome": "",
            })

with SHEET.open("a", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=["file", "speaker", "language",
                                               "scenario", "needs_human", "outcome"],
                            lineterminator="\r\n")
    writer.writerows(new)

print("added", len(new), "rows")
