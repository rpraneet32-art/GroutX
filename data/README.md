# Dataset Licences â€” verified for Perfios "Agentic AI in BFSI" hackathon

This file records the source, licence, and status of every dataset used in this project.
No dataset is redistributed here. All audio files must be obtained separately by the user
in accordance with the licence terms below.

## RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)
- **Source**: <https://zenodo.org/records/1188976>; also at <affectivedatascience.com/datasets>
- **License**: Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)
- **Terms**: Free for non-commercial research with attribution, share-alike on modifications,
  no commercial use, no public posting or redistribution of the original recordings.
- **Citation**: Livingstone SR, Russo FA (2018) The Ryerson Audio-Visual Database of Emotional
  Speech and Song (RAVDESS): A dynamic, multimodal set of facial and vocal expressions in
  North American English. PLoS ONE 13(5): e0196391.
- **Split structure**: 24 actors (12F, 12M), 7 emotions Ã— 2 intensity levels Ã— 2 statements each
- **Pile**: train only — teaches the model heads; not used for calibration or final test

## CREMA-D (Crowd-sourced Emotional Multimodal Actors Dataset)
- **Source**: <https://github.com/CheyneyComputerScience/CREMA-D>
- **License**: Open Database License (ODbL) v1.0 for the database; Database Contents License
  (DbCL) v1.0 for individual audio files. Attribution required; share-alike on database
  modifications; no redistribution of original contents without same licence.
- **Terms**: Free for research and commercial use with attribution; derivative databases must
  also be ODbL; original audio files must carry the DbCL attribution.
- **Size**: 7,442 clips from 91 actors (48M, 43F), 12 sentences Ã— 6 emotions Ã— 4 intensity levels,
  16 kHz, mono WAV
- **Pile**: train only — the only commercially-licensed set; also used for fairness group analysis

## TESS (Toronto Emotional Speech Set)
- **Source**: <https://doi.org/10.5683/SP2/E8H2MF> (U of T Dataverse); also via Kaggle
- **License**: Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (CC BY-NC-ND 4.0)
- **Terms**: Free for non-commercial research with attribution; no derivative works; no public sharing of adapted copies.
- **Citation**: Pichora-Fuller, M. K.; Dupuis, K. (2020) Toronto emotional speech set (TESS).
  doi:10.5683/SP2/E8H2MF.
- **Size**: 2,800 stimuli from 2 actresses, 7 emotions (anger, disgust, fear, happiness,
  pleasant surprise, sadness, neutral), NU-6 carrier phrase

- **Pile**: train only — non-commercial and no-derivatives; never redistributed in modified form

## IEMOCAP (Interactive Emotional Dyadic Motion Capture)
- **Source**: <https://sail.usc.edu/iemocap/iemocap_release.htm>
- **License**: USC SAIL academic license â€” requires individually signed release form.
  Not freely downloadable; for internal research purposes only; no commercial use; no redistribution.
- **Terms**: Must request access via electronic release form at least 3â€“5 days before use.
  Login details emailed to academic email only. No public posting or redistribution.

- **Pile**: none — not obtained; request sent but no reply before deadline
- **Size**: 10,039 segmented utterances from 10 actors (5F, 5M), scripted + improvised dyadic
  sessions, 5 emotions (happiness, sadness, anger, frustration, neutral), 4 sessions per actor

## Open South Asian language options

Two open datasets can add Indian-language coverage for acted emotion. Check each licence before download.

- **SUBESCO** (Bangla): 7,000 clips from 20 actors, 7 emotions. Licence CC BY 4.0.
  Source: <https://doi.org/10.5281/zenodo.4526477>
- **UrduSER** (Urdu): 3,500 clips from 10 actors, 7 emotions. Licence CC BY 4.0.
  Source: <https://doi.org/10.17632/jcpfjnk5c2>

Both allow commercial use with attribution. Neither replaces the role-play corpus for Indian English and Hindi.

## Consent Note
- All datasets contain human speech. Per hackathon Rule 1.0, a consent notice must be displayed
  before any scoring begins. The notice states: "This agent analyses voice patterns. No personal
  data is stored or transmitted." Users must confirm (CONFIRMED) or score is suppressed (NO_SCORE).
- Datasets must not be used to train models that infer identity or sensitive attributes beyond
  the intended emotion/state labels.

## Splits (see data/splits/ for the committed hash)
- Three speaker-disjoint sets required: train / calibration / final test
- No speaker appears in more than one set
- Hash of the split configuration is recorded in SPLIT_HASH.txt below

## Second labeller (C4)
- The first person labels `labels/roleplay_segments.csv`. A second person labels
  `labels/roleplay_segments_b.csv` without looking at the first sheet.
- The second sheet lists 36 clips, six per speaker: about 108 segments at three
  segments a clip. The file names are in, the four label cells are empty.
- Each person picks their own segment times, so the sheets do not line up row by row.
  `python -m groutx.agreement` compares them one second at a time and prints
  Krippendorff's alpha for `state` and for `distress`.
- With no second labels yet it prints `alpha not attempted: single annotator`.
- To put an Audacity label export into the first sheet, run
  `python -m groutx.labels --audacity labels.txt --clip rp_s01_en_calm_1.wav --write`.
  In Audacity, press Ctrl+B to mark a segment and type the state; add ` 1` for a
  distress segment, such as `distress 1`. No flag counts as 0. Then use
  File > Export > Export Labels. The import replaces the rows of that one clip,
  so a second export does not leave two sets behind.
- A state word must be one the guide lists: `calm`, `angry`, `rising`, `distress`,
  `promise`, `relative` or `bad_line`. A typo such as `distres` is a problem, and the
  check suggests the right word.
- Add `--coverage` to any check to see how many seconds of each clip no segment
  covers. A second nobody labelled cannot be used for alpha.

### A first cut of the times (not labels)

`python -m groutx.propose` reads every clip and cuts it at its pauses into three
stretches. It writes the times to `data/labels/roleplay_segments_auto.csv` and
one Audacity label file per clip to `data/labels/audacity_auto/`, with the name
`?`. Both are ignored by Git.

1. Open the clip in Audacity, then File > Import > Labels and pick the file.
2. Replace each `?` with the state from the guide.
3. File > Export > Export Labels, then import the export with
   `python -m groutx.labels --audacity FILE --clip NAME --write`.

The `?` is not a state, so the import refuses it. A time here is only a
proposal: a person still says what each stretch is.

Add `--transcript` to also write what the speech-to-text model hears in each
stretch, in a `text` column. The words make the job quicker: you read the line
and hear the tone. On this laptop one 70 s clip takes about 36 s, so 62 clips
take about 40 minutes. The words are not a label: the state is still a person's
call, and the model knows nothing about the ` 1` distress flag.

### The outcome column

The `outcome` of a clip is one word: `kept`, `cancelled`, `complaint` or
`abrupt_end`. The checker refuses any other word and names the nearest one. An
empty cell is not a fault while the work goes on; `summary.no_outcome` counts
the empty cells, so the number shows the work that is left.

### The work left, clip by clip

    python -m groutx.labels --progress        # one line per clip
    python -m groutx.labels --progress --todo  # only the clips not done

Each line gives the file, the number of segment rows it has, its outcome, and
`done`. A clip is done when it has both segment rows and an outcome.
`progress_summary` gives the four counts, so the job has a score at any time.

## 4. What is in this folder

**No audio goes into Git.** `data/raw/` and `data/consent/` are in `.gitignore`, so nothing
there can enter a commit. Only this file and the label sheets in `data/labels/` are in the repo.

- `raw/` — the downloaded datasets (RAVDESS, TESS) and the role-play clips. Local only.
- `labels/` — the role-play label sheets (C4). These are in the repo.
- `consent/` — the signed consent forms. Local only.

## 5. Downloads (C2)

One row per dataset. The **Source** column gives the exact link the file came from.
`in place` means the folder below exists and holds the audio.

| Dataset | Local folder | Source | File name | Size | MD5 | Clips | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RAVDESS (speech only) | `data/raw/ravdess/Actor_01` ... `Actor_24` | https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip | `Audio_Speech_Actors_01-24.zip` | 208,468,073 bytes | `bc696df654c87fed845eb13823edef8a` | 1,440 | Manifest metadata retained; raw audio absent from this checkout (checked 13 Dec 2026) |
| CREMA-D | `data/raw/crema-d/AudioWAV/` | https://github.com/CheyneyComputerScience/CREMA-D | `AudioWAV` Git LFS data | about 7.5 GB for full repository | n/a | 7,442 | Parser supported; audio not downloaded in this checkout |
| TESS | `data/raw/tess/OAF_*`, `YAF_*` | https://bj.bcebos.com/paddleaudio/datasets/TESS_Toronto_emotional_speech_set.zip | `TESS_Toronto_emotional_speech_set.zip` | 224,555,439 bytes | `1465311b24d1de704c4c63e4ccc470c7` | 2,800 | Manifest metadata retained; raw audio absent from this checkout (checked 13 Dec 2026) |

The source checksums above are retained as download references. The raw folders and zip cache are absent
from this checkout, so historical checksum checks do not establish local audio availability. The current
manifest contains metadata for RAVDESS and TESS only; the CREMA-D parser is ready, but it adds no rows until
the local `data/raw/crema-d/` audio is supplied. Role-play audio is also absent from this checkout.

The TESS link is the PaddlePaddle mirror. It is faster than the Borealis zip and needs no
account. TESS on Borealis is 268 MB and asks for a guestbook form.

The RAVDESS song file and the video files are not downloaded. We do not use them.

## 6. How to download again

```bash
mkdir -p data/raw/_zips
curl -L -C - -o data/raw/_zips/ravdess_speech.zip \
  "https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip?download=1"
curl -L -C - -o data/raw/_zips/tess.zip \
  "https://bj.bcebos.com/paddleaudio/datasets/TESS_Toronto_emotional_speech_set.zip"
```

`-C -` continues a broken download. Then unpack:

```bash
unzip -q data/raw/_zips/ravdess_speech.zip -d data/raw/ravdess
unzip -q data/raw/_zips/tess.zip -d data/raw/tess
```

Check the TESS file with md5 `1465311b24d1de704c4c63e4ccc470c7`.

## 7. The manifest (C2)

`data/manifest.csv` has one row per clip. A tool builds it from the file and folder
names, so it is never typed by hand:

```bash
python -m groutx.manifest            # write data/manifest.csv and print the counts
python -m groutx.manifest --dry-run  # print the counts only
```

Columns, in this order: `path, dataset, speaker_id, emotion, gender, age_band, language, sentence_id`.

`dataset` and `speaker_id` are the frozen split keys: `RAVDESS/actor_##`, `TESS/OAF`,
`TESS/YAF`, and `CREMA-D/CR_###`. RAVDESS actor 3 is `actor_03`; TESS OAF is `OAF` and YAF is
`YAF`; CREMA-D actor 1001 is `CR_001`. The frozen split files name speakers the same way, so a
manifest row joins to its pile without a translation table. CREMA-D is not in the frozen splits.
Role-play rows use `ROLEPLAY/s##`. Split CSVs and `SPLIT_HASH.txt` are unchanged.

`groutx.manifest.read_manifest()` and `rows_for_split()` use these keys to join a manifest to a frozen split.
The shipped split files hold `file_name, speaker_id, pile, language, script_id`, so the join matches the last
part of the manifest `path` against `file_name`. `missing` names each split clip that the manifest does not hold,
as `(speaker_id, file_name)`. The train split joins all 4,240 RAVDESS and TESS clips with no missing name.
Calibration and final-test hold role-play clips; now that the manifest includes 62 role-play rows, all
32 calibration clips and all 30 final-test clips join without a miss. These are metadata counts, not available audio.

There is no real A7 training-label table or `data/labels/calibration.csv` here. The 62-row
`roleplay_labels.csv` is clip-level, not per-window arousal/valence/state supervision; the role-play segment
sheets currently have no annotation values. The calibration template is header-only. Manifest emotion tags
alone cannot supply the missing target labels. When labels are prepared, their `path` values must be relative
to `data/raw/` so A8 resolves them under its audio root, and their `speaker` values must use the canonical split IDs.

The current table has **4,302 clips**: RAVDESS 1,440, TESS 2,800 and role-play 62. Role-play rows are added
automatically when `data/raw/roleplay/` has clips. TESS sound is 24.4 kHz and RAVDESS is 48 kHz;
both go through the ingest, so no file is converted by hand.

Emotion words are normalised to eight: neutral, calm, happy, sad, angry, fear, disgust, surprise.
RAVDESS "fearful" becomes fear and "surprised" becomes surprise. TESS `ps` is pleasant surprise.

RAVDESS has no age in the file name, so `age_band` stays empty for those rows. TESS has two
speakers: OAF is 60-69, YAF is 18-29. One TESS file is named `OA_bite_neutral.wav`; it belongs
to OAF.

## 8. Copy to the team drive

The folders in `data/raw/` stay on one laptop. Make a copy on the team drive, so every
team member has the same files:

- `data/raw/ravdess/` -> `GroutX/data/raw/ravdess/`
- `data/raw/tess/` -> `GroutX/data/raw/tess/`

Do not put these folders in Git, in a public zip, or in the demo video.

