# data/ — what is in this folder

This folder holds the data for GroutX. **No audio goes into Git.** `data/raw/` and
`data/consent/` are in `.gitignore`, so nothing here can enter a commit. Only this
file and the label sheets in `data/labels/` are in the repo.

- `raw/` — the downloaded datasets (RAVDESS, TESS) and the role-play clips. Local only.
- `labels/` — the role-play label sheets (C4). These are in the repo.
- `consent/` — the signed consent forms. Local only.

The licence reasons for each dataset are in the root `README.md`, section 2.

## 1. Downloads (C2)

One row per dataset. The **Source** column gives the exact link the file came from.
`in place` means the folder below exists and holds the audio.

| Dataset | Local folder | Source | File name | Size | MD5 | Clips | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RAVDESS (speech only) | `data/raw/ravdess/Actor_01` … `Actor_24` | https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip | `Audio_Speech_Actors_01-24.zip` | 208,468,073 bytes | `bc696df654c87fed845eb13823edef8a` | 1,440 | **in place** (13 Dec 2026) |
| TESS | `data/raw/tess/OAF_*`, `YAF_*` | https://bj.bcebos.com/paddleaudio/datasets/TESS_Toronto_emotional_speech_set.zip | `TESS_Toronto_emotional_speech_set.zip` | 224,555,439 bytes | `1465311b24d1de704c4c63e4ccc470c7` | 2,800 | **in place** (13 Dec 2026) |

Both files passed the MD5 check against the publisher's value. The zips stay in
`data/raw/_zips/` (430 MB, ignored by Git) so the folders can be rebuilt without a
new download. Delete them if disk space is short.

The TESS link is the PaddlePaddle mirror. It is faster than the Borealis zip and needs no
account. TESS on Borealis is 268 MB and asks for a guestbook form.

The RAVDESS song file and the video files are not downloaded. We do not use them.

## 2. How to download again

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

## 3. The manifest (C2)

`data/manifest.csv` has one row per clip. A tool builds it from the file and folder
names, so it is never typed by hand:

```bash
python -m groutx.manifest            # write data/manifest.csv and print the counts
python -m groutx.manifest --dry-run  # print the counts only
```

Columns, in this order: `path, dataset, speaker_id, emotion, gender, age_band, language, sentence_id`.

The current table has **4,240 clips**: RAVDESS 1,440 and TESS 2,800. Role-play rows are added
automatically when `data/raw/roleplay/` has clips. TESS sound is 24.4 kHz and RAVDESS is 48 kHz;
both go through the ingest, so no file is converted by hand.

Emotion words are normalised to eight: neutral, calm, happy, sad, angry, fear, disgust, surprise.
RAVDESS "fearful" becomes fear and "surprised" becomes surprise. TESS `ps` is pleasant surprise.

RAVDESS has no age in the file name, so `age_band` stays empty for those rows. TESS has two
speakers: OAF is 60-69, YAF is 18-29. One TESS file is named `OA_bite_neutral.wav`; it belongs
to OAF.

## 4. Copy to the team drive

The folders in `data/raw/` stay on one laptop. Make a copy on the team drive, so every
team member has the same files:

- `data/raw/ravdess/` -> `GroutX/data/raw/ravdess/`
- `data/raw/tess/` -> `GroutX/data/raw/tess/`

Do not put these folders in Git, in a public zip, or in the demo video.
