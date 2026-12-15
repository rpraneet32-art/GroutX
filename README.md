# GroutX

Agentic AI for debt collections. Entry for the Perfios "Agentic AI in BFSI" hackathon, Theme 1, Problem 1.

The agent listens to a collections call and helps the human agent in real time. It gives permission-gated hints, keeps a proof trail, and hands the case to a human when the risk is high.

## Status

Early setup. The 1.1 ingest (8 kHz mono windows, 4 s window / 1 s hop), the 1.2 energy VAD and the
C7 speech-to-text (Whisper `small`, WER per language) are in.
The data licence check is in the Data section below. The role-play corpus is **partly recorded**: speakers
s01–s03 (calibration) are done, s04–s06 (final test) are still to record.

## Structure

```
groutx/     code: schema, audio ingest, stub, speech-to-text
tests/      contract (S0) and audio (S1) gates, plain asserts
data/       downloads in data/raw/ and forms in data/consent/ — both ignored by Git
```

No audio is committed. `.gitignore` blocks `*.wav`, `*.flac`, `*.mp3`, `*.pt`, `*.pth`, `*.onnx` and `models/`.
`data/raw/` and `data/consent/` are ignored by Git. They hold the downloads and the signed forms, so neither
folder can enter a commit. They are not in the repo yet.

## Run the E4 demo with real audio

Start the local screen with `python -m groutx.ui`. Choose or upload a WAV recording, select **real** as the row
source, and tick the consent confirmation before you start the call. The confirmation is required for real rows;
the stub demo does not need it. Use only a role-play recording whose signed form permits demo use. Do not use real
debt, names, phone numbers or other personal data. The confirmation is an operator declaration; it does not replace
the speaker's signed consent.

Real rows use the frozen XLS-R model locally. A fresh checkout needs the model files in `models/xlsr/`; run
`python scripts/fetch_model.py` to copy them from the local Hugging Face cache, or
`python scripts/fetch_model.py --download` once when the cache is empty and internet is available. The weights are
about 1.27 GB and are not in Git. Once copied, real-row inference runs from those local files without network access.

Use a non-silent WAV at least 4 seconds long. The audio reader accepts mono or stereo and resamples the input to the
telephony rate; each output row represents a 4-second window with a 1-second hop. The demo clips `calm.wav` and
`stressed.wav` are silent placeholders, so replace them with consented role-play audio for a meaningful real-row run.

---

## Embed every clip of a split (A6)

One clip becomes one file in `data/embeddings/`, with one vector per window. The run reads the frozen split,
finds the audio by clip name, and goes on when a clip has no file.

```bash
python -m groutx.embed                                  # the train split, all 4,240 clips
python -m groutx.embed --split data/splits/calibration.csv --out data/embeddings/cal
python -m groutx.embed --limit 2 --out /tmp/trial        # a short trial run
```

The run prints how many clips it saved and why it skipped the rest. One bad clip does not stop the run. The
test is `pytest tests/test_embed.py`; it needs no audio, because a fake encoder replaces the model.

## Data — sources, licences and splits

The licence check for the whole project (work unit 0.2, task C1). One entry per dataset: where it comes from,
the licence, what we may do, how many speakers it has, which pile it goes into, and the consent note.

**No audio is committed to Git.** `data/raw/` holds the downloads and is ignored. Only this file, the manifest
and the split hashes are in the repo.

Legend for a pile: **train** fits the model · **calibration** fits the probability map and picks the thresholds ·
**final test** is opened once, at the end. The three piles are speaker-disjoint. A speaker appears in one pile only.

### 1. Summary table

| Dataset | Speakers | Licence | Commercial use | Pile | Allowed to redistribute? |
| --- | --- | --- | --- | --- | --- |
| RAVDESS | 24 (12 F, 12 M) | CC BY-NC-SA 4.0 | no | train | yes, with attribution, non-commercial, share-alike |
| CREMA-D | 91 (43 F, 48 M) | ODbL 1.0 (db) + DbCL 1.0 (contents) | yes | train | yes, with attribution and share-alike on the database |
| TESS | 2 (both F) | CC BY-NC-ND 4.0 | no | train | yes, with attribution, non-commercial, no derivatives |
| IEMOCAP | 10 (5 F, 5 M) | USC SAIL release agreement | no | **not used — not obtained** | **no — never** |
| Role-play (ours) | 6–10 | our signed consent forms | not applicable | train + calibration + final test + demo (**partly recorded: s01–s03**) | yes, with consent |

Two of the three sets we use are non-commercial. See §3 for what that means for the submission.
IEMOCAP did not arrive, so **calibration uses RAVDESS/TESS speaker-disjoint subsets plus our own role-play
recordings**. The role-play recordings are still to do.

### 2. Entries

#### 2.1 RAVDESS — Ryerson Audio-Visual Database of Emotional Speech and Song

- **Where from:** Zenodo, record 1188976 — https://zenodo.org/records/1188976
  (Livingstone & Russo, *PLoS ONE* 13(5): e0196391, 2018).
- **Licence:** **CC BY-NC-SA 4.0** — https://creativecommons.org/licenses/by-nc-sa/4.0/
  Confirmed on the Zenodo record and on the authors' own licence page. A paid commercial licence exists; we do not buy one.
- **What we may do:** use it for research and a non-commercial demo; change it (telephony transform); share the changed
  version only under the same licence and only with attribution.
  **What we may not do:** sell it, use it in a commercial product, or post it under another licence.
- **What to download:** the speech audio only — `Audio_Speech_Actors_01-24.zip` (215 MB, 1,440 clips).
  Do not download the song file or the video files; we do not use them.
- **Speakers:** 24 professional actors, 12 female (even actor IDs) and 12 male (odd actor IDs), North American accent.
- **Labels:** 8 emotions (neutral, calm, happy, sad, angry, fearful, disgust, surprised) at 2 intensities.
  `03-01-05-01-02-01-12.wav`: 3rd number = emotion, 5th = sentence, last = actor.
- **Pile:** **train** only. Acted studio audio at 48 kHz, not phone audio. It teaches the heads; it does not prove the claim.
- **Consent note:** the actors gave written consent for research use and for the public release; the release is the licence above.
  No real debt is discussed; the sentences are neutral.

#### 2.2 CREMA-D — Crowd-sourced Emotional Multimodal Actors Dataset

- **Where from:** GitHub — https://github.com/CheyneyComputerScience/CREMA-D
  Mirror if the clone fails: https://gitlab.com/cs-cooper-lab/crema-d-mirror
  (Cao et al., *IEEE Transactions on Affective Computing* 5(4): 377–390, 2014).
- **Licence:** **ODbL 1.0** for the database, **DbCL 1.0** for the contents
  — https://opendatacommons.org/licenses/odbl/1-0/ and https://opendatacommons.org/licenses/dbcl/1-0/
  This is the one openly licensed, commercially usable set on our list.
- **What we may do:** use, change and share it, including commercially, with attribution.
  Share-alike applies to a derived **database**, not to a model trained on it.
  **What we may not do:** drop the attribution, or claim the clips are ours.
- **What to download:** audio only. The repo uses **Git LFS** (about 7.5 GB for everything).
  A zip download gives stubs, not audio. Take the `AudioWAV` folder; ignore the video and the `.flv`/`.mp3` copies.
  The demographics CSV ships with the dataset and is needed for the age and sex columns.
- **Speakers:** 91 actors (43 female, 48 male), ages 20–74, several ethnic groups. 7,442 clips, 12 sentences.
- **Labels:** 6 emotions (anger, disgust, fear, happy, neutral, sad). `1001_DFA_ANG_XX.wav`: actor 1001, sentence DFA,
  emotion ANG. Age and sex come from the demographics CSV, never from the voice.
- **Pile:** **train**. It is the only set large enough to train the heads and the only one with age and sex per speaker,
  so it also supplies the fairness groups.
- **Consent note:** actors were recruited and coached; crowd workers rated the clips. Consent covers research use and public release.

#### 2.3 TESS — Toronto Emotional Speech Set

- **Where from:** Borealis / U of T Dataverse, DOI 10.5683/SP2/E8H2MF — https://doi.org/10.5683/SP2/E8H2MF
  (Pichora-Fuller & Dupuis, 2020; also on U of T TSpace, handle 1807/24487).
- **Licence:** **CC BY-NC-ND 4.0** — https://creativecommons.org/licenses/by-nc-nd/4.0/
  Confirmed on the Dataverse record.
- **What we may do:** use it unaltered, with attribution, for non-commercial work.
  **What we may not do:** sell it, or share a changed version. **ND is the hard part:** our telephony transform
  (8 kHz, G.711) is a change. So TESS stays inside the team: we transform it to evaluate, we do not publish the
  transformed clips. The numbers are ours; the audio is not.
- **What to download:** `TESS.zip` (268 MB, 2,800 clips).
- **Speakers:** 2 actresses, one 26 and one 64 (OAF = older, YAF = younger). Both female, both trained speakers.
- **Labels:** 7 emotions (anger, disgust, fear, happiness, pleasant surprise, sadness, neutral).
  `OAF_back_angry.wav`: speaker, word, emotion.
- **Pile:** **train**, with a warning: two speakers, one sex. TESS must never be the only set in a pile, or the split
  is one speaker wide. It adds words and an older voice; it does not add speakers.
- **Consent note:** both actresses were recorded for research with consent, and the release is the licence above.

#### 2.4 IEMOCAP — Interactive Emotional Dyadic Motion Capture

- **Where from:** USC SAIL — https://sail.usc.edu/iemocap/iemocap_release.htm
  Request form: https://sail.usc.edu/iemocap/release_form.php · agreement: https://sail.usc.edu/iemocap/Data_Release_Form_IEMOCAP.pdf
- **Licence:** a **signed, non-exclusive, non-transferable academic licence** from USC SAIL. This is not an open licence.
- **What we may do:** internal research only, on the registered project, by people who signed the agreement.
  **What we may not do:** redistribute it or any derivative, use it commercially, or put it in a public repo or a public demo.
  This includes derived audio, crops and re-encodes.
- **Status: not obtained.** The access request was submitted on ______ (date). The reply did not arrive before the
  project deadline, so we did not attempt it again. **Calibration uses RAVDESS/TESS speaker-disjoint subsets and our own
  role-play recordings instead.** The report and the demo say this in one line, so no reader thinks we used IEMOCAP.
- **Speakers:** 10 actors (5 female, 5 male), 5 sessions, about 12 hours, scripted and improvised dialogues.
- **Labels:** categorical (anger, happiness, excitement, sadness, frustration, fear, surprise, other, neutral) plus real
  **valence, activation and dominance** ratings from at least 3 annotators per utterance. It is the only set here with
  genuine dimensional labels, so it would have owned the calibration pile. It did not arrive, so we do without it.
- **Pile:** **none — not used.** The plan was **calibration** only, never train (licence) and never the final test.
  If the data ever arrives, it stays out of the numbers: we do not swap a dataset into a table that is already written.
  What is below is kept for the record.
- **Consent note:** actors signed a consent form for the research collection and the academic release. Redistribution is
  still forbidden, so the consent does not travel with the audio.

#### 2.5 Role-play corpus (ours)

| Dataset | Source | Licence | Allowed use in this project | Split | Consent note | Redistributable? |
| --- | --- | --- | --- | --- | --- | --- |
| Role-play corpus (own recordings) | Recorded by team members, ______ (date range) | Written consent from each actor; internal project use only | Training / calibration / final test / demo | train / calibration / test (speaker-disjoint) | ______ clips, Indian English + Hindi; consent forms signed and on file; no real debt, no real borrower data | Yes, with consent |

**How to read "internal project use only" and "yes, with consent" together.** The consent form decides.
The corpus stays inside the project: we do not upload it to a public dataset site and we do not publish it as a dataset.
One clip may appear in the demo, the report or the repo **only if the speaker ticked that box on the form**.
No names, no phone numbers, no real debt.

- **Where from:** recorded by the team, friends and family. About 150 short calls, borrower channel only,
  Indian English and Hindi.
- **Where the audio lives:** the team Drive folder,
  [GroutX role-play recordings](https://drive.google.com/drive/folders/1CRXIE1ctO1Hg9K5i4hcF9-golf4TN73y?usp=drive_link).
  The clips are **never in Git**. A working copy sits in `data/raw/roleplay/` on one laptop, and `.gitignore` blocks
  it. A WAV at 48 kHz or a phone `.m4a` is accepted as recorded: the pipeline resamples (8 kHz for the ingest,
  16 kHz for the speech-to-text). Do not convert, cut or clean the files by hand.
- **File names:** follow the recording guide: `rp_<speaker>_<language>_<script>_<take>.wav`, for example
  `rp_s03_hi_distress_1.wav`. The language is `en` or `hi` (Hinglish). The script words are `calm`, `angry`, `rising`,
  `distress` and `promise`. The two extra clips are `relative` and `bad_line`, from s03 in English only.
  A second take ends in `_2`. `python -m groutx.roleplay FOLDER` reads these names, converts each clip to 16 kHz mono WAV
  and copies it to `data/raw/roleplay/`. Run it without `--write` first to see the plan. Add `--pad` to fill a clip
  shorter than 30 s with a quiet hiss of static, up to 30 s, so the segment step has seconds to work with. It is off
  by default, and such a clip keeps the note `short` until someone pads it.
- **Status:** **all six speakers are recorded.** s01, s02 and s04–s06 gave 10 scripts each (5 English, 5 Hinglish),
  s03 gave 12 (the 10 plus `relative` and `bad_line`). That is 62 clips in `data/raw/roleplay/`. Target: 150 clips,
  about 40 is a useful minimum.
  Order of work: 1) sign the consent forms, 2) record the calls, 3) put the clips in the manifest, 4) place the speakers
  in their piles. Until every pile has clips, a number that uses the missing pile reads "not measured".
- **Licence:** **our own** — the signed consent forms in `data/consent/`, kept out of Git. No third-party licence applies.
- **What we may do:** use it for training, calibration, the final test and the demo, and show it at the hackathon.
  Share a single clip outside the team **only with the speaker's written consent** — that is the "yes, with consent"
  in the table above. **What we may not do:** upload the corpus to a public dataset site, publish it as a dataset under
  our own licence, or keep it after the competition.
- **Speakers:** 6–10 people. Each speaker goes into **one** pile only, so we need at least 3 speakers per pile.
- **Labels:** emotion, distress level and a commitment rating, from two annotators where possible; Krippendorff's α
  is reported if we have two label sets, otherwise "not attempted".
  The two sheets live in `data/labels/`: `roleplay_labels.csv` has one row per clip (file, speaker, language, scenario,
  needs_human, padded, outcome). `padded` is `yes` when the intake filled a short clip with static; one clip is padded,
  `rp_s03_en_relative_1.wav`. and `roleplay_segments.csv` has one row per moment in a clip (file, start_s, end_s, state,
  distress). The sheet has one row for each of the 62 clips. `python -m groutx.labels` checks both sheets and prints
  the gaps. A person fills `outcome` and the segment times; the tool never writes a label.
- **Pile:** **train + calibration + final test + demo**, speaker-disjoint. It is the only data that matches the
  deployment condition (phone band, real accents, real pauses), so the headline number comes from here. With IEMOCAP
  absent, these clips carry the whole calibration and test story.
  **Condition for the train pile:** three disjoint piles need at least 3 speakers each, so we need **9 or more speakers**
  before a role-play speaker can go to train. With 6–8 speakers the corpus stays in calibration and the final test, and
  RAVDESS/CREMA-D/TESS hold the train pile. Write the real number in the table above when the recordings are done.
- **Consent note:** one page, signed **before** recording: who the speaker is; what is recorded and why; that it is acting
  with no real debt; stored on the team drive only, deleted after the competition; may appear in the demo and the report;
  the speaker may withdraw at any time. Signature and date. A withdrawal deletes the clips and removes the speaker's pile.

### 3. The non-commercial question (must be written down before we rely on it)

Of the public datasets we use, **two of three are non-commercial** (RAVDESS and TESS). The competition rules decide whether that is allowed.
The rules text is **not in this repo**, so this section is a status, not a conclusion.

| Question | Status | What to check |
| --- | --- | --- |
| Do the hackathon rules allow NC-licensed data in a demo? | **unconfirmed** | Read the rules section on data. Look for "public data", "licence", "commercial use". Write the answer here with the date. |
| Do the rules allow ND data at all, if we do not publish the transformed audio? | **unconfirmed** | Same section. Ask the organisers in writing and keep the reply. |
| Does the venue count as a commercial use? | **unconfirmed** | Sponsors and a bank partner read the demo. Assume a judge may ask. |
| Is IEMOCAP acceptable, given no redistribution? | **not applicable** | We did not get it. If it arrives later, the answer is still no for the repo and the demo. |

**Decision rule:** we may use NC data for numbers we report, because we do not sell anything.
We may not put NC or ND audio in a public repo, a public site or a shared zip. Our own role-play clips are the only audio
we are allowed to show. If the rules say otherwise, **CREMA-D alone is enough to train** (ODbL, commercial use allowed),
and the other sets become evaluation only.

### 4. Rules that follow from this section

1. Audio never enters Git. `.gitignore` blocks `*.wav`, `*.flac`, `*.mp3` and `models/`.
2. IEMOCAP is never copied out of `data/raw/iemocap/` and never appears in a screenshot, a video or the demo.
3. Every clip in the manifest carries its `dataset` name, so a licence question can be answered per row.
4. The final test pile is speaker-disjoint from the other two. `tests/` asserts no final-test speaker appears elsewhere.
5. If a dataset is dropped, delete its row here and note the date. A licence file that disagrees with the folder is worse
   than no file.

### 5. Done check for C1

- [x] Every dataset has an entry: name, source, licence, what we may do, speakers, pile, consent note.
- [x] Licence links opened and confirmed (12 Dec 2026).
- [x] NC-competition question written down as a status with a decision rule.
- [x] IEMOCAP written down as **not obtained**: request sent ______ (date), no reply before the deadline.
      Calibration uses RAVDESS/TESS speaker-disjoint subsets and our role-play recordings instead.
- [ ] **Role-play corpus recorded.** Partly: s01–s03 done (30 clips, calibration). Still to record: s04–s06
      (final test). Forms signed: ______. Clips: 30 of 150. Speakers per pile: 3 calibration, 0 final test.

C7 is in. `python -m groutx.asr clip.wav --language en` (or `--language hi`) prints the text for the
audit log. `python -m groutx.asr --batch --language en` writes one sheet per language to `data/asr/`,
and `python -m groutx.asr --wer` scores those sheets against `data/asr/reference.csv` and writes
`data/asr/wer.json` for C12. The model is the open-source Whisper `small` on the CPU: the first run
downloads `small.pt` into `models/whisper/`, and after that `--offline` works. A transcript never
enters the row: the words stay out of the eight columns.

`data/manifest.csv` contains metadata for **4,302 clips**: RAVDESS 1,440, TESS 2,800 and role-play 62. Dataset and speaker
IDs now match the frozen split keys (`RAVDESS/actor_##`, `TESS/OAF`, `TESS/YAF`). The manifest builder also
supports CREMA-D (`CREMA-D/CR_###`) when its audio is present. On this checkout, `data/raw/` is
absent, so these metadata rows do not mean the audio is available. The frozen splits still include
73 CREMA-D training speakers that have no manifest rows here. See `data/README.md` for the split
mapping and missing audio and labels.

Next task: **C5**, the frozen splits, once the role-play batch lands.

## Licence

To be decided.
