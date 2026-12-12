# Dataset Licences — verified for Perfios "Agentic AI in BFSI" hackathon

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
- **Split structure**: 24 actors (12F, 12M), 7 emotions × 2 intensity levels × 2 statements each

## CREMA-D (Crowd-sourced Emotional Multimodal Actors Dataset)
- **Source**: <https://github.com/CheyneyComputerScience/CREMA-D>
- **License**: Open Database License (ODbL) v1.0 for the database; Database Contents License
  (DbCL) v1.0 for individual audio files. Attribution required; share-alike on database
  modifications; no redistribution of original contents without same licence.
- **Terms**: Free for research and commercial use with attribution; derivative databases must
  also be ODbL; original audio files must carry the DbCL attribution.
- **Size**: 7,442 clips from 91 actors (48M, 43F), 12 sentences × 6 emotions × 4 intensity levels,
  16 kHz, mono WAV

## TESS (Toronto Emotional Speech Set)
- **Source**: <https://doi.org/10.5683/SP2/E8H2MF> (U of T Dataverse); also via Kaggle
- **License**: Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)
- **Terms**: Free for non-commercial research with attribution; no derivative works (ND).
- **Citation**: Pichora-Fuller, M. K.; Dupuis, K. (2020) Toronto emotional speech set (TESS).
  doi:10.5683/SP2/E8H2MF.
- **Size**: 2,800 stimuli from 2 actresses, 7 emotions (anger, disgust, fear, happiness,
  pleasant surprise, sadness, neutral), NU-6 carrier phrase

## IEMOCAP (Interactive Emotional Dyadic Motion Capture)
- **Source**: <https://sail.usc.edu/iemocap/iemocap_release.htm>
- **License**: USC SAIL academic license — requires individually signed release form.
  Not freely downloadable; for internal research purposes only; no commercial use; no redistribution.
- **Terms**: Must request access via electronic release form at least 3–5 days before use.
  Login details emailed to academic email only. No public posting or redistribution.
- **Size**: 10,039 segmented utterances from 10 actors (5F, 5M), scripted + improvised dyadic
  sessions, 5 emotions (happiness, sadness, anger, frustration, neutral), 4 sessions per actor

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