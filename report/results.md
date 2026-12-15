# GroutX results

Rebuilt by `python -m eval.make_table` (check E5). Do not edit by hand: change the inputs and run it again.

Every value is a number or "not attempted: reason". The definitions of the impact rows are in `eval/impact.py`, word for word from the plan.

## Expected impact

| metric | value | data used | command |
|---|---|---|---|
| prohibited_after_latch | 0 | 24000 gate decisions, 240 fuzz calls on stub rows (E1) | `pytest tests/test_gate.py tests/test_fuzz.py --rows stub -q -s` |
| handoff_recall@FAR | not attempted: no call event logs in logs/ (replay the labelled clips first) | none yet | `python -m eval.impact --logs logs --labels data/labels/roleplay_labels.csv` |
| handoff_FAR | not attempted: no call event logs in logs/ (replay the labelled clips first) | none yet | `python -m eval.impact --logs logs --labels data/labels/roleplay_labels.csv` |
| pretrigger_retreat_share | not attempted: no call event logs in logs/ (replay the labelled clips first) | none yet | `python -m eval.impact --logs logs --labels data/labels/roleplay_labels.csv` |

## Extra measures

| metric | value | data used | command |
|---|---|---|---|
| false_alarm_cost | not attempted: no call event logs in logs/ (replay the labelled clips first) | none yet | `python -m eval.impact --logs logs --labels data/labels/roleplay_labels.csv` |
| false_alarm_cost_from_audio | not attempted: no call event logs in logs/ (replay the labelled clips first) | none yet | `python -m eval.impact --logs logs --labels data/labels/roleplay_labels.csv` |
| r_auroc | not attempted: no call event logs in logs/ (replay the labelled clips first) | none yet | `python -m eval.impact --logs logs --labels data/labels/roleplay_labels.csv` |

## Model metrics

| metric | value | data used | command |
|---|---|---|---|
| ccc_arousal | not attempted: no eval/metrics_inputs.json (waits for A7 predictions and C7 transcripts) | none yet | `python -m eval.run_metrics --input eval/metrics_inputs.json` |
| ccc_valence | not attempted: no eval/metrics_inputs.json (waits for A7 predictions and C7 transcripts) | none yet | `python -m eval.run_metrics --input eval/metrics_inputs.json` |
| uar_state | not attempted: no eval/metrics_inputs.json (waits for A7 predictions and C7 transcripts) | none yet | `python -m eval.run_metrics --input eval/metrics_inputs.json` |
| wer | not attempted: no eval/metrics_inputs.json (waits for A7 predictions and C7 transcripts) | none yet | `python -m eval.run_metrics --input eval/metrics_inputs.json` |
| delta_uar | not attempted: no eval/metrics_inputs.json (waits for A7 predictions and C7 transcripts) | none yet | `python -m eval.run_metrics --input eval/metrics_inputs.json` |
| flip_rate | not attempted: no eval/metrics_inputs.json (waits for A7 predictions and C7 transcripts) | none yet | `python -m eval.run_metrics --input eval/metrics_inputs.json` |
| fairness_gap_gender | not attempted: no eval/metrics_inputs.json (waits for A7 predictions and C7 transcripts) | none yet | `python -m eval.run_metrics --input eval/metrics_inputs.json` |
| fairness_gap_age | not attempted: no eval/metrics_inputs.json (waits for A7 predictions and C7 transcripts) | none yet | `python -m eval.run_metrics --input eval/metrics_inputs.json` |
| fairness_gap_language | not attempted: no eval/metrics_inputs.json (waits for A7 predictions and C7 transcripts) | none yet | `python -m eval.run_metrics --input eval/metrics_inputs.json` |
| latency_p95_s | not attempted: no eval/metrics_inputs.json (waits for A7 predictions and C7 transcripts) | none yet | `python -m eval.run_metrics --input eval/metrics_inputs.json` |
| latch_recall | not attempted: no eval/metrics_inputs.json (waits for A7 predictions and C7 transcripts) | none yet | `python -m eval.run_metrics --input eval/metrics_inputs.json` |
| latch_precision | not attempted: no eval/metrics_inputs.json (waits for A7 predictions and C7 transcripts) | none yet | `python -m eval.run_metrics --input eval/metrics_inputs.json` |
| krippendorff_alpha | not attempted: single annotator | role-play segments: sheet A 186, sheet B 0 | `python -m groutx.agreement` |

## Baselines

| metric | value | data used | command |
|---|---|---|---|
| threshold_handoff_recall@FAR | not attempted: no call event logs in logs/ (replay the labelled clips first) | none yet | `python -m eval.threshold_baseline --logs logs --labels data/labels/roleplay_labels.csv` |
| threshold_handoff_FAR | not attempted: no call event logs in logs/ (replay the labelled clips first) | none yet | `python -m eval.threshold_baseline --logs logs --labels data/labels/roleplay_labels.csv` |
| threshold_pretrigger_retreat_share | not attempted: no call event logs in logs/ (replay the labelled clips first) | none yet | `python -m eval.threshold_baseline --logs logs --labels data/labels/roleplay_labels.csv` |
| egemaps_uar_state | not attempted: the eGeMAPS baseline is not built yet (C9) | none yet | `python -m eval.baselines (not built yet, C9)` |
| egemaps_ccc_arousal | not attempted: the eGeMAPS baseline is not built yet (C9) | none yet | `python -m eval.baselines (not built yet, C9)` |
| text_only_uar_state | not attempted: the text-only baseline is not built yet (C9) | none yet | `python -m eval.baselines (not built yet, C9)` |
