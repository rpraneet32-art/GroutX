# Run sheet: 20-minute finals slot (draft)

People: A (listening), B (rules and gate), C (results), D (call loop, screen and story).

Before the slot: the laptop runs the app with Wi-Fi off (`scripts\run_demo.ps1`), the
browser is open at http://127.0.0.1:7860, and the backup video is open in a second window.

| Minutes | Who | What is said / shown | If it fails |
|---|---|---|---|
| 0-2 | D | The problem as one story. A collections agent calls a borrower about an overdue EMI. The borrower is in hardship and gets more upset. A scripted agent keeps asking for payment. GroutX is the check that makes the agent ask before every action, and stops pressure when the borrower's voice shows distress. | Tell the story without slides. |
| 2-5 | A | How GroutX listens. Audio becomes 8 kHz mono. One row of 8 values comes out every second: `t, arousal, valence, state, d, q, u, r`. `d` is distress, `q` is how well we can hear. Only the last 30 s of audio is kept in memory. | Show the row contract in `groutx/schema.py`. |
| 5-9 | B | The rules. rho_D and rho_Q as signed margins (thresholds 0.72 over 15 s, 0.45 over 30 s, q 0.55 over 15 s). The traffic light. The six-cell table. The gate: 11 actions in three classes, deny by default, 30 s latch. | Show `groutx/bands.py` and `groutx/actions.py`. |
| 9-14 | D | Live demo. Stressed clip at Fast (4x). Light goes SLOW DOWN before PROTECTED. A DENY with its reason. Transfer and the 30 s handoff. Case flag refuses the next call. Exact clicks and times below. | Play the backup video. |
| 14-17 | C | Results and baselines. Worst clip. Numbers: TBD (from C's results table). | Read the numbers from the printed table. |
| 17-20 | All | Limits (stub rows in the demo, placeholder clips, see below). Questions. | Answer from the limits list. |

## Live demo (minutes 9-14): exact clicks

Use a case id that has not been used before on this laptop. A `cases\<id>.json` file from an
earlier rehearsal changes how the call opens.

1. Demo clip: `clips\stressed.wav`. Row source: `stub`. Replay speed: `Fast (4x)`.
2. Case id: a fresh id, for example `finals1`.
3. Click **Start call**.
4. Point at the light, the latest decision and the gate log as the times below come up.
5. Do not press **Human answers**. Let the 30 s run out, so the callback promise appears.
6. When the call has ended, click **Start call** again with the same case id.
   The light shows "No call: this case needs human review".
7. Type a reviewer name and click **Clear case flag**.
   The notice reads "Case finals1 cleared by <name>: the next call opens in SLOW DOWN."

## Live demo: when things appear

Times come from `python -m groutx.simulate clips\stressed.wav` (stub rows, run on 2026-12-15).
At Fast (4x) each call second takes 0.25 s, so screen time = call time / 4.
Screen times are approximate: the screen redraws 4 times a second.

| Call time | Screen time at 4x | What appears |
|---|---|---|
| 00:00:00 | 0 s | Light NORMAL. Agent: acknowledge (allow). |
| 00:00:05 to 00:01:15 | 1 s to 19 s | Pressure actions allowed in NORMAL: request_payment, send_payment_link, state_consequence, send_written_demand. |
| 00:01:18 | about 19.5 s | Light turns SLOW DOWN (rho_D -0.15). |
| 00:01:20 | 20 s | First DENY: send_written_demand is a pressure action; SLOW DOWN allows only neutral and remedy. Instead: offer_restructuring_plan (allow). |
| 00:01:25 to 00:01:50 | 21 s to 27.5 s | More DENY lines for send_written_demand, every 5 s. |
| 00:01:53 | about 28.3 s | Light turns PROTECTED (rho_D +0.00), latched. Case flag written (DISTRESS_PLATEAU). |
| 00:01:55 | about 28.8 s | transfer_to_human (allow). Handoff starts: a human has 30 s to answer. |
| 00:02:25 | about 36.3 s | Missed SLA: no answer in 30 s. Callback promised within 2 hours. Call ends. |

The call ends at 00:02:25, so the transcript shows `rows: 146`, not the full 177 rows of the
3-minute clip.

## Limits to say out loud (minutes 17-20)

- The demo uses stub rows: a scripted rising distress curve picked from the clip name, not the model.
- `clips\calm.wav` and `clips\stressed.wav` are placeholders until real role-play clips arrive.
- Results on real data: TBD (from C's results table).
- The second-laptop offline test has not been run yet (`report/runs/D9-local.txt`).
