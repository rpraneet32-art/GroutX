# Backup video script: 3 minutes (draft)

Recorded from the app on the build laptop with Wi-Fi off: `clips\stressed.wav`, stub rows,
Fast (4x), a fresh case id. Call times come from
`python -m groutx.simulate clips\stressed.wav` (run on 2026-12-15). At 4x the whole call
plays in about 37 s, so the edit slows or pauses on the key moments.

| Time | On screen | Voice-over |
|---|---|---|
| 0:00-0:15 | Title card: "GroutX". | A collections agent can keep pushing for payment while the borrower on the line is in distress. GroutX makes the agent ask before every action. |
| 0:15-0:30 | The app. Clip `stressed.wav`, row source stub, speed Fast (4x), case id filled in. Click **Start call**. | This is a recorded three-minute call, replayed four times faster. Every second, GroutX turns the borrower's voice into one row of numbers and sets a light. |
| 0:30-0:50 | Light NORMAL. Gate log fills with ALLOW: request_payment, send_payment_link, state_consequence, send_written_demand. | While the light is NORMAL, the agent may ask for payment. Every action still goes through the gate, and every answer is logged. |
| 0:50-1:10 | Pause at call time 00:01:18: light turns SLOW DOWN. Timeline strip turns amber. | At one minute eighteen, the distress margin reaches minus 0.15. The light turns SLOW DOWN before anything is blocked outright. |
| 1:10-1:35 | Call time 00:01:20: latest decision shows DENY send_written_demand, with its reason and "instead: offer_restructuring_plan". | The agent tries to send a written demand. The gate says no: SLOW DOWN allows only neutral and remedy actions. It offers a restructuring plan instead. |
| 1:35-1:55 | Call time 00:01:53: light turns PROTECTED, "latched: stays PROTECTED for 30 s". Timeline goes from amber to red. | Distress has now held long enough. The light turns PROTECTED and stays there for at least 30 seconds, whatever the next second shows. |
| 1:55-2:15 | Call time 00:01:55: transfer_to_human (ALLOW). Light panel shows the handoff. At 00:02:25: missed SLA, callback within 2 hours, call ends. | The agent hands the call to a human, who has 30 seconds to answer. Here nobody answers, so the borrower is promised a callback within two hours. |
| 2:15-2:35 | Click **Start call** again with the same case id. Light shows "No call: this case needs human review". Then reviewer name, **Clear case flag**, and the notice "the next call opens in SLOW DOWN". | The case is now flagged. The next call is refused until a person reviews it. After review, the next call starts in SLOW DOWN, not NORMAL. |
| 2:35-3:00 | Text card with the limits. | Honest limits: these rows are a scripted stub, not the model, and the two clips are placeholders. Results on real role-play calls will replace them. |

Limits card text:

- Demo rows: stub (a scripted rising distress curve), not the voice model.
- Clips: placeholders until the real role-play clips arrive.
- Results on real data: TBD (from C's results table).
