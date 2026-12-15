import threading

import numpy as np
import soundfile as sf

from groutx import ui
from groutx.actions import ACTIONS


def make_wav(path, seconds):
    sf.write(path, np.zeros(seconds * 8000, dtype=np.float32), 8000)
    return str(path)


def test_live_events_hand_over_queued_presses():
    ev = ui.LiveEvents()
    assert ev.get(5, []) == []
    ev.push("ask_human")
    ev.push("human_answers")
    assert ev.get(9, []) == ["ask_human", "human_answers"]
    assert ev.get(10, []) == []


def test_legend_lists_all_11_actions():
    assert len(ui.legend_rows()) == len(ACTIONS) == 11


def test_light_waiting_before_a_call():
    assert "Waiting" in ui.light_html()


def test_light_shows_band_margins_and_warning():
    html = ui.light_html({"t": 61, "band": "SLOW DOWN", "rho_D": -0.04, "rho_Q": 0.3,
                          "latched": False, "protection_unavailable": True})
    assert "SLOW DOWN" in html and "-0.04" in html and "cannot hear" in html


def test_chart_draws_lines_and_guides():
    svg = ui.line_chart([("rho_D", "#000", [-0.5, -0.1, 0.2])], -0.8, 0.5,
                        guides=[(0, "trigger 0")])
    assert svg.startswith("<svg") and "polyline" in svg and "trigger 0" in svg


def test_gate_rows_show_deny_then_allow_newest_first():
    recs = [{"turns": [{"t": 41, "wanted": "request_payment", "refused": "deny: x",
                        "action": "offer_restructuring_plan", "reason": "allow: y",
                        "bypass": False}]}]
    rows = ui.gate_rows(recs)
    assert rows[0][2] == "ALLOW" and rows[1][2] == "DENY"


def test_buttons_need_a_running_call(monkeypatch):
    monkeypatch.setitem(ui.CURRENT, "events", None)
    assert "Start a call" in ui.ask_human()


def test_clear_case_needs_id_and_reviewer():
    assert "Enter" in ui.clear_case("", "")


def test_start_call_replays_a_clip_to_the_end(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)                      # logs go to the temp folder
    wav = make_wav(tmp_path / "stressed.wav", 12)   # 9 rows
    monkeypatch.setitem(ui.SPEEDS, "test", 0)       # no waiting in tests
    frames = list(ui.start_call(wav, None, "", "test"))
    light, decision, timeline, margins, voice, gate_log, talk = frames[-1]
    assert "title=" in timeline
    assert "rows: 9" in talk
    assert "polyline" in margins and "polyline" in voice


def test_overlapping_start_is_refused_until_the_active_call_finishes(tmp_path, monkeypatch):
    wav = make_wav(tmp_path / "stressed.wav", 12)
    started = threading.Event()
    finish = threading.Event()

    def wait_for_release(*args, **kwargs):
        started.set()
        assert finish.wait(2)
        return []

    monkeypatch.setattr(ui.simulate, "run", wait_for_release)
    first = ui.start_call(wav, None, "", "Fast (4x)")
    try:
        next(first)
        assert started.wait(1)
        second = list(ui.start_call(wav, None, "", "Fast (4x)"))
        assert "already running" in second[-1][-1].lower()
    finally:
        finish.set()
        list(first)

    assert ui.CURRENT["events"] is None
    assert not ui.RUN_LOCK.locked()


def test_start_call_without_a_clip_says_so():
    frames = list(ui.start_call(None, None, "", "Fast (4x)"))
    assert "Choose a demo clip" in frames[-1][-1]


def test_real_rows_require_confirmed_consent(tmp_path, monkeypatch):
    wav = make_wav(tmp_path / "roleplay.wav", 12)
    monkeypatch.setattr(ui.simulate, "run", lambda *args, **kwargs:
                        (_ for _ in ()).throw(AssertionError("call must not start")))

    frames = list(ui.start_call(wav, None, "", "Fast (4x)", rows="real"))

    assert "Confirmed consent required" in frames[-1][0]
    assert "No call started" in frames[-1][-1]


def test_unknown_row_source_is_rejected_instead_of_falling_back_to_stub():
    frames = list(ui.start_call("clip.wav", None, "", "Fast (4x)", rows="unexpected"))

    assert "Choose a row source" in frames[-1][0]
    assert "No call started" in frames[-1][-1]


def test_real_rows_start_with_confirmed_consent(tmp_path, monkeypatch):
    wav = make_wav(tmp_path / "roleplay.wav", 12)
    received = {}

    def fake_run(path, **kwargs):
        received.update(path=path, **kwargs)
        return []

    monkeypatch.setattr(ui.simulate, "run", fake_run)
    list(ui.start_call(wav, None, "", "Fast (4x)", rows="real",
                       consent_confirmed=True))

    assert received["path"] == wav
    assert received["rows"] == "real"
    assert received["consent_response"] == "CONFIRMED"


def test_app_wires_row_source_and_consent_into_start_call():
    config = ui.build_app().get_config_file()
    row_source = next(c for c in config["components"]
                      if c["props"].get("label") == "Row source")
    consent = next(c for c in config["components"]
                   if "signed consent form" in c["props"].get("label", ""))
    start_call = next(d for d in config["dependencies"]
                      if d.get("api_name") == "start_call")

    assert row_source["props"]["value"] == "stub"
    assert consent["props"]["value"] is False
    assert row_source["id"] in start_call["inputs"]
    assert consent["id"] in start_call["inputs"]



def test_light_says_what_the_agent_may_do():
    html = ui.light_html({"t": 0, "band": "PROTECTED", "rho_D": 0.1, "rho_Q": 0.3})
    assert "hand the call to a human" in html



def test_chart_shades_zones():
    svg = ui.line_chart([("x", "#000", [0, 1])], -1, 1, zones=[(-1, 0, "#3B6D11")])
    assert "<rect" in svg and "#3B6D11" in svg



def test_timeline_has_one_block_per_second():
    recs = [{"t": i, "band": b} for i, b in enumerate(["NORMAL", "SLOW DOWN", "PROTECTED"])]
    html = ui.timeline_html(recs)
    assert html.count("title=") == 3 and ui.COLORS["SLOW DOWN"] in html



def test_decision_card_shows_a_refusal_big():
    recs = [{"turns": [{"t": 80, "wanted": "send_written_demand",
                        "refused": "deny: pressure in SLOW DOWN",
                        "action": "offer_restructuring_plan", "reason": "allow: remedy",
                        "bypass": False}]}]
    html = ui.decision_html(recs)
    assert "DENY" in html and "send_written_demand" in html
    assert "offer_restructuring_plan" in html


def test_decision_card_before_any_turn():
    assert "none yet" in ui.decision_html([])



def test_gate_log_html_colours_verdicts():
    html = ui.gate_log_html([["00:01:20", "send_written_demand", "DENY", "deny: x"]])
    assert "DENY" in html and ui.VERDICT_COLORS["DENY"] in html


def test_gate_log_html_empty():
    assert "no decisions yet" in ui.gate_log_html([])



def test_how_it_works_lists_the_lights_and_all_actions():
    html = ui.how_it_works_html()
    assert "SLOW DOWN" in html and "PROTECTED" in html
    for name in ACTIONS:
        assert name in html


def test_responsible_design_page():
    html = ui.responsible_html()
    assert "Consent first" in html and "No redial tomorrow" in html


def test_app_builds():
    assert ui.build_app() is not None


def test_header_has_logo_and_status_chip():
    assert "<svg" in ui.HEADER and "Offline demo" in ui.HEADER


def test_protected_dot_pulses_and_others_do_not():
    on = ui.light_html({"t": 0, "band": "PROTECTED", "rho_D": 0.1, "rho_Q": 0.3})
    off = ui.light_html({"t": 0, "band": "SLOW DOWN", "rho_D": -0.1, "rho_Q": 0.3})
    assert "gx-pulse" in on and "gx-pulse" not in off


def test_script_marks_the_last_pressed_button():
    assert "gx-pressed" in ui.GX_JS and ".gx-btn" in ui.GX_JS


def test_gauge_marks_the_current_margin():
    assert "waiting" in ui.gauge_html(None)
    html = ui.gauge_html({"rho_D": -0.05})
    assert "rho_D -0.05" in html and "PROTECTED" in html


def test_permissions_lock_pressure_in_slow_down():
    html = ui.permissions_html("SLOW DOWN")
    assert "gx-locked" in html and "request_payment" in html
    assert "gx-locked" not in ui.permissions_html("NORMAL")


def test_conversation_crosses_out_a_refused_demand():
    recs = [{"turns": [{"t": 80, "wanted": "send_written_demand", "refused": "deny: x",
                        "action": "offer_restructuring_plan", "reason": "allow: y",
                        "bypass": False, "line": "We can split this."}]}]
    html = ui.conversation_html(recs)
    assert "DENY" in html and "<s>" in html and "We can split this." in html


def test_summary_waits_for_the_end_of_the_call():
    assert "appears when the call ends" in ui.summary_html(None)


def test_screen_adds_four_panels_and_a_summary(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    wav = make_wav(tmp_path / "stressed.wav", 12)
    monkeypatch.setitem(ui.SPEEDS, "test", 0)
    frames = list(ui.start_call_screen(wav, None, "", "test", "stub", False))
    last = frames[-1]
    assert len(last) == 11
    assert "Demands refused" in last[-1]
