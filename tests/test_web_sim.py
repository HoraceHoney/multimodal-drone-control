"""Smoke test for WebSimEngine + HTTP endpoints."""

from __future__ import annotations

import time

from main import load_config
from web_sim import WebSimEngine


def test_web_sim_engine_sumo_commands() -> None:
    cfg = load_config("config/default.yaml")
    engine = WebSimEngine(cfg=cfg, use_sumo=True, num_obstacles=8, seed=42)
    engine.start()
    try:
        time.sleep(0.3)
        r1 = engine.handle_ui_command({"type": "voice", "text": "aero takeoff"})
        assert r1["ok"] is True
        time.sleep(0.15)
        r2 = engine.handle_ui_command({"type": "sign", "sign": "PEACE"})
        assert r2["ok"] is True
        time.sleep(0.3)
        snap = engine.latest_snapshot
        assert snap["state"] == "FOLLOW_TARGET"
        assert len(snap["obstacles"]) == 8
        assert len(snap["fpv_jpg"]) > 100
        if engine.nav_policy is not None:
            assert snap["nav_mode"] == "PyTorch NavPolicyMLP"
            toggled = engine.handle_ui_command({"type": "action", "action": "TOGGLE_NAV_MODE"})
            assert toggled["ok"] is True
        w_res = engine.handle_ui_command({"type": "action", "action": "TOGGLE_WIND"})
        assert w_res["ok"] is True
        wea_res = engine.handle_ui_command({"type": "action", "action": "CYCLE_WEATHER"})
        assert wea_res["ok"] is True and "DUSK" in wea_res["msg"]
    finally:
        engine.stop()
