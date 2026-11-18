"""Tests for scripts/vla_dashboard.py.

Pure data/figure/CLI helpers are imported directly (no `dash` import at
module scope in vla_dashboard.py -- that's deferred into build_layout/
register_callbacks/main() specifically so this module stays importable and
testable even on a machine without `dash` installed). A handful of tests
exercise the real Dash app construction (layout + callback registration)
against a fake RoverTelemetryClient, with pytest.importorskip("dash") so
they skip cleanly rather than failing hard if dash isn't present.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

MODULE_PATH = ROOT / "scripts" / "vla_dashboard.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("vla_dashboard", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


vd = _load_module()


def _entry(timestamp, **overrides):
    base = {
        "timestamp": timestamp, "step": int(timestamp), "instruction": "find the red shoe",
        "raw_v": 0.1, "raw_omega": 0.05, "safe_v": 0.1, "safe_omega": 0.05, "safety_reason": "ok",
        "inference_latency_ms": 300.0, "left_velocity_turns_s": 1.0, "right_velocity_turns_s": 1.0,
        "camera_age_s": 0.02, "state_age_s": 0.01, "observation_to_command_age_s": 0.03,
        "deadman_enabled": True, "control_state": "armed", "warmup_good_count": 5, "warmup_required_count": 5,
        "action_execution_mode": "receding_horizon", "inference_in_flight": False, "chunk_generation": 1,
        "instruction_generation": 0, "chunk_observation_timestamp": timestamp - 0.1,
        "chunk_created_timestamp": timestamp - 0.05, "plan_age_s": 0.1, "action_index": 0, "horizon_actions": 3,
        "buffer_remaining": 2, "buffer_empty": False, "raw_chunk_v": 0.1, "raw_chunk_omega": 0.05,
        "gained_v": 0.1, "gained_omega": 0.05, "deadband_v": 0.1, "deadband_omega": 0.05,
        "filtered_v": 0.1, "filtered_omega": 0.05,
    }
    base.update(overrides)
    return base


# =============================================================================
# CLI
# =============================================================================


def test_build_arg_parser_defaults():
    args = vd.build_arg_parser().parse_args(["--rover-host", "192.168.1.42"])
    assert args.rover_host == "192.168.1.42"
    assert args.rover_port == vd.DEFAULT_ROVER_PORT
    assert args.dashboard_host == vd.DEFAULT_DASHBOARD_HOST
    assert args.dashboard_port == vd.DEFAULT_DASHBOARD_PORT
    assert args.history_seconds == vd.DEFAULT_HISTORY_SECONDS
    assert args.save_csv is None


def test_rover_host_is_required():
    with pytest.raises(SystemExit):
        vd.build_arg_parser().parse_args([])


def test_validate_args_rejects_bad_ports():
    args = vd.build_arg_parser().parse_args(["--rover-host", "h", "--rover-port", "0"])
    assert any("rover-port" in e for e in vd.validate_args(args))
    args = vd.build_arg_parser().parse_args(["--rover-host", "h", "--dashboard-port", "99999"])
    assert any("dashboard-port" in e for e in vd.validate_args(args))


def test_validate_args_rejects_non_positive_history_seconds():
    args = vd.build_arg_parser().parse_args(["--rover-host", "h", "--history-seconds", "0"])
    assert any("history-seconds" in e for e in vd.validate_args(args))


def test_validate_args_accepts_defaults():
    args = vd.build_arg_parser().parse_args(["--rover-host", "h"])
    assert vd.validate_args(args) == []


def test_no_rover_ip_hardcoded_as_a_default():
    # "Do NOT hardcode a rover IP address" -- --rover-host has no default at
    # all (argparse requires it explicitly).
    for action in vd.build_arg_parser()._actions:
        if action.dest == "rover_host":
            assert action.required is True
            assert action.default is None


# =============================================================================
# compute_safety_counts
# =============================================================================


def test_compute_safety_counts_tallies_known_reasons():
    history = [
        _entry(1.0, safety_reason="ok"), _entry(2.0, safety_reason="ok"),
        _entry(3.0, safety_reason="stale_data"), _entry(4.0, safety_reason="deadman_released"),
        _entry(5.0, safety_reason="emergency_stop"), _entry(6.0, safety_reason="invalid_output"),
    ]
    counts = vd.compute_safety_counts(history)
    assert counts["ok"] == 2
    assert counts["stale_data"] == 1
    assert counts["deadman_released"] == 1
    assert counts["emergency_stop"] == 1
    assert counts["invalid_output"] == 1


def test_compute_safety_counts_handles_unknown_reason():
    counts = vd.compute_safety_counts([_entry(1.0, safety_reason="something_new")])
    assert counts["other"] == 1


def test_compute_safety_counts_empty_history():
    counts = vd.compute_safety_counts([])
    assert counts["ok"] == 0


# =============================================================================
# row_from_telemetry / --save-csv schema
# =============================================================================


def test_row_from_telemetry_matches_csv_fields_exactly():
    telemetry = _entry(1.0)
    telemetry.update(type="telemetry", protocol_version=1, session_id="abc", message_sequence=5)
    row = vd.row_from_telemetry(telemetry)
    assert set(row) == set(vd.CSV_FIELDS)
    assert "type" not in row and "session_id" not in row and "message_sequence" not in row


def test_open_csv_logger_writes_header(tmp_path):
    path = tmp_path / "out.csv"
    handle, writer = vd.open_csv_logger(path)
    writer.writerow(vd.row_from_telemetry(_entry(1.0)))
    handle.close()
    content = path.read_text()
    assert content.splitlines()[0].split(",") == list(vd.CSV_FIELDS)


# =============================================================================
# figure builders -- must not raise on empty/sparse/None-containing history
# =============================================================================


ALL_CHART_BUILDERS = (
    "build_motion_chart", "build_angular_chart", "build_wheel_chart",
    "build_timing_chart", "build_chunk_generation_chart", "build_action_buffer_chart",
)


def test_chart_builders_handle_empty_history():
    pytest.importorskip("plotly")
    for name in ALL_CHART_BUILDERS:
        getattr(vd, name)([])  # must not raise


def test_chart_builders_handle_missing_fields_as_none():
    pytest.importorskip("plotly")
    history = [_entry(1.0, raw_v=None, plan_age_s=None, chunk_generation=None)]
    for name in ALL_CHART_BUILDERS:
        getattr(vd, name)(history)  # must not raise


def test_chart_builders_accept_both_themes():
    pytest.importorskip("plotly")
    history = [_entry(1.0)]
    for name in ALL_CHART_BUILDERS:
        for theme in ("light", "dark"):
            fig = getattr(vd, name)(history, theme)
            assert fig.layout.paper_bgcolor == vd.THEME_COLORS[theme]["surface"]


def test_no_chart_builder_uses_a_second_y_axis():
    """Dual-axis charts are this skill's #1 anti-pattern (an arbitrary
    alignment between two unrelated scales) -- chunk_generation (an
    unbounded, session-long counter) was deliberately split into its own
    chart instead of being overlaid on action_index/buffer_remaining's
    bounded 0..horizon scale."""
    pytest.importorskip("plotly")
    history = [_entry(1.0)]
    for name in ALL_CHART_BUILDERS:
        fig = getattr(vd, name)(history)
        assert "yaxis2" not in fig.layout.to_plotly_json()


def test_motion_chart_contains_raw_and_safe_v_traces():
    pytest.importorskip("plotly")
    history = [_entry(1.0, raw_v=0.2, safe_v=0.15), _entry(2.0, raw_v=0.3, safe_v=0.25)]
    fig = vd.build_motion_chart(history)
    names = {trace.name for trace in fig.data}
    assert names == {"raw_v", "safe_v"}
    assert list(fig.data[0].y) == [0.2, 0.3]


def test_timing_chart_scales_ages_to_milliseconds():
    pytest.importorskip("plotly")
    history = [_entry(1.0, camera_age_s=0.123)]
    fig = vd.build_timing_chart(history)
    camera_trace = next(t for t in fig.data if t.name == "camera_age_ms")
    assert camera_trace.y[0] == pytest.approx(123.0)


def test_chunk_generation_chart_has_no_legend_for_its_single_series():
    pytest.importorskip("plotly")
    fig = vd.build_chunk_generation_chart([_entry(1.0)])
    assert fig.layout.showlegend is False


def test_action_buffer_chart_has_legend_for_two_series():
    pytest.importorskip("plotly")
    fig = vd.build_action_buffer_chart([_entry(1.0)])
    assert fig.layout.showlegend is True
    assert {t.name for t in fig.data} == {"action_index", "buffer_remaining"}


def test_series_lines_use_fixed_categorical_colors_not_plotly_defaults():
    pytest.importorskip("plotly")
    colors = vd.THEME_COLORS["light"]
    fig = vd.build_motion_chart([_entry(1.0)], "light")
    raw_trace = next(t for t in fig.data if t.name == "raw_v")
    safe_trace = next(t for t in fig.data if t.name == "safe_v")
    assert raw_trace.line.color == colors["s2"]
    assert safe_trace.line.color == colors["s1"]


def test_gridlines_are_solid_never_dashed():
    pytest.importorskip("plotly")
    fig = vd.build_motion_chart([_entry(1.0)])
    assert fig.layout.xaxis.griddash in (None, "solid")
    assert fig.layout.yaxis.griddash in (None, "solid")


# =============================================================================
# format helpers
# =============================================================================


def test_format_connection_badge():
    assert vd.format_connection_badge(vd.CONNECTION_STATE_CONNECTED) == "CONNECTED"
    assert vd.format_connection_badge(vd.CONNECTION_STATE_STALE) == "STALE"
    assert vd.format_connection_badge(vd.CONNECTION_STATE_DISCONNECTED) == "DISCONNECTED"


def test_format_inference_status_with_no_data():
    assert "no data" in vd.format_inference_status(None)


def test_format_inference_status_with_telemetry():
    text = vd.format_inference_status(_entry(1.0, action_execution_mode="receding_horizon", inference_in_flight=True, chunk_generation=7))
    assert "receding_horizon" in text
    assert "True" in text
    assert "7" in text


def test_connection_badge_variant_maps_every_state_to_a_reserved_status_class():
    assert vd.connection_badge_variant(vd.CONNECTION_STATE_CONNECTED) == "good"
    assert vd.connection_badge_variant(vd.CONNECTION_STATE_STALE) == "warning"
    assert vd.connection_badge_variant(vd.CONNECTION_STATE_DISCONNECTED) == "critical"


def test_safety_badge_variant_reserves_critical_for_invalid_output_only():
    assert vd.safety_badge_variant("ok") == "good"
    assert vd.safety_badge_variant("stale_data") == "warning"
    assert vd.safety_badge_variant("invalid_output") == "critical"
    # Ordinary safe states (operator released deadman, dry-run/shutdown zero)
    # are deliberately NOT alarming -- status color stays meaningful.
    assert vd.safety_badge_variant("deadman_released") == "neutral"
    assert vd.safety_badge_variant("emergency_stop") == "neutral"
    assert vd.safety_badge_variant(None) == "neutral"


def test_format_metric_handles_none_bool_float_int():
    assert vd.format_metric(None) == "n/a"
    assert vd.format_metric(True) == "yes"
    assert vd.format_metric(False) == "no"
    assert vd.format_metric(0.123456, digits=3) == "0.123"
    assert vd.format_metric(3, digits=0) == "3"


def test_format_metric_applies_suffix():
    assert vd.format_metric(1.5, suffix=" m/s") == "1.500 m/s"


def test_build_safety_badges_always_shows_ok_even_at_zero():
    pytest.importorskip("dash")
    badges = vd.build_safety_badges(vd.compute_safety_counts([]))
    assert len(badges) == 1  # only "ok" (at 0) survives an empty history


def test_build_safety_badges_includes_nonzero_categories():
    pytest.importorskip("dash")
    counts = vd.compute_safety_counts([
        _entry(1.0, safety_reason="ok"), _entry(2.0, safety_reason="stale_data"),
        _entry(3.0, safety_reason="invalid_output"),
    ])
    badges = vd.build_safety_badges(counts)
    assert len(badges) == 3  # ok, stale, invalid -- deadman/emergency_stop stay hidden at 0


# =============================================================================
# Dash app construction smoke tests (skip cleanly without `dash`)
# =============================================================================


def test_build_layout_does_not_require_a_running_server():
    dash = pytest.importorskip("dash")
    layout = vd.build_layout(history_seconds=30.0)
    assert layout is not None


def test_build_layout_honors_poll_interval_and_initial_theme():
    pytest.importorskip("dash")
    layout = vd.build_layout(history_seconds=30.0, poll_interval_ms=777, initial_theme="light")
    assert getattr(layout, "data-theme") == "light"

    def _find(node, target_id):
        if getattr(node, "id", None) == target_id:
            return node
        for child in getattr(node, "children", None) or []:
            if not hasattr(child, "id") and not hasattr(child, "children"):
                continue
            found = _find(child, target_id)
            if found is not None:
                return found
        return None

    interval = _find(layout, "poll-interval")
    assert interval is not None and interval.interval == 777
    store = _find(layout, "theme-store")
    assert store is not None and store.data == "light"


def test_register_callbacks_against_a_fake_client():
    dash = pytest.importorskip("dash")
    from dash import Dash

    class FakeClient:
        def get_snapshot(self):
            from vla.telemetry_socket import TelemetrySnapshot

            return TelemetrySnapshot(
                connection_state="connected", latest_telemetry=_entry(1.0), latest_status=None,
                last_ack=None, history=[_entry(1.0)], session_id="s1",
            )

        def send_set_instruction(self, instruction):
            self.sent = instruction
            return "req-1"

    app = Dash(__name__)
    app.layout = vd.build_layout(history_seconds=30.0)
    fake = FakeClient()
    vd.register_callbacks(app, fake)  # must not raise
    assert app.callback_map  # at least the two callbacks got registered


def test_dashboard_cannot_send_velocity_or_deadman_commands():
    """The dashboard's ONLY outbound message type is set_instruction
    (Part 7) -- confirmed by reading every call to client.send_* across
    this module's source rather than trusting a docstring claim."""
    import inspect

    source = inspect.getsource(vd)
    for forbidden in ("send_set_velocity", "send_cmd_vel", "send_deadman", "send_set_max_velocity"):
        assert forbidden not in source
    assert "send_set_instruction" in source
