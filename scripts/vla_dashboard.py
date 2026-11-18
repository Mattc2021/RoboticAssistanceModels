"""Remote live-monitoring dashboard for the physical SmolVLA rover.

Runs on a SEPARATE computer from the Jetson. Connects over a plain TCP
socket (newline-delimited JSON -- src/vla/telemetry_socket.py) to a rover
started with `scripts/run_rover_vla.py --telemetry-server`, and renders live
metrics/charts plus one remote control: updating the active natural-language
VLA prompt (routed through the rover's existing `InstructionHolder.set()`,
never a new motion-command path -- see telemetry_socket.py's module
docstring for the full security scoping of that one command).

This dashboard is READ-ONLY with respect to motion: it cannot submit
velocity/wheel/motor commands, cannot touch the deadman, and cannot change
any safety limit. It is not a remote-drive interface.

All socket I/O (connect, reconnect, send, receive) happens on
RoverTelemetryClient's own background threads; every Dash callback here
only ever reads `client.get_snapshot()` (an in-memory, lock-guarded,
already-parsed structure) or calls `client.send_set_instruction()` (which
only enqueues and returns immediately) -- never blocks on `socket.recv()`/
`socket.send()` itself.

Usage:
    python scripts/vla_dashboard.py \\
        --rover-host 192.168.1.42 --rover-port 8765 \\
        --dashboard-host 0.0.0.0 --dashboard-port 8050

Then open http://localhost:8050 (or http://<this machine's IP>:8050 from
another device on the network) in a browser.
"""
from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vla.telemetry_socket import (  # noqa: E402
    CONNECTION_STATE_CONNECTED,
    CONNECTION_STATE_DISCONNECTED,
    CONNECTION_STATE_STALE,
    DEFAULT_HISTORY_SECONDS,
    STEP_LOG_FIELDS,
    RoverTelemetryClient,
    TelemetrySnapshot,
)

DEFAULT_ROVER_PORT = 8765
DEFAULT_DASHBOARD_HOST = "0.0.0.0"
DEFAULT_DASHBOARD_PORT = 8050
DEFAULT_POLL_INTERVAL_MS = 300
DEFAULT_THEME = "dark"
ASSETS_FOLDER = ROOT / "scripts" / "assets"

SAFETY_REASON_OK = "ok"
SAFETY_REASON_STALE = "stale_data"
SAFETY_REASON_DEADMAN = "deadman_released"
SAFETY_REASON_EMERGENCY_STOP = "emergency_stop"
SAFETY_REASON_INVALID = "invalid_output"

CSV_FIELDS = STEP_LOG_FIELDS  # the dashboard's optional local recording reuses the identical schema

# Fixed categorical color order (never cycled), matching
# scripts/assets/vla_dashboard.css's design tokens -- see docs/vla.md's
# dataviz-skill section for why slots 3/4/5 (aqua/yellow/magenta) are
# skipped here: they fall under 3:1 contrast on the light surface, and
# this dashboard's dense streaming line charts don't carry the direct
# end-labels that slot would otherwise require.
THEME_COLORS = {
    "light": dict(
        surface="#fcfcfb", page="#f9f9f7", text_primary="#0b0b0b", text_secondary="#52514e",
        text_muted="#898781", grid="#e1e0d9", baseline="#c3c2b7",
        s1="#2a78d6", s2="#eb6834", s6="#008300", s7="#6250d6", s8="#e34948",
    ),
    "dark": dict(
        surface="#1a1a19", page="#0d0d0d", text_primary="#f0efec", text_secondary="#c3c2b7",
        text_muted="#898781", grid="#2c2c2a", baseline="#383835",
        s1="#3987e5", s2="#d95926", s6="#0ca30c", s7="#9085e9", s8="#e66767",
    ),
}
FONT_FAMILY = "system-ui, -apple-system, Segoe UI, sans-serif"


# =============================================================================
# Pure data -> figure/text helpers (importable and testable with no Dash
# app, no browser, no real socket -- see tests/vla/test_vla_dashboard.py)
# =============================================================================


def compute_safety_counts(history: list) -> dict:
    """Rolling counts over whatever window `history` already is (the
    client's own bounded --history-seconds buffer) -- visualization only,
    never fed back into any safety decision."""
    counts = {
        SAFETY_REASON_OK: 0, SAFETY_REASON_STALE: 0, SAFETY_REASON_DEADMAN: 0,
        SAFETY_REASON_EMERGENCY_STOP: 0, SAFETY_REASON_INVALID: 0, "other": 0,
    }
    for entry in history:
        reason = entry.get("safety_reason")
        if reason in counts:
            counts[reason] += 1
        else:
            counts["other"] += 1
    return counts


def _series(history: list, field: str, scale: float = 1.0) -> tuple[list, list]:
    """x is converted to a real datetime so Plotly renders a readable
    time-of-day axis instead of raw Unix-epoch floats."""
    xs, ys = [], []
    for entry in history:
        ts = entry.get("timestamp")
        if ts is None:
            continue
        xs.append(datetime.fromtimestamp(ts))
        value = entry.get(field)
        ys.append(value * scale if value is not None else None)
    return xs, ys


def _theme_colors(theme: str) -> dict:
    return THEME_COLORS.get(theme, THEME_COLORS[DEFAULT_THEME])


def _chart_layout(colors: dict, title: str, *, show_legend: bool) -> dict:
    """One shared layout recipe so every chart on the dashboard reads as
    one system: hairline recessive grid/axes (never dashed), ink-token
    title/tick text (never a series color), a horizontal legend above the
    plot when there's more than one series, and `hovermode="x unified"` --
    a crosshair on the nearest x that lists every series in one tooltip,
    never gating a value behind a pinpoint hover target."""
    axis = dict(
        gridcolor=colors["grid"], linecolor=colors["baseline"], zeroline=True,
        zerolinecolor=colors["baseline"], tickfont=dict(color=colors["text_muted"], size=11),
        showgrid=True, griddash="solid",
    )
    return dict(
        title=dict(text=title, font=dict(color=colors["text_primary"], size=14, family=FONT_FAMILY), x=0.0, xanchor="left"),
        paper_bgcolor=colors["surface"], plot_bgcolor=colors["surface"],
        font=dict(color=colors["text_secondary"], family=FONT_FAMILY, size=12),
        margin=dict(t=48, b=32, l=48, r=16),
        hovermode="x unified",
        xaxis=axis, yaxis=dict(axis),
        showlegend=show_legend,
        legend=dict(orientation="h", y=1.22, x=0, font=dict(color=colors["text_secondary"], size=11), bgcolor="rgba(0,0,0,0)"),
        height=280,
    )


def build_motion_chart(history: list, theme: str = DEFAULT_THEME):
    import plotly.graph_objects as go

    colors = _theme_colors(theme)
    fig = go.Figure()
    x, raw_v = _series(history, "raw_v")
    _, safe_v = _series(history, "safe_v")
    fig.add_trace(go.Scatter(x=x, y=raw_v, name="raw_v", mode="lines", line=dict(color=colors["s2"], width=2)))
    fig.add_trace(go.Scatter(x=x, y=safe_v, name="safe_v", mode="lines", line=dict(color=colors["s1"], width=2)))
    fig.update_layout(**_chart_layout(colors, "Motion command · linear velocity (m/s)", show_legend=True))
    return fig


def build_angular_chart(history: list, theme: str = DEFAULT_THEME):
    import plotly.graph_objects as go

    colors = _theme_colors(theme)
    fig = go.Figure()
    x, raw_omega = _series(history, "raw_omega")
    _, safe_omega = _series(history, "safe_omega")
    fig.add_trace(go.Scatter(x=x, y=raw_omega, name="raw_omega", mode="lines", line=dict(color=colors["s2"], width=2)))
    fig.add_trace(go.Scatter(x=x, y=safe_omega, name="safe_omega", mode="lines", line=dict(color=colors["s1"], width=2)))
    fig.update_layout(**_chart_layout(colors, "Angular command (rad/s)", show_legend=True))
    return fig


def build_wheel_chart(history: list, theme: str = DEFAULT_THEME):
    import plotly.graph_objects as go

    colors = _theme_colors(theme)
    fig = go.Figure()
    x, left = _series(history, "left_velocity_turns_s")
    _, right = _series(history, "right_velocity_turns_s")
    fig.add_trace(go.Scatter(x=x, y=left, name="left_velocity_turns_s", mode="lines", line=dict(color=colors["s1"], width=2)))
    fig.add_trace(go.Scatter(x=x, y=right, name="right_velocity_turns_s", mode="lines", line=dict(color=colors["s2"], width=2)))
    fig.update_layout(**_chart_layout(colors, "Wheel velocities (turns/s)", show_legend=True))
    return fig


def build_timing_chart(history: list, theme: str = DEFAULT_THEME):
    import plotly.graph_objects as go

    colors = _theme_colors(theme)
    fig = go.Figure()
    x, latency = _series(history, "inference_latency_ms")
    _, cam_ms = _series(history, "camera_age_s", scale=1000.0)
    _, state_ms = _series(history, "state_age_s", scale=1000.0)
    _, plan_ms = _series(history, "plan_age_s", scale=1000.0)
    fig.add_trace(go.Scatter(x=x, y=latency, name="inference_latency_ms", mode="lines", line=dict(color=colors["s1"], width=2)))
    fig.add_trace(go.Scatter(x=x, y=cam_ms, name="camera_age_ms", mode="lines", line=dict(color=colors["s2"], width=2)))
    fig.add_trace(go.Scatter(x=x, y=state_ms, name="state_age_ms", mode="lines", line=dict(color=colors["s6"], width=2)))
    fig.add_trace(go.Scatter(x=x, y=plan_ms, name="plan_age_ms", mode="lines", line=dict(color=colors["s7"], width=2)))
    fig.update_layout(**_chart_layout(colors, "Timing / latency (ms)", show_legend=True))
    return fig


def build_chunk_generation_chart(history: list, theme: str = DEFAULT_THEME):
    """One series -> no legend box (the title already says what's plotted).
    Deliberately its OWN chart, not a second y-axis on the buffer chart
    below: chunk_generation is a monotonically-growing session-long
    counter while action_index/buffer_remaining are small bounded counts
    (0..horizon) -- a dual-axis chart would invent an arbitrary alignment
    between two unrelated scales (the #1 dataviz anti-pattern)."""
    import plotly.graph_objects as go

    colors = _theme_colors(theme)
    fig = go.Figure()
    x, chunk_gen = _series(history, "chunk_generation")
    fig.add_trace(go.Scatter(x=x, y=chunk_gen, name="chunk_generation", mode="lines", line=dict(color=colors["s1"], width=2)))
    fig.update_layout(**_chart_layout(colors, "Action chunk generation", show_legend=False))
    return fig


def build_action_buffer_chart(history: list, theme: str = DEFAULT_THEME):
    """action_index and buffer_remaining share one real scale (both
    0..horizon_actions) -- unlike chunk_generation above, there's nothing
    arbitrary about plotting them together on a single axis. A fresh
    chunk preempting an old one reads as action_index dropping back to 0
    while buffer_remaining jumps back up."""
    import plotly.graph_objects as go

    colors = _theme_colors(theme)
    fig = go.Figure()
    x, action_idx = _series(history, "action_index")
    _, buffer_remaining = _series(history, "buffer_remaining")
    fig.add_trace(go.Scatter(x=x, y=action_idx, name="action_index", mode="lines", line=dict(color=colors["s1"], width=2)))
    fig.add_trace(go.Scatter(x=x, y=buffer_remaining, name="buffer_remaining", mode="lines", line=dict(color=colors["s2"], width=2)))
    fig.update_layout(**_chart_layout(colors, "Action buffer", show_legend=True))
    return fig


def format_connection_badge(state: str) -> str:
    return {
        CONNECTION_STATE_CONNECTED: "CONNECTED",
        CONNECTION_STATE_STALE: "STALE",
        CONNECTION_STATE_DISCONNECTED: "DISCONNECTED",
    }.get(state, state.upper())


def connection_badge_variant(state: str) -> str:
    """Maps a connection state to one of this dashboard's reserved status
    classes (good/warning/critical) -- never reused for a plain
    informational chip, and always paired with a text label (see the
    CSS's `.dot` + text convention), never color alone."""
    return {
        CONNECTION_STATE_CONNECTED: "good",
        CONNECTION_STATE_STALE: "warning",
        CONNECTION_STATE_DISCONNECTED: "critical",
    }.get(state, "neutral")


def safety_badge_variant(reason: Optional[str]) -> str:
    """ok is good; stale/invalid output are real problems (warning/
    critical); deadman_released and emergency_stop are ordinary SAFE
    states (the operator let go, or dry-run/shutdown forced zero) and are
    deliberately NOT colored as alarming -- reserving red/amber for
    conditions that actually need attention keeps status color
    meaningful."""
    if reason == SAFETY_REASON_OK:
        return "good"
    if reason == SAFETY_REASON_STALE:
        return "warning"
    if reason == SAFETY_REASON_INVALID:
        return "critical"
    return "neutral"


def format_inference_status(telemetry: Optional[dict]) -> str:
    if telemetry is None:
        return "no data yet"
    mode = telemetry.get("action_execution_mode", "?")
    in_flight = telemetry.get("inference_in_flight")
    chunk_gen = telemetry.get("chunk_generation")
    return f"mode={mode} in_flight={in_flight} chunk_gen={chunk_gen}"


def format_metric(value, *, suffix: str = "", digits: int = 3) -> str:
    """Stat-tile value formatting (marks-and-anatomy.md's figure contract):
    proportional figures, auto-compact, never tabular-nums (that's reserved
    for columns of numbers that must align vertically)."""
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)):
        if isinstance(value, float):
            text = f"{value:.{digits}f}"
        else:
            text = str(value)
        return f"{text}{suffix}"
    return str(value)


def row_from_telemetry(telemetry: dict) -> dict:
    """Projects a received telemetry message down to exactly StepLog's own
    field set (dropping the server-added envelope fields: type/
    protocol_version/session_id/message_sequence/rover_monotonic_timestamp)
    -- Part 20's optional --save-csv writes THIS. Note this is StepLog's
    full field set including `step`, which is one column wider than
    scripts/run_rover_vla.py's own --log-csv (whose CSV_FIELDS omits
    `step`) -- not byte-identical, but every other column matches, and the
    rover-local CSV remains the authoritative record either way."""
    return {name: telemetry.get(name) for name in CSV_FIELDS}


def open_csv_logger(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("w", newline="", encoding="utf-8")
    writer = csv.DictWriter(handle, fieldnames=list(CSV_FIELDS))
    writer.writeheader()
    return handle, writer


# =============================================================================
# CLI
# =============================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rover-host", required=True, help="Jetson's IP/hostname -- never hardcoded")
    parser.add_argument("--rover-port", type=int, default=DEFAULT_ROVER_PORT)
    parser.add_argument("--dashboard-host", default=DEFAULT_DASHBOARD_HOST)
    parser.add_argument("--dashboard-port", type=int, default=DEFAULT_DASHBOARD_PORT)
    parser.add_argument("--history-seconds", type=float, default=DEFAULT_HISTORY_SECONDS)
    parser.add_argument("--poll-interval-ms", type=int, default=DEFAULT_POLL_INTERVAL_MS,
                       help="how often the browser polls this dashboard process for a snapshot "
                            "(dcc.Interval); independent of the rover's own 10Hz control rate")
    parser.add_argument("--save-csv", type=Path, default=None,
                       help="optional local recording of received telemetry on THIS machine. The "
                            "rover-local CSV (scripts/run_rover_vla.py --log-csv) remains the "
                            "authoritative record regardless of whether this is set.")
    return parser


def validate_args(args: argparse.Namespace) -> list[str]:
    errors = []
    if not (1 <= args.rover_port <= 65535):
        errors.append(f"--rover-port must be between 1 and 65535, got {args.rover_port}")
    if not (1 <= args.dashboard_port <= 65535):
        errors.append(f"--dashboard-port must be between 1 and 65535, got {args.dashboard_port}")
    if args.history_seconds <= 0:
        errors.append(f"--history-seconds must be > 0, got {args.history_seconds}")
    if args.poll_interval_ms <= 0:
        errors.append(f"--poll-interval-ms must be > 0, got {args.poll_interval_ms}")
    return errors


# =============================================================================
# Dash app (import deferred to main() -- everything above is importable,
# and unit-testable, without `dash` installed at all)
# =============================================================================


def _badge(label: str, element_id: str):
    from dash import html

    return html.Div(
        [html.Span(className="dot"), html.Span(label)],
        id=element_id, className="badge badge-neutral",
    )


def build_layout(history_seconds: float, poll_interval_ms: int = DEFAULT_POLL_INTERVAL_MS, initial_theme: str = DEFAULT_THEME):
    from dash import dcc, html

    def metric_card(label: str, value_id: str):
        return html.Div(
            [html.Div(label, className="metric-label"), html.Div("n/a", id=value_id, className="metric-value")],
            className="metric-card",
        )

    return html.Div(
        id="theme-root", **{"data-theme": initial_theme},
        children=[
            html.Div([
                html.Div([
                    html.H1("Seeing-Eye Rover — SmolVLA Live Control", className="app-title"),
                    html.P("Live telemetry · remote prompt control — read-only with respect to motion",
                           className="app-subtitle"),
                ]),
                html.Button("Light mode" if initial_theme == "dark" else "Dark mode",
                           id="theme-toggle-button", className="theme-toggle", n_clicks=0),
            ], className="app-bar"),

            html.Div([
                _badge("Rover: —", "badge-connection"),
                _badge("State: —", "badge-control-state"),
                _badge("Safety: —", "badge-safety-reason"),
                _badge("Deadman: —", "badge-deadman"),
                _badge("Mode: —", "badge-action-mode"),
                _badge("Inference: —", "badge-inference-status"),
            ], className="status-row"),

            html.Div("Prompt", className="section-heading"),
            html.Div([
                html.Div(["Active prompt:", html.Span("(none yet)", id="active-prompt", className="prompt-active-value")],
                        className="prompt-active-row"),
                html.Div([
                    dcc.Input(id="prompt-input", type="text", placeholder="type a new instruction and press Update…",
                             className="prompt-input", debounce=False),
                    html.Button("Update prompt", id="update-prompt-button", className="prompt-button", n_clicks=0),
                ], className="prompt-form"),
                html.Div(id="prompt-status", className="prompt-status"),
            ], className="card prompt-card"),

            html.Div("Metrics", className="section-heading"),
            html.Div([
                metric_card("Inference latency (ms)", "metric-latency"),
                metric_card("Safe linear velocity (m/s)", "metric-safe-v"),
                metric_card("Safe angular velocity (rad/s)", "metric-safe-omega"),
                metric_card("Camera age (s)", "metric-camera-age"),
                metric_card("State age (s)", "metric-state-age"),
                metric_card("Plan age (s)", "metric-plan-age"),
                metric_card("Action index / horizon", "metric-action-index"),
                metric_card("Buffer remaining", "metric-buffer-remaining"),
                metric_card("Chunk generation", "metric-chunk-generation"),
                metric_card("Instruction generation", "metric-instruction-generation"),
            ], className="metric-grid"),

            html.Div("Safety", className="section-heading"),
            html.Div(id="safety-counts", className="safety-summary"),

            html.Div("Charts", className="section-heading"),
            html.Div([
                dcc.Graph(id="chart-motion", config={"displayModeBar": False}),
                dcc.Graph(id="chart-angular", config={"displayModeBar": False}),
                dcc.Graph(id="chart-wheels", config={"displayModeBar": False}),
                dcc.Graph(id="chart-timing", config={"displayModeBar": False}),
                dcc.Graph(id="chart-chunk-generation", config={"displayModeBar": False}),
                dcc.Graph(id="chart-action-buffer", config={"displayModeBar": False}),
            ], className="chart-grid"),

            dcc.Interval(id="poll-interval", interval=poll_interval_ms, n_intervals=0),
            dcc.Store(id="theme-store", data=initial_theme, storage_type="local"),
        ],
    )


def build_safety_badges(counts: dict):
    """Rolling safety-reason counts as status-colored chips (icon-dot +
    label + count, never color alone) -- `ok` always shown even at zero so
    the "nothing's wrong" state is visibly present, not just absent."""
    from dash import html

    order = [
        (SAFETY_REASON_OK, "ok", "good"),
        (SAFETY_REASON_STALE, "stale", "warning"),
        (SAFETY_REASON_DEADMAN, "deadman", "neutral"),
        (SAFETY_REASON_EMERGENCY_STOP, "emergency stop", "neutral"),
        (SAFETY_REASON_INVALID, "invalid output", "critical"),
    ]
    chips = []
    for key, label, variant in order:
        count = counts.get(key, 0)
        if count == 0 and key != SAFETY_REASON_OK:
            continue
        chips.append(html.Span(
            [html.Span(className="dot"), f" {label}: ", html.Strong(str(count))],
            className=f"count-chip badge-{variant}",
        ))
    if counts.get("other"):
        chips.append(html.Span(
            [html.Span(className="dot"), f" other: ", html.Strong(str(counts["other"]))],
            className="count-chip badge-neutral",
        ))
    return chips


def register_callbacks(app, client: RoverTelemetryClient) -> None:
    from dash import Input, Output, State, no_update

    @app.callback(
        Output("badge-connection", "children"),
        Output("badge-connection", "className"),
        Output("badge-control-state", "children"),
        Output("badge-safety-reason", "children"),
        Output("badge-safety-reason", "className"),
        Output("badge-deadman", "children"),
        Output("badge-action-mode", "children"),
        Output("badge-inference-status", "children"),
        Output("active-prompt", "children"),
        Output("prompt-status", "children"),
        Output("prompt-status", "className"),
        Output("metric-latency", "children"),
        Output("metric-safe-v", "children"),
        Output("metric-safe-omega", "children"),
        Output("metric-camera-age", "children"),
        Output("metric-state-age", "children"),
        Output("metric-plan-age", "children"),
        Output("metric-action-index", "children"),
        Output("metric-buffer-remaining", "children"),
        Output("metric-chunk-generation", "children"),
        Output("metric-instruction-generation", "children"),
        Output("safety-counts", "children"),
        Output("chart-motion", "figure"),
        Output("chart-angular", "figure"),
        Output("chart-wheels", "figure"),
        Output("chart-timing", "figure"),
        Output("chart-chunk-generation", "figure"),
        Output("chart-action-buffer", "figure"),
        Input("poll-interval", "n_intervals"),
        State("theme-store", "data"),
    )
    def _poll(_n_intervals, theme):
        from dash import html

        theme = theme or DEFAULT_THEME
        snapshot = client.get_snapshot()
        telemetry = snapshot.latest_telemetry or {}
        status = snapshot.latest_status or {}

        def chip(text: str) -> list:
            return [html.Span(className="dot"), html.Span(text)]

        connection_children = chip(f"Rover: {format_connection_badge(snapshot.connection_state)}")
        connection_class = f"badge badge-{connection_badge_variant(snapshot.connection_state)}"
        control_state = chip(f"State: {telemetry.get('control_state', status.get('control_state', '?'))}")
        safety_reason_value = telemetry.get("safety_reason")
        safety_children = chip(f"Safety: {safety_reason_value or '?'}")
        safety_class = f"badge badge-{safety_badge_variant(safety_reason_value)}"
        deadman = chip(f"Deadman: {telemetry.get('deadman_enabled', '?')}")
        action_mode = chip(f"Mode: {telemetry.get('action_execution_mode', '?')}")
        inference_status = chip(f"Inference: {format_inference_status(telemetry)}")

        active_prompt = telemetry.get("instruction") or status.get("active_instruction") or "(none yet)"
        if snapshot.last_ack is not None:
            ack = snapshot.last_ack
            if ack.get("accepted"):
                prompt_status, prompt_class = f"Prompt accepted — generation {ack.get('instruction_generation')}", "prompt-status accepted"
            else:
                prompt_status, prompt_class = f"Prompt rejected: {ack.get('error', 'unknown error')}", "prompt-status rejected"
        else:
            prompt_status, prompt_class = "", "prompt-status"

        counts = compute_safety_counts(snapshot.history)

        return (
            connection_children, connection_class, control_state, safety_children, safety_class,
            deadman, action_mode, inference_status,
            active_prompt, prompt_status, prompt_class,
            format_metric(telemetry.get("inference_latency_ms")),
            format_metric(telemetry.get("safe_v")), format_metric(telemetry.get("safe_omega")),
            format_metric(telemetry.get("camera_age_s")), format_metric(telemetry.get("state_age_s")),
            format_metric(telemetry.get("plan_age_s")),
            f"{format_metric(telemetry.get('action_index'), digits=0)} / {format_metric(telemetry.get('horizon_actions'), digits=0)}",
            format_metric(telemetry.get("buffer_remaining"), digits=0),
            format_metric(telemetry.get("chunk_generation"), digits=0),
            format_metric(telemetry.get("instruction_generation"), digits=0),
            build_safety_badges(counts),
            build_motion_chart(snapshot.history, theme), build_angular_chart(snapshot.history, theme),
            build_wheel_chart(snapshot.history, theme), build_timing_chart(snapshot.history, theme),
            build_chunk_generation_chart(snapshot.history, theme), build_action_buffer_chart(snapshot.history, theme),
        )

    @app.callback(
        Output("prompt-input", "value"),
        Input("update-prompt-button", "n_clicks"),
        State("prompt-input", "value"),
        prevent_initial_call=True,
    )
    def _submit_prompt(_n_clicks, value):
        # Only ever enqueues (non-blocking) via the client's own sender
        # thread -- never calls a socket method directly from this Dash
        # callback. "Current prompt" is deliberately NOT updated here
        # (no optimistic reporting, Part 12) -- it only ever reflects
        # telemetry/ack, both read in the _poll callback above.
        if value:
            client.send_set_instruction(value)
        return no_update

    @app.callback(
        Output("theme-root", "data-theme"),
        Output("theme-store", "data"),
        Output("theme-toggle-button", "children"),
        Input("theme-toggle-button", "n_clicks"),
        State("theme-store", "data"),
        prevent_initial_call=True,
    )
    def _toggle_theme(_n_clicks, current_theme):
        new_theme = "light" if current_theme == "dark" else "dark"
        next_label = "Dark mode" if new_theme == "light" else "Light mode"
        return new_theme, new_theme, next_label


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()
    errors = validate_args(args)
    if errors:
        for error in errors:
            print(f"Config error: {error}")
        return 1

    csv_file = None
    on_telemetry = None
    if args.save_csv:
        csv_file, csv_writer = open_csv_logger(args.save_csv)

        def on_telemetry(message: dict) -> None:  # noqa: F811 -- intentional shadow, used as the hook
            csv_writer.writerow(row_from_telemetry(message))
            csv_file.flush()

    client = RoverTelemetryClient(
        host=args.rover_host, port=args.rover_port, history_seconds=args.history_seconds,
        on_telemetry=on_telemetry,
    )
    client.start()

    from dash import Dash

    app = Dash(__name__, assets_folder=str(ASSETS_FOLDER), title="Seeing-Eye Rover — SmolVLA Live Control")
    app.layout = build_layout(args.history_seconds, poll_interval_ms=args.poll_interval_ms, initial_theme=DEFAULT_THEME)
    register_callbacks(app, client)

    print(f"Connecting to rover telemetry at {args.rover_host}:{args.rover_port}")
    print(f"Dashboard: http://{args.dashboard_host}:{args.dashboard_port} (or http://localhost:{args.dashboard_port} on this machine)")
    try:
        app.run(host=args.dashboard_host, port=args.dashboard_port)
    finally:
        client.stop()
        if csv_file is not None:
            csv_file.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
