"""Tests for src/vla/telemetry_socket.py -- the rover <-> remote-dashboard
TCP/JSONL telemetry+prompt protocol. Pure framing/protocol logic is tested
directly; connection/reconnect/backpressure behavior is tested against REAL
loopback TCP sockets (127.0.0.1, OS-assigned ports) rather than mocked, since
framing and reconnect are exactly the kind of thing that look right in a
mock and break for real.
"""
from __future__ import annotations

import importlib.util
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from vla.telemetry_socket import (  # noqa: E402
    CONNECTION_STATE_CONNECTED,
    CONNECTION_STATE_DISCONNECTED,
    CONNECTION_STATE_STALE,
    MESSAGE_TYPE_INSTRUCTION_ACK,
    MESSAGE_TYPE_SET_INSTRUCTION,
    MESSAGE_TYPE_STATUS,
    MESSAGE_TYPE_TELEMETRY,
    STEP_LOG_FIELDS,
    TELEMETRY_PROTOCOL_VERSION,
    RoverTelemetryClient,
    RoverTelemetryServer,
    parse_message,
    split_jsonl_buffer,
    step_log_to_dict,
)

MODULE_PATH = ROOT / "scripts" / "run_rover_vla.py"


def _load_rrv():
    spec = importlib.util.spec_from_file_location("run_rover_vla_telemetry_test", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


rrv = _load_rrv()


def _wait_until(predicate, timeout=3.0, interval=0.02):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()


@dataclass
class FakeStepLog:
    step: int = 1
    timestamp: float = 100.0
    instruction: str = "find the red shoe"
    raw_v: Optional[float] = 0.1
    raw_omega: Optional[float] = 0.0
    safe_v: float = 0.1
    safe_omega: float = 0.0
    safety_reason: str = "ok"
    inference_latency_ms: Optional[float] = 150.0
    left_velocity_turns_s: Optional[float] = 1.0
    right_velocity_turns_s: Optional[float] = 1.0
    camera_age_s: Optional[float] = 0.01
    state_age_s: Optional[float] = 0.01
    observation_to_command_age_s: Optional[float] = 0.02
    deadman_enabled: bool = True
    control_state: str = "armed"
    warmup_good_count: int = 5
    warmup_required_count: int = 5
    action_execution_mode: str = "receding_horizon"
    inference_in_flight: bool = False
    chunk_generation: Optional[int] = 3
    instruction_generation: int = 0
    chunk_observation_timestamp: Optional[float] = 99.9
    chunk_created_timestamp: Optional[float] = 99.95
    plan_age_s: Optional[float] = 0.05
    action_index: Optional[int] = 1
    horizon_actions: Optional[int] = 3
    buffer_remaining: Optional[int] = 2
    buffer_empty: Optional[bool] = False
    raw_chunk_v: Optional[float] = 0.1
    raw_chunk_omega: Optional[float] = 0.0
    gained_v: Optional[float] = 0.1
    gained_omega: Optional[float] = 0.0
    deadband_v: Optional[float] = 0.1
    deadband_omega: Optional[float] = 0.0
    filtered_v: Optional[float] = 0.1
    filtered_omega: Optional[float] = 0.0


class FakeInstructionHolder:
    """Mimics scripts/run_rover_vla.py's own InstructionHolder (same
    get/set/get_with_generation contract) without importing the module, for
    tests that don't need the real thread-safety guarantees."""

    def __init__(self, initial: str):
        self._value = initial
        self._generation = 0

    def get(self) -> str:
        return self._value

    def get_with_generation(self):
        return self._value, self._generation

    def set(self, value: str) -> None:
        if value != self._value:
            self._value = value
            self._generation += 1


class RecordingConnection:
    """Fake "connection" for unit-testing RoverTelemetryServer._handle_message
    without a real socket -- only needs a `.send()` that records."""

    def __init__(self):
        self.sent: list[dict] = []

    def send(self, message: dict) -> bool:
        self.sent.append(message)
        return True


# =============================================================================
# 1-2: StepLog -> JSON, protocol version
# =============================================================================


def test_step_log_to_dict_covers_every_declared_field():
    log = FakeStepLog()
    result = step_log_to_dict(log)
    assert set(result) == set(STEP_LOG_FIELDS)
    for name in STEP_LOG_FIELDS:
        assert result[name] == getattr(log, name)


def test_step_log_to_dict_is_json_serializable():
    import json

    log = FakeStepLog()
    json.dumps(step_log_to_dict(log))  # must not raise


def test_real_run_rover_vla_steplog_fields_are_a_superset_of_telemetry_fields():
    """Guards against telemetry silently drifting from the REAL StepLog
    dataclass (e.g. a future field rename) -- every field this module reads
    must actually exist on the real StepLog."""
    real_fields = {f for f in rrv.StepLog.__dataclass_fields__}
    assert set(STEP_LOG_FIELDS) <= real_fields


# =============================================================================
# 3-5: pure JSONL framing
# =============================================================================


def test_split_jsonl_buffer_handles_partial_message():
    lines, remainder = split_jsonl_buffer(b'{"a": 1}\n{"b":')
    assert lines == [b'{"a": 1}']
    assert remainder == b'{"b":'


def test_split_jsonl_buffer_handles_multiple_messages_in_one_packet():
    lines, remainder = split_jsonl_buffer(b'{"a":1}\n{"b":2}\n{"c":3}\n')
    assert lines == [b'{"a":1}', b'{"b":2}', b'{"c":3}']
    assert remainder == b""


def test_split_jsonl_buffer_accumulates_across_calls():
    lines1, remainder = split_jsonl_buffer(b'{"a":')
    assert lines1 == []
    remainder += b'1}\n'
    lines2, remainder = split_jsonl_buffer(remainder)
    assert lines2 == [b'{"a":1}']
    assert remainder == b""


def test_split_jsonl_buffer_handles_disconnect_mid_message():
    # A connection dying mid-message leaves a permanently unterminated
    # remainder -- never raises, never fabricates a line.
    lines, remainder = split_jsonl_buffer(b'{"a": incomplete')
    assert lines == []
    assert remainder == b'{"a": incomplete'


# =============================================================================
# 6: invalid JSON rejected without crashing
# =============================================================================


def test_parse_message_rejects_invalid_json():
    assert parse_message(b"not json at all{{{") is None


def test_parse_message_rejects_non_object_json():
    assert parse_message(b"[1, 2, 3]") is None
    assert parse_message(b'"just a string"') is None
    assert parse_message(b"42") is None


def test_parse_message_rejects_empty_line():
    assert parse_message(b"") is None
    assert parse_message(b"   ") is None


def test_parse_message_accepts_valid_object():
    assert parse_message(b'{"type": "status"}') == {"type": "status"}


# =============================================================================
# 7-11: message handling (set_instruction scoping, acks)
# =============================================================================


def _make_server(holder=None, **kwargs) -> RoverTelemetryServer:
    return RoverTelemetryServer(
        host="127.0.0.1", port=0, instruction_holder=holder or FakeInstructionHolder("find the red shoe"),
        **kwargs,
    )


def test_unknown_message_type_is_ignored():
    holder = FakeInstructionHolder("find the red shoe")
    server = _make_server(holder)
    conn = RecordingConnection()
    server._handle_message(conn, {"type": "set_velocity", "v": 1.0, "omega": 1.0})
    assert holder.get() == "find the red shoe"
    assert conn.sent == []


def test_valid_set_instruction_calls_instruction_holder_set():
    holder = FakeInstructionHolder("find the red shoe")
    server = _make_server(holder)
    conn = RecordingConnection()
    server._handle_message(conn, {
        "type": MESSAGE_TYPE_SET_INSTRUCTION, "request_id": "r1", "instruction": "find the blue shoe",
    })
    assert holder.get() == "find the blue shoe"
    assert len(conn.sent) == 1
    ack = conn.sent[0]
    assert ack["type"] == MESSAGE_TYPE_INSTRUCTION_ACK
    assert ack["accepted"] is True
    assert ack["instruction"] == "find the blue shoe"
    assert ack["instruction_generation"] == 1


def test_set_instruction_strips_whitespace():
    holder = FakeInstructionHolder("a")
    server = _make_server(holder)
    conn = RecordingConnection()
    server._handle_message(conn, {"type": MESSAGE_TYPE_SET_INSTRUCTION, "instruction": "  find the blue shoe  "})
    assert holder.get() == "find the blue shoe"


def test_empty_instruction_rejected():
    holder = FakeInstructionHolder("find the red shoe")
    server = _make_server(holder)
    conn = RecordingConnection()
    server._handle_message(conn, {"type": MESSAGE_TYPE_SET_INSTRUCTION, "request_id": "r2", "instruction": "   "})
    assert holder.get() == "find the red shoe"  # unchanged
    ack = conn.sent[0]
    assert ack["accepted"] is False
    assert "error" in ack


def test_non_string_instruction_rejected():
    holder = FakeInstructionHolder("find the red shoe")
    server = _make_server(holder)
    conn = RecordingConnection()
    server._handle_message(conn, {"type": MESSAGE_TYPE_SET_INSTRUCTION, "instruction": 12345})
    assert holder.get() == "find the red shoe"
    assert conn.sent[0]["accepted"] is False


def test_oversized_instruction_rejected():
    holder = FakeInstructionHolder("x")
    server = _make_server(holder, max_instruction_length=10)
    conn = RecordingConnection()
    server._handle_message(conn, {"type": MESSAGE_TYPE_SET_INSTRUCTION, "instruction": "a very long instruction string"})
    assert holder.get() == "x"
    assert conn.sent[0]["accepted"] is False


def test_idempotent_instruction_does_not_increment_generation():
    holder = FakeInstructionHolder("find the red shoe")
    server = _make_server(holder)
    conn = RecordingConnection()
    server._handle_message(conn, {"type": MESSAGE_TYPE_SET_INSTRUCTION, "request_id": "r1", "instruction": "find the red shoe"})
    assert holder.get_with_generation()[1] == 0
    server._handle_message(conn, {"type": MESSAGE_TYPE_SET_INSTRUCTION, "request_id": "r2", "instruction": "find the blue shoe"})
    assert holder.get_with_generation()[1] == 1
    server._handle_message(conn, {"type": MESSAGE_TYPE_SET_INSTRUCTION, "request_id": "r3", "instruction": "find the blue shoe"})
    assert holder.get_with_generation()[1] == 1  # unchanged -- same value re-set


def test_acknowledgement_contains_request_id():
    holder = FakeInstructionHolder("a")
    server = _make_server(holder)
    conn = RecordingConnection()
    server._handle_message(conn, {"type": MESSAGE_TYPE_SET_INSTRUCTION, "request_id": "abc-123", "instruction": "b"})
    assert conn.sent[0]["request_id"] == "abc-123"


# =============================================================================
# 20-22: remote protocol cannot escape its one allowed command
# =============================================================================


def test_set_instruction_message_with_extra_fields_ignores_everything_but_instruction():
    holder = FakeInstructionHolder("a")
    server = _make_server(holder)
    conn = RecordingConnection()
    server._handle_message(conn, {
        "type": MESSAGE_TYPE_SET_INSTRUCTION, "instruction": "b",
        "v": 5.0, "omega": 5.0, "deadman": False, "max_linear_velocity": 99.0, "compile": True,
    })
    assert holder.get() == "b"  # only the instruction took effect
    # No attribute of holder or server exposes a way for this payload to have
    # touched velocity/deadman/safety-limit/compile state -- there is nothing
    # on FakeInstructionHolder for those keys to have landed on in the first
    # place, which is itself the point: the handler never reads them.


def test_unknown_type_cannot_drive_motion_fields():
    holder = FakeInstructionHolder("a")
    server = _make_server(holder)
    conn = RecordingConnection()
    for bad_type in ("set_velocity", "cmd_vel", "set_deadman", "set_safety_limits", "shell"):
        server._handle_message(conn, {"type": bad_type, "v": 1.0, "omega": 1.0, "deadman": True})
    assert holder.get() == "a"
    assert conn.sent == []


# =============================================================================
# 12-15: non-blocking publish / bounded memory
# =============================================================================


def test_publish_with_no_client_connected_never_raises():
    server = _make_server()
    for i in range(50):
        server.publish(FakeStepLog(step=i))  # must not raise, no accept()/start() needed


def test_publish_is_effectively_nonblocking():
    server = _make_server()
    log = FakeStepLog()
    start = time.perf_counter()
    for _ in range(2000):
        server.publish(log)
    elapsed = time.perf_counter() - start
    assert elapsed < 1.0  # generous bound; publish() does zero I/O


def test_publish_never_calls_socket_send(monkeypatch):
    server = _make_server()

    def _boom(*args, **kwargs):
        raise AssertionError("publish() must never touch the network directly")

    monkeypatch.setattr("socket.socket.send", _boom, raising=False)
    monkeypatch.setattr("socket.socket.sendall", _boom, raising=False)
    server.publish(FakeStepLog())


def test_latest_telemetry_slot_holds_only_the_newest_sample():
    server = _make_server()
    for i in range(100):
        server.publish(FakeStepLog(step=i))
    with server._latest_lock:
        assert server._latest_telemetry["step"] == 99


# =============================================================================
# Server/client integration over a real loopback TCP socket
# =============================================================================


@pytest.fixture
def server():
    holder = FakeInstructionHolder("find the red shoe")
    srv = RoverTelemetryServer(
        host="127.0.0.1", port=0, instruction_holder=holder,
        heartbeat_interval_s=0.1, accept_poll_interval_s=0.05, recv_poll_interval_s=0.05,
    )
    srv.start()
    srv.holder = holder  # convenience for assertions
    yield srv
    srv.stop()


@pytest.fixture
def client(server):
    cli = RoverTelemetryClient(
        host="127.0.0.1", port=server.port,
        reconnect_interval_s=0.1, recv_poll_interval_s=0.05, stale_after_s=0.3,
    )
    cli.start()
    yield cli
    cli.stop()


def test_server_client_telemetry_round_trip(server, client):
    assert _wait_until(lambda: client.get_snapshot().connection_state != CONNECTION_STATE_DISCONNECTED)
    server.publish(FakeStepLog(step=7, instruction="find the red shoe"))
    assert _wait_until(lambda: client.get_snapshot().latest_telemetry is not None)
    snapshot = client.get_snapshot()
    assert snapshot.latest_telemetry["step"] == 7
    assert snapshot.latest_telemetry["type"] == MESSAGE_TYPE_TELEMETRY
    assert snapshot.latest_telemetry["protocol_version"] == TELEMETRY_PROTOCOL_VERSION
    assert "message_sequence" in snapshot.latest_telemetry


def test_server_client_status_heartbeat_round_trip(server, client):
    assert _wait_until(lambda: client.get_snapshot().latest_status is not None)
    status = client.get_snapshot().latest_status
    assert status["type"] == MESSAGE_TYPE_STATUS
    assert status["active_instruction"] == "find the red shoe"
    assert status["connected"] is True


def test_client_set_instruction_reaches_real_instruction_holder(server, client):
    assert _wait_until(lambda: client.get_snapshot().connection_state != CONNECTION_STATE_DISCONNECTED)
    client.send_set_instruction("find the blue shoe")
    assert _wait_until(lambda: server.holder.get() == "find the blue shoe")
    assert _wait_until(lambda: client.get_snapshot().last_ack is not None)
    ack = client.get_snapshot().last_ack
    assert ack["accepted"] is True
    assert ack["instruction"] == "find the blue shoe"


def test_disconnect_does_not_affect_further_publish_calls(server, client):
    assert _wait_until(lambda: client.get_snapshot().connection_state != CONNECTION_STATE_DISCONNECTED)
    client.stop()
    # Keep publishing after the only client disconnects -- must never raise
    # or hang, regardless of whether anyone is listening.
    for i in range(20):
        server.publish(FakeStepLog(step=i))
    assert server.port is not None  # server itself is unaffected


def test_server_accepts_a_second_connection_after_first_disconnects(server, client):
    assert _wait_until(lambda: client.get_snapshot().connection_state != CONNECTION_STATE_DISCONNECTED)
    client.stop()
    assert _wait_until(lambda: not server.is_client_connected())

    second = RoverTelemetryClient(host="127.0.0.1", port=server.port, reconnect_interval_s=0.1, recv_poll_interval_s=0.05)
    second.start()
    try:
        assert _wait_until(lambda: second.get_snapshot().connection_state != CONNECTION_STATE_DISCONNECTED)
        server.publish(FakeStepLog(step=42))
        assert _wait_until(lambda: second.get_snapshot().latest_telemetry is not None)
        assert second.get_snapshot().latest_telemetry["step"] == 42
    finally:
        second.stop()


def test_dashboard_client_reconnects_after_server_restarts_on_same_port():
    holder = FakeInstructionHolder("a")
    server1 = RoverTelemetryServer(host="127.0.0.1", port=0, instruction_holder=holder, accept_poll_interval_s=0.05)
    server1.start()
    port = server1.port
    cli = RoverTelemetryClient(host="127.0.0.1", port=port, reconnect_interval_s=0.1, recv_poll_interval_s=0.05)
    cli.start()
    try:
        assert _wait_until(lambda: cli.get_snapshot().connection_state != CONNECTION_STATE_DISCONNECTED)
        server1.stop()
        assert _wait_until(lambda: cli.get_snapshot().connection_state == CONNECTION_STATE_DISCONNECTED)

        server2 = RoverTelemetryServer(
            host="127.0.0.1", port=port, instruction_holder=holder, accept_poll_interval_s=0.05,
        )
        server2.start()
        try:
            assert _wait_until(lambda: cli.get_snapshot().connection_state != CONNECTION_STATE_DISCONNECTED, timeout=5.0)
            server2.publish(FakeStepLog(step=99))
            assert _wait_until(lambda: cli.get_snapshot().latest_telemetry is not None)
            assert cli.get_snapshot().latest_telemetry["step"] == 99
        finally:
            server2.stop()
    finally:
        cli.stop()


def test_stale_dashboard_connection_indicator(server):
    fake_now = [1000.0]
    cli = RoverTelemetryClient(
        host="127.0.0.1", port=server.port, reconnect_interval_s=0.1, recv_poll_interval_s=0.05,
        stale_after_s=1.0, now_fn=lambda: fake_now[0],
    )
    cli.start()
    try:
        server.publish(FakeStepLog(step=1))
        assert _wait_until(lambda: cli.get_snapshot().latest_telemetry is not None)
        assert cli.get_snapshot().connection_state == CONNECTION_STATE_CONNECTED
        fake_now[0] += 5.0  # advance well past stale_after_s with no new message
        assert cli.get_snapshot().connection_state == CONNECTION_STATE_STALE
    finally:
        cli.stop()


def test_invalid_json_from_dashboard_does_not_crash_server_and_later_messages_still_work(server):
    import socket

    with socket.create_connection(("127.0.0.1", server.port), timeout=2.0) as sock:
        sock.sendall(b"not valid json {{{\n")
        sock.sendall(b'{"type": "set_instruction", "request_id": "r1", "instruction": "find the green shoe"}\n')
        assert _wait_until(lambda: server.holder.get() == "find the green shoe")


# =============================================================================
# 18: dashboard rolling history is bounded
# =============================================================================


def test_client_history_trims_to_configured_window():
    cli = RoverTelemetryClient(host="127.0.0.1", port=1, history_seconds=10.0)
    for t in range(0, 100, 2):
        cli._on_message({"type": MESSAGE_TYPE_TELEMETRY, "timestamp": float(t), "step": t})
    history = cli.get_snapshot().history
    assert history  # non-empty
    newest = history[-1]["timestamp"]
    oldest = history[0]["timestamp"]
    assert newest - oldest <= 10.0
    assert newest == 98.0


def test_client_history_does_not_grow_unbounded_under_a_long_slow_feed():
    cli = RoverTelemetryClient(host="127.0.0.1", port=1, history_seconds=1.0)
    for t in range(0, 10000):
        cli._on_message({"type": MESSAGE_TYPE_TELEMETRY, "timestamp": t * 0.01, "step": t})
    assert len(cli.get_snapshot().history) < 500  # bounded, not ~10000


def test_client_on_telemetry_hook_called_for_each_telemetry_message():
    received = []
    cli = RoverTelemetryClient(host="127.0.0.1", port=1, history_seconds=60.0, on_telemetry=received.append)
    cli._on_message({"type": MESSAGE_TYPE_TELEMETRY, "timestamp": 1.0, "step": 1})
    cli._on_message({"type": MESSAGE_TYPE_STATUS, "timestamp": 2.0})  # never triggers the hook
    cli._on_message({"type": MESSAGE_TYPE_TELEMETRY, "timestamp": 3.0, "step": 2})
    assert [m["step"] for m in received] == [1, 2]


def test_client_on_telemetry_hook_exception_does_not_break_client():
    def _boom(message):
        raise RuntimeError("save failed")

    cli = RoverTelemetryClient(host="127.0.0.1", port=1, history_seconds=60.0, on_telemetry=_boom)
    cli._on_message({"type": MESSAGE_TYPE_TELEMETRY, "timestamp": 1.0, "step": 1})  # must not raise
    assert cli.get_snapshot().latest_telemetry["step"] == 1


def test_client_session_id_change_clears_history():
    cli = RoverTelemetryClient(host="127.0.0.1", port=1, history_seconds=60.0)
    cli._on_message({"type": MESSAGE_TYPE_TELEMETRY, "timestamp": 1.0, "step": 1, "session_id": "session-a"})
    cli._on_message({"type": MESSAGE_TYPE_TELEMETRY, "timestamp": 2.0, "step": 2, "session_id": "session-a"})
    assert len(cli.get_snapshot().history) == 2
    cli._on_message({"type": MESSAGE_TYPE_TELEMETRY, "timestamp": 3.0, "step": 1, "session_id": "session-b"})
    snapshot = cli.get_snapshot()
    assert len(snapshot.history) == 1
    assert snapshot.session_id == "session-b"


# =============================================================================
# 24: Ctrl-C/server stop terminates threads
# =============================================================================


def test_server_stop_terminates_background_threads():
    holder = FakeInstructionHolder("a")
    srv = RoverTelemetryServer(host="127.0.0.1", port=0, instruction_holder=holder, accept_poll_interval_s=0.05)
    srv.start()
    accept_thread = srv._accept_thread
    srv.stop()
    accept_thread.join(timeout=1.0)
    assert not accept_thread.is_alive()


def test_client_stop_terminates_background_threads():
    cli = RoverTelemetryClient(host="127.0.0.1", port=1, reconnect_interval_s=0.05)
    cli.start()
    connect_thread = cli._connect_thread
    sender_thread = cli._sender_thread
    cli.stop()
    connect_thread.join(timeout=1.0)
    sender_thread.join(timeout=1.0)
    assert not connect_thread.is_alive()
    assert not sender_thread.is_alive()
