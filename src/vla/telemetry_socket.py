"""Bidirectional rover <-> remote-dashboard telemetry over a plain TCP
socket, newline-delimited JSON (JSONL/NDJSON) only -- no pickle, no
ZeroMQ/Redis/Kafka/Socket.IO, no ROS2 on the dashboard machine.

Two classes, both background-threaded, both built so a disconnected /
slow / nonexistent peer can NEVER affect the other side's own timing:

  - RoverTelemetryServer: runs on the Jetson, next to
    scripts/run_rover_vla.py's control loop. `publish(log)` is called once
    per control-loop iteration and does ONLY an in-memory latest-value
    update (dict conversion + overwrite one slot) -- it never performs
    socket.send()/recv()/accept() itself, and therefore always returns in
    effectively constant time regardless of whether a dashboard is
    connected, slow, or absent. All real networking (accept, send,
    receive, reconnect) happens on dedicated background threads.

  - RoverTelemetryClient: runs on the remote dashboard machine
    (scripts/vla_dashboard.py). Connects, reconnects on its own schedule,
    and maintains a thread-safe rolling history -- a Dash callback only
    ever reads an in-memory snapshot (`get_snapshot()`), never touches a
    socket directly.

Control > telemetry, always: telemetry is latest-value / best-effort and
may be dropped under a slow network; this module must never be mistaken
for the authoritative record (the rover-local CSV log already is).

The remote protocol's only command is `set_instruction` -- it does nothing
but call the existing `InstructionHolder.set()` on the rover side. It
cannot accept velocity, wheel, motor, deadman, safety-limit, compile, or
shell commands; `_handle_message` only recognizes one message `type`, and
`_handle_set_instruction` only ever reads one field (`instruction`) off of
it -- any other key or message type is simply never looked at, so no
amount of crafted payload can reach outside that scope.
"""
from __future__ import annotations

import json
import queue
import socket
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from typing import Callable, Optional

TELEMETRY_PROTOCOL_VERSION = 1

MESSAGE_TYPE_TELEMETRY = "telemetry"
MESSAGE_TYPE_STATUS = "status"
MESSAGE_TYPE_SET_INSTRUCTION = "set_instruction"
MESSAGE_TYPE_INSTRUCTION_ACK = "instruction_ack"

DEFAULT_MAX_INSTRUCTION_LENGTH = 500
DEFAULT_HEARTBEAT_INTERVAL_S = 1.0
DEFAULT_ACCEPT_POLL_INTERVAL_S = 0.5
DEFAULT_RECV_POLL_INTERVAL_S = 0.5
DEFAULT_STALE_AFTER_S = 2.0
DEFAULT_RECONNECT_INTERVAL_S = 1.0
DEFAULT_HISTORY_SECONDS = 60.0

CONNECTION_STATE_DISCONNECTED = "disconnected"
CONNECTION_STATE_CONNECTED = "connected"
CONNECTION_STATE_STALE = "stale"

# Every field already on scripts/run_rover_vla.py's StepLog -- deliberately a
# tuple of names (duck-typed getattr), never an import of that module, so
# this stays the single direction of dependency (the runner imports this
# module, not the other way around).
STEP_LOG_FIELDS = (
    "step", "timestamp", "instruction",
    "raw_v", "raw_omega", "safe_v", "safe_omega", "safety_reason",
    "inference_latency_ms", "left_velocity_turns_s", "right_velocity_turns_s",
    "camera_age_s", "state_age_s", "observation_to_command_age_s",
    "deadman_enabled", "control_state", "warmup_good_count", "warmup_required_count",
    "action_execution_mode", "inference_in_flight", "chunk_generation", "instruction_generation",
    "chunk_observation_timestamp", "chunk_created_timestamp", "plan_age_s", "action_index",
    "horizon_actions", "buffer_remaining", "buffer_empty",
    "raw_chunk_v", "raw_chunk_omega", "gained_v", "gained_omega",
    "deadband_v", "deadband_omega", "filtered_v", "filtered_omega",
)


def step_log_to_dict(log) -> dict:
    """Reuses the EXISTING StepLog fields (reads them by name) instead of
    inventing a second, independent telemetry schema. Works on any object
    exposing these attributes, so this module never has to import
    scripts/run_rover_vla.py."""
    return {name: getattr(log, name) for name in STEP_LOG_FIELDS}


def split_jsonl_buffer(buffer: bytes) -> tuple[list[bytes], bytes]:
    """Pure TCP-framing helper: splits a raw byte buffer on `\\n` into
    complete lines plus the leftover partial line. TCP is a byte stream --
    one recv() is never assumed to be one message. Pulled out as a pure
    function specifically so partial-packet / multiple-messages-per-packet
    framing is unit-testable without a real socket."""
    lines: list[bytes] = []
    while b"\n" in buffer:
        line, buffer = buffer.split(b"\n", 1)
        lines.append(line)
    return lines, buffer


def parse_message(line: bytes) -> Optional[dict]:
    """Invalid JSON or a non-object message returns None -- never raises.
    This is what guarantees a malformed/garbage line from a dashboard can
    never crash the rover's telemetry server."""
    text = line.decode("utf-8", errors="replace").strip()
    if not text:
        return None
    try:
        message = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(message, dict):
        return None
    return message


def encode_message(message: dict) -> bytes:
    return (json.dumps(message) + "\n").encode("utf-8")


# =============================================================================
# Server (rover / Jetson side)
# =============================================================================


class _ClientConnection:
    """One accepted dashboard TCP connection. Owns its own send lock so the
    writer thread (telemetry/heartbeat) and the reader thread (instruction
    acks) can never interleave partial writes on the same socket."""

    def __init__(self, sock: socket.socket):
        self.sock = sock
        self.stop_event = threading.Event()
        self._send_lock = threading.Lock()

    def send(self, message: dict) -> bool:
        try:
            payload = encode_message(message)
        except (TypeError, ValueError):
            return False
        try:
            with self._send_lock:
                self.sock.sendall(payload)
            return True
        except OSError:
            return False

    def close(self) -> None:
        self.stop_event.set()
        try:
            self.sock.close()
        except OSError:
            pass


class RoverTelemetryServer:
    """Listens for at most one dashboard connection at a time. Never blocks
    the control loop: `publish()` only updates an in-memory latest-value
    slot; all accept/send/receive/reconnect happens on background threads
    started by `start()`."""

    def __init__(
        self, *, host: str, port: int, instruction_holder,
        max_instruction_length: int = DEFAULT_MAX_INSTRUCTION_LENGTH,
        heartbeat_interval_s: float = DEFAULT_HEARTBEAT_INTERVAL_S,
        session_id: Optional[str] = None,
        now_fn: Callable[[], float] = time.time,
        accept_poll_interval_s: float = DEFAULT_ACCEPT_POLL_INTERVAL_S,
        recv_poll_interval_s: float = DEFAULT_RECV_POLL_INTERVAL_S,
    ):
        self._host = host
        self._requested_port = port
        self._instruction_holder = instruction_holder
        self._max_instruction_length = max_instruction_length
        self._heartbeat_interval_s = heartbeat_interval_s
        self.session_id = session_id or str(uuid.uuid4())
        self._now_fn = now_fn
        self._accept_poll_interval_s = accept_poll_interval_s
        self._recv_poll_interval_s = recv_poll_interval_s

        self._stop_event = threading.Event()
        self._listen_socket: Optional[socket.socket] = None
        self._accept_thread: Optional[threading.Thread] = None
        self.port: Optional[int] = None

        self._active_lock = threading.Lock()
        self._active: Optional[_ClientConnection] = None

        self._latest_lock = threading.Lock()
        self._latest_telemetry: Optional[dict] = None
        self._latest_dirty = threading.Event()
        self._sequence_lock = threading.Lock()
        self._message_sequence = 0

    # -- lifecycle ------------------------------------------------------

    def start(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self._host, self._requested_port))
        sock.listen(1)
        sock.settimeout(self._accept_poll_interval_s)
        self._listen_socket = sock
        self.port = sock.getsockname()[1]
        self._accept_thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._accept_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._detach_active()
        if self._listen_socket is not None:
            try:
                self._listen_socket.close()
            except OSError:
                pass
        if self._accept_thread is not None:
            self._accept_thread.join(timeout=2.0)

    def is_client_connected(self) -> bool:
        with self._active_lock:
            return self._active is not None

    # -- control-loop-facing API -----------------------------------------

    def publish(self, log) -> None:
        """MUST return immediately: a dict conversion plus one lock-guarded
        slot overwrite, no I/O of any kind. Safe to call with zero clients
        connected -- the slot is simply never read by anyone."""
        try:
            telemetry = step_log_to_dict(log)
        except Exception:  # noqa: BLE001 -- telemetry must never crash the control loop
            return
        with self._latest_lock:
            self._latest_telemetry = telemetry
        self._latest_dirty.set()

    # -- accept loop ------------------------------------------------------

    def _accept_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                sock, _addr = self._listen_socket.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            self._attach(sock)

    def _attach(self, sock: socket.socket) -> None:
        self._detach_active()
        sock.settimeout(self._recv_poll_interval_s)
        connection = _ClientConnection(sock)
        with self._active_lock:
            self._active = connection
        threading.Thread(target=self._writer_loop, args=(connection,), daemon=True).start()
        threading.Thread(target=self._reader_loop, args=(connection,), daemon=True).start()

    def _detach_active(self, connection: Optional[_ClientConnection] = None) -> None:
        with self._active_lock:
            current = self._active
            if connection is not None and connection is not current:
                return
            self._active = None
        if current is not None:
            current.close()

    def _next_sequence(self) -> int:
        with self._sequence_lock:
            self._message_sequence += 1
            return self._message_sequence

    # -- per-connection writer/reader -------------------------------------

    def _writer_loop(self, connection: _ClientConnection) -> None:
        last_sent = 0.0
        while not connection.stop_event.is_set() and not self._stop_event.is_set():
            woke = self._latest_dirty.wait(timeout=0.1)
            if connection.stop_event.is_set() or self._stop_event.is_set():
                break
            now = self._now_fn()
            if woke:
                self._latest_dirty.clear()
                with self._latest_lock:
                    telemetry = self._latest_telemetry
                if telemetry is not None:
                    message = dict(telemetry)
                    message.update(
                        type=MESSAGE_TYPE_TELEMETRY,
                        protocol_version=TELEMETRY_PROTOCOL_VERSION,
                        session_id=self.session_id,
                        message_sequence=self._next_sequence(),
                        rover_monotonic_timestamp=time.monotonic(),
                    )
                    if not connection.send(message):
                        break
                    last_sent = now
            if now - last_sent >= self._heartbeat_interval_s:
                instruction, generation = self._instruction_holder.get_with_generation()
                status = {
                    "type": MESSAGE_TYPE_STATUS,
                    "protocol_version": TELEMETRY_PROTOCOL_VERSION,
                    "session_id": self.session_id,
                    "message_sequence": self._next_sequence(),
                    "connected": True,
                    "active_instruction": instruction,
                    "instruction_generation": generation,
                    "timestamp": now,
                }
                if not connection.send(status):
                    break
                last_sent = now
        self._detach_active(connection)

    def _reader_loop(self, connection: _ClientConnection) -> None:
        buffer = b""
        sock = connection.sock
        while not connection.stop_event.is_set() and not self._stop_event.is_set():
            try:
                chunk = sock.recv(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            if not chunk:
                break  # peer closed cleanly
            buffer += chunk
            lines, buffer = split_jsonl_buffer(buffer)
            for line in lines:
                message = parse_message(line)
                if message is not None:
                    self._handle_message(connection, message)
        self._detach_active(connection)

    # -- message handling (pure enough to unit-test with a fake "connection") --

    def _handle_message(self, connection, message: dict) -> None:
        if message.get("type") == MESSAGE_TYPE_SET_INSTRUCTION:
            self._handle_set_instruction(connection, message)
        # Any other (or missing) message type is a no-op by construction --
        # this is the entire remote command surface (Part 7): there is no
        # code path anywhere in this class that reads a "v"/"omega"/
        # "deadman"/"max_velocity"/"compile"/shell-ish field off an inbound
        # message, set_instruction or otherwise.

    def _handle_set_instruction(self, connection, message: dict) -> None:
        request_id = message.get("request_id")
        raw_instruction = message.get("instruction")
        accepted = False
        error: Optional[str] = None
        cleaned: Optional[str] = None
        if not isinstance(raw_instruction, str):
            error = "instruction must be a string"
        else:
            cleaned = raw_instruction.strip()
            if not cleaned:
                error = "instruction must not be empty"
            elif len(cleaned) > self._max_instruction_length:
                error = f"instruction exceeds max length {self._max_instruction_length}"
            else:
                self._instruction_holder.set(cleaned)  # the ONLY call this handler ever makes
                accepted = True
        _, generation = self._instruction_holder.get_with_generation()
        ack = {
            "type": MESSAGE_TYPE_INSTRUCTION_ACK,
            "protocol_version": TELEMETRY_PROTOCOL_VERSION,
            "request_id": request_id,
            "accepted": accepted,
            "instruction": cleaned if accepted else raw_instruction,
            "instruction_generation": generation,
        }
        if error is not None:
            ack["error"] = error
        connection.send(ack)


# =============================================================================
# Client (remote dashboard side)
# =============================================================================


@dataclass
class TelemetrySnapshot:
    connection_state: str
    latest_telemetry: Optional[dict]
    latest_status: Optional[dict]
    last_ack: Optional[dict]
    history: list
    session_id: Optional[str]


class RoverTelemetryClient:
    """Runs on the dashboard machine. One background connect/reconnect
    thread plus one reader thread per live connection; outbound commands
    are queued and drained by a dedicated sender thread so a Dash callback
    never touches the socket directly (`send_set_instruction` only enqueues
    and returns). `get_snapshot()` is the only method a UI callback should
    call -- it is lock-guarded, in-memory, and fast."""

    def __init__(
        self, *, host: str, port: int,
        history_seconds: float = DEFAULT_HISTORY_SECONDS,
        stale_after_s: float = DEFAULT_STALE_AFTER_S,
        reconnect_interval_s: float = DEFAULT_RECONNECT_INTERVAL_S,
        now_fn: Callable[[], float] = time.time,
        connect_timeout_s: float = 2.0,
        recv_poll_interval_s: float = DEFAULT_RECV_POLL_INTERVAL_S,
        on_telemetry: Optional[Callable[[dict], None]] = None,
    ):
        self._host = host
        self._port = port
        self._history_seconds = history_seconds
        self._stale_after_s = stale_after_s
        self._reconnect_interval_s = reconnect_interval_s
        self._now_fn = now_fn
        self._connect_timeout_s = connect_timeout_s
        self._recv_poll_interval_s = recv_poll_interval_s
        # Optional synchronous hook, called on the reader thread with every
        # telemetry message as soon as it's parsed (Part 20 -- --save-csv).
        # Never required for correctness of get_snapshot()/history; wrapped
        # in try/except so a raising callback can never kill the reader
        # thread or affect the rover-facing side of this client in any way.
        self._on_telemetry = on_telemetry

        self._stop_event = threading.Event()
        self._connect_thread: Optional[threading.Thread] = None
        self._sender_thread: Optional[threading.Thread] = None

        self._sock_lock = threading.Lock()
        self._sock: Optional[socket.socket] = None

        self._state_lock = threading.Lock()
        self._connected = False
        self._last_message_time: Optional[float] = None
        self._latest_telemetry: Optional[dict] = None
        self._latest_status: Optional[dict] = None
        self._last_ack: Optional[dict] = None
        self._session_id: Optional[str] = None
        self._history: deque = deque()
        self._outbound: "queue.Queue" = queue.Queue()

    # -- lifecycle --------------------------------------------------------

    def start(self) -> None:
        self._connect_thread = threading.Thread(target=self._connect_loop, daemon=True)
        self._connect_thread.start()
        self._sender_thread = threading.Thread(target=self._sender_loop, daemon=True)
        self._sender_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        with self._sock_lock:
            sock = self._sock
            self._sock = None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        if self._connect_thread is not None:
            self._connect_thread.join(timeout=2.0)
        if self._sender_thread is not None:
            self._sender_thread.join(timeout=2.0)

    # -- UI-facing API (non-blocking) -------------------------------------

    def send_set_instruction(self, instruction: str) -> str:
        """Enqueues a set_instruction command and returns its request_id
        immediately -- never blocks on the socket. If nothing is connected
        the message is simply dropped by the sender loop (no reliable-
        delivery guarantee is implied by this UI-side queue; the ack, if
        any arrives, is what confirms real delivery)."""
        request_id = str(uuid.uuid4())
        self._outbound.put({
            "type": MESSAGE_TYPE_SET_INSTRUCTION,
            "protocol_version": TELEMETRY_PROTOCOL_VERSION,
            "request_id": request_id,
            "instruction": instruction,
        })
        return request_id

    def get_snapshot(self) -> TelemetrySnapshot:
        with self._state_lock:
            now = self._now_fn()
            if not self._connected:
                state = CONNECTION_STATE_DISCONNECTED
            elif self._last_message_time is not None and (now - self._last_message_time) > self._stale_after_s:
                state = CONNECTION_STATE_STALE
            else:
                state = CONNECTION_STATE_CONNECTED
            return TelemetrySnapshot(
                connection_state=state,
                latest_telemetry=dict(self._latest_telemetry) if self._latest_telemetry else None,
                latest_status=dict(self._latest_status) if self._latest_status else None,
                last_ack=dict(self._last_ack) if self._last_ack else None,
                history=list(self._history),
                session_id=self._session_id,
            )

    # -- connect/reconnect --------------------------------------------------

    def _connect_loop(self) -> None:
        while not self._stop_event.is_set():
            sock = self._try_connect()
            if sock is None:
                self._set_connected(False)
                time.sleep(self._reconnect_interval_s)
                continue
            with self._sock_lock:
                self._sock = sock
            self._set_connected(True)
            self._read_until_disconnected(sock)
            with self._sock_lock:
                if self._sock is sock:
                    self._sock = None
            self._set_connected(False)
            try:
                sock.close()
            except OSError:
                pass
            if not self._stop_event.is_set():
                time.sleep(self._reconnect_interval_s)

    def _try_connect(self) -> Optional[socket.socket]:
        try:
            sock = socket.create_connection((self._host, self._port), timeout=self._connect_timeout_s)
            sock.settimeout(self._recv_poll_interval_s)
            return sock
        except OSError:
            return None

    def _set_connected(self, value: bool) -> None:
        with self._state_lock:
            self._connected = value

    def _read_until_disconnected(self, sock: socket.socket) -> None:
        buffer = b""
        while not self._stop_event.is_set():
            try:
                chunk = sock.recv(4096)
            except socket.timeout:
                continue
            except OSError:
                return
            if not chunk:
                return  # rover closed the connection
            buffer += chunk
            lines, buffer = split_jsonl_buffer(buffer)
            for line in lines:
                message = parse_message(line)
                if message is not None:
                    self._on_message(message)

    def _on_message(self, message: dict) -> None:
        msg_type = message.get("type")
        now = self._now_fn()
        is_telemetry = False
        with self._state_lock:
            self._last_message_time = now
            session_id = message.get("session_id")
            if session_id is not None and session_id != self._session_id:
                # Part 19: a new session -> the previous rolling history is
                # from an earlier run of the runner and is cleared, not mixed in.
                self._history.clear()
                self._session_id = session_id
            if msg_type == MESSAGE_TYPE_TELEMETRY:
                self._latest_telemetry = message
                self._history.append(message)
                self._trim_history_locked()
                is_telemetry = True
            elif msg_type == MESSAGE_TYPE_STATUS:
                self._latest_status = message
            elif msg_type == MESSAGE_TYPE_INSTRUCTION_ACK:
                self._last_ack = message
        # Called OUTSIDE the lock -- get_snapshot()/other state reads must
        # never deadlock against a slow or re-entrant save-hook.
        if is_telemetry and self._on_telemetry is not None:
            try:
                self._on_telemetry(message)
            except Exception:  # noqa: BLE001 -- never let a save-hook kill the reader thread
                pass

    def _trim_history_locked(self) -> None:
        if not self._history:
            return
        latest_ts = self._history[-1].get("timestamp")
        if latest_ts is None:
            while len(self._history) > 10000:
                self._history.popleft()
            return
        cutoff = latest_ts - self._history_seconds
        while self._history and (self._history[0].get("timestamp") or 0) < cutoff:
            self._history.popleft()

    # -- outbound sender -----------------------------------------------------

    def _sender_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                message = self._outbound.get(timeout=0.2)
            except queue.Empty:
                continue
            with self._sock_lock:
                sock = self._sock
            if sock is None:
                continue  # nothing connected -- drop; set_instruction is best-effort over this UI queue
            try:
                sock.sendall(encode_message(message))
            except OSError:
                pass
