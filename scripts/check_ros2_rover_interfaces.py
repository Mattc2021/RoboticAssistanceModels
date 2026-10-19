"""Read-only ROS2 diagnostic for the rover's teleop-relevant topics.

This NEVER publishes anything -- it only subscribes and reports what it
observes. It is not the preflight check collection itself runs (that is
`scripts/collect_rover_dataset.py --preflight-only`, which only checks the
4 formal collection sources); this script instead inspects the full
observed ROS2 graph, including diagnostic-only topics (joystick, the
twist_mux inputs/output, /joint_states) that are not part of the
collection pipeline but are useful for confirming wiring and for the sign
and unit questions in docs/teleop_collection.md.

    python scripts/check_ros2_rover_interfaces.py --wait-seconds 3

Requires a sourced ROS2 installation (rclpy). On a machine without one,
this script prints a clear message and exits 2 rather than crashing with
an ImportError traceback.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


# TODO(HARDWARE): these topic names come from the first observed ROS2 graph during rover
# integration (joystick -> teleop_twist_joy -> twist_mux -> odrive_driver) and are the best
# information available, but the odrive_driver side of the chain is not yet proven end to end.
# Confirm against a real `ros2 topic list`/`ros2 node info` before relying on these for anything
# beyond this diagnostic.
DEFAULT_TOPICS = {
    "joy": "/joy",
    "cmd_vel_joy": "/cmd_vel_joy",
    "cmd_vel": "/cmd_vel",
    "joint_states": "/joint_states",
    "camera_left": "/camera/left/image_raw",
    "camera_right": "/camera/right/image_raw",
    "odrive_left_encoder_count": "/odrive/left/encoder_count",
    "odrive_right_encoder_count": "/odrive/right/encoder_count",
    "odrive_left_position": "/odrive/left/position",
    "odrive_right_position": "/odrive/right/position",
    "odrive_left_velocity": "/odrive/left/velocity",
    "odrive_right_velocity": "/odrive/right/velocity",
}

# ODrive raw telemetry topic names are NOT confirmed (hardware question 6) -- left empty on
# purpose; pass --odrive-topic field=/topic/name (repeatable) to check them once known.


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--wait-seconds", type=float, default=3.0, help="how long to wait for a sample on each topic")
    parser.add_argument("--joy-topic", default=DEFAULT_TOPICS["joy"])
    parser.add_argument("--cmd-vel-joy-topic", default=DEFAULT_TOPICS["cmd_vel_joy"])
    parser.add_argument("--cmd-vel-topic", default=DEFAULT_TOPICS["cmd_vel"])
    parser.add_argument("--joint-states-topic", default=DEFAULT_TOPICS["joint_states"])
    parser.add_argument("--camera-left-topic", default=DEFAULT_TOPICS["camera_left"])
    parser.add_argument("--camera-right-topic", default=DEFAULT_TOPICS["camera_right"])
    parser.add_argument("--odrive-topic", action="append", default=[], metavar="FIELD=/topic/name",
                       help="repeatable; e.g. --odrive-topic left_velocity_turns_s=/odrive/left/velocity")
    parser.add_argument("--sign-check", action="store_true",
                       help="also print the diagnostic left/right sign-candidate table (never used to convert stored data)")
    args = parser.parse_args()

    try:
        from vla.teleop.ros2_sources import Ros2NotAvailableError, Ros2TeleopBridge
    except Exception as exc:  # pragma: no cover -- only if the module itself fails to import
        print(f"Could not import the ROS2 adapter module: {exc}")
        return 2

    try:
        bridge = Ros2TeleopBridge("check_ros2_rover_interfaces")
    except Ros2NotAvailableError as exc:
        print(f"ROS2 is not available on this machine: {exc}")
        print("This diagnostic requires a sourced ROS2 installation (e.g. `source /opt/ros/<distro>/setup.bash`).")
        return 2

    try:
        _run(bridge, args)
    finally:
        bridge.shutdown()
    return 0


def _run(bridge, args) -> None:
    import time

    import geometry_msgs.msg
    import sensor_msgs.msg

    from vla.teleop.ros2_sources import (
        apply_diagnostic_sign_candidate,
        extract_scalar,
        joint_state_to_fields,
        joy_raw_fields,
        resolve_message_type,
        twist_to_fields,
        wait_for_sample,
    )

    checks: list[tuple[str, str, object, bool, object | None]] = [
        ("camera_left", args.camera_left_topic, sensor_msgs.msg.Image, True, "sensor"),
        ("camera_right", args.camera_right_topic, sensor_msgs.msg.Image, True, "sensor"),
        ("joy", args.joy_topic, sensor_msgs.msg.Joy, True, "sensor"),
        ("cmd_vel_joy (operator_requested_twist)", args.cmd_vel_joy_topic, geometry_msgs.msg.Twist, False, None),
        ("cmd_vel (selected_twist, NOT confirmed as controller-accepted)", args.cmd_vel_topic, geometry_msgs.msg.Twist, False, None),
        ("joint_states", args.joint_states_topic, sensor_msgs.msg.JointState, True, "sensor"),
    ]

    print("Observed rover topic types from ROS graph:")
    for label, topic in (
        ("camera_left", DEFAULT_TOPICS["camera_left"]),
        ("camera_right", DEFAULT_TOPICS["camera_right"]),
        ("odrive_left_encoder_count", DEFAULT_TOPICS["odrive_left_encoder_count"]),
        ("odrive_right_encoder_count", DEFAULT_TOPICS["odrive_right_encoder_count"]),
        ("odrive_left_position", DEFAULT_TOPICS["odrive_left_position"]),
        ("odrive_right_position", DEFAULT_TOPICS["odrive_right_position"]),
        ("odrive_left_velocity", DEFAULT_TOPICS["odrive_left_velocity"]),
        ("odrive_right_velocity", DEFAULT_TOPICS["odrive_right_velocity"]),
    ):
        types = bridge.topic_type_names(topic)
        print(f"  {label:<28} {topic:<38} {types or ['<not discovered>']}")
    print()

    print(f"{'topic':<55}{'publisher seen':<16}{'sample received':<18}{'detail'}")
    print("-" * 110)

    results: dict[str, object] = {}
    from rclpy.qos import qos_profile_sensor_data

    for key, topic, msg_type, has_header, qos_kind in checks:
        qos = qos_profile_sensor_data if qos_kind == "sensor" else None
        bridge.subscribe(key, topic, msg_type, has_header=has_header, qos=qos)
        publisher_seen = bridge.topic_publisher_count(topic) > 0
        entry, _ = wait_for_sample(bridge, key, timeout_s=args.wait_seconds)
        detail = "no sample" if entry is None else _describe(key, entry.value, twist_to_fields, joy_raw_fields, joint_state_to_fields)
        results[key] = entry
        print(f"{topic:<55}{str(publisher_seen):<16}{str(entry is not None):<18}{detail}")

    for spec in args.odrive_topic:
        if "=" not in spec:
            print(f"Skipping malformed --odrive-topic {spec!r} (expected field=/topic/name)")
            continue
        field, topic = spec.split("=", 1)
        key = f"odrive:{field}"
        try:
            msg_type = resolve_message_type("std_msgs/Float32")
        except Exception as exc:
            print(f"Could not resolve std_msgs/Float32: {exc}")
            continue
        bridge.subscribe(key, topic, msg_type, has_header=False)
        publisher_seen = bridge.topic_publisher_count(topic) > 0
        entry, _ = wait_for_sample(bridge, key, timeout_s=args.wait_seconds)
        detail = "no sample" if entry is None else f"value={extract_scalar(entry.value)}"
        print(f"{topic:<55}{str(publisher_seen):<16}{str(entry is not None):<18}{detail}")

    if args.sign_check:
        cmd_vel = results.get("cmd_vel (selected_twist, NOT confirmed as controller-accepted)")
        print("\nDiagnostic sign-candidate table (NEVER applied to stored data -- see ros2_sources.py):")
        if cmd_vel is None:
            print("  no /cmd_vel sample received; move the joystick and re-run with --sign-check")
        else:
            fields = twist_to_fields(cmd_vel.value)
            print(f"  raw cmd_vel fields: {fields}")
            print("  (sign-candidate table applies to ODrive wheel velocities, not body-twist fields; "
                  "pass real --odrive-topic values and re-run once ODrive telemetry topics are confirmed)")


def _describe(key, msg, twist_to_fields, joy_raw_fields, joint_state_to_fields) -> str:
    try:
        if key in ("camera_left", "camera_right"):
            return (
                f"{int(msg.width)}x{int(msg.height)} "
                f"encoding={getattr(msg, 'encoding', '<unknown>')} "
                f"step={getattr(msg, 'step', '<unknown>')}"
            )
        if key == "joy":
            raw = joy_raw_fields(msg)
            return f"axes={len(raw['axes'])} buttons={len(raw['buttons'])}"
        if key == "joint_states":
            fields = joint_state_to_fields(msg)
            return f"names={fields['names']}"
        return str(twist_to_fields(msg))
    except Exception as exc:  # noqa: BLE001 -- diagnostic output, never crash the whole scan
        return f"<could not parse: {exc}>"


if __name__ == "__main__":
    raise SystemExit(main())