# Initial Rover Integration Checklist

**Project:** Seeing-Eye Rover / RoboticAssistanceModels  
**Purpose:** First physical integration session with the rover hardware owner  
**Expected baseline at time of writing:** `d9e9bcb00d908487e367bab7602c2c8400602ac0`

> **Tonight's definition of success:** prove the rover's existing hardware interfaces, capture exact ROS2 topics/types/fields/units/rates, confirm wheel-velocity signs and limits, and leave with enough information to implement the real teleop adapters without guessing. Do **not** connect SmolVLA directly to the motors tonight.

---

## 1. Repository Baseline

- [X] Pull the latest repository state.

```bash
cd RoboticAssistanceModels
git pull
git rev-parse HEAD
git status
```

- [X] Record the exact commit used tonight.

```bash
git rev-parse HEAD > integration_commit.txt
```

- [X] Activate the Python environment.

```bash
source .venv/bin/activate
```

- [X] Confirm Python, PyTorch, CUDA, and GPU visibility.

```bash
python --version
python -c "import torch; print('torch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA')"
```

**Pass condition:** repository is clean/understood, Python starts, and CUDA status is known.

---

## 2. Software Sanity Check

- [X] Run the normal test suite.

```bash
python -m pytest
```

- [X] Run compile/import checks.

```bash
python -m compileall src scripts tests
```

**Pass condition:** both commands complete successfully. If not, save the exact failure and do not hide it with local workarounds.

---

## 3. Prove Schema 2.0 Before Touching Hardware

- [X] Validate the current wheel-velocity fixtures.

```bash
python scripts/validate_vla_dataset.py \
    --path tests/vla/fixtures/wheel_velocity_fixtures \
    --dataset
```

- [X] Confirm the intended physical action contract is:

```text
[left_wheel_velocity_mps, right_wheel_velocity_mps]
```

**Pass condition:** fixture validation passes and no torque / PWM / turns-per-second action is being used by the VLA dataset layer.

---

## 4. Run Physical Collection Preflight

- [ ] Run the physical collection preflight.

```bash
python scripts/collect_rover_dataset.py \
    --config configs/teleop_collection.yaml \
    --preflight-only
```

===============================================
   SEEING-EYE ROVER DATA COLLECTION
===============================================

Configuration       FAIL      session.operator is empty; telemetry_fields is empty -- list only the rover state fields it actually reports (hardware question 13)
Output directory    PASS      datasets/raw/teleop
Front-left camera   FAIL      no adapter configured -- see docs/teleop_collection.md (open hardware questions)
Front-right camera  OPTIONAL  not configured (optional)
Robot telemetry     FAIL      no adapter configured -- see docs/teleop_collection.md (open hardware questions)
Teleop input        FAIL      no adapter configured -- see docs/teleop_collection.md (open hardware questions)
Motor connection    FAIL      no adapter configured -- see docs/teleop_collection.md (open hardware questions)
Disk space          PASS      202.7 GB free

NOT READY -- collection is blocked until every required row is PASS

Collection blocked. Fix every FAIL row above, then run again.


- [ ] Record every `FAIL` row.

**Expected current blockers may include:**

```text
session.operator is empty
front_left unconfigured
robot_telemetry unconfigured
teleop_input unconfigured
motor_controller unconfigured
telemetry_fields empty
```

**Pass condition for tonight:** not necessarily `READY`. The goal is to map every failure to a real hardware interface that can be implemented after the meeting.

---

## 5. Bring Up the Existing ROS2 Rover Stack

- [ ] Launch the rover using the hardware team's normal trusted startup procedure.

- [ ] List ROS2 nodes.

```bash
ros2 node list
```

/joy_linux_node
/odrive_driver
/robot_state_publisher
/rviz
/sllidar_node
/stereo_camera
/teleop_data_logger
/teleop_twist_joy_node
/transform_listener_impl_aaab250004a0
/twist_mux


- [ ] List ROS2 topics.

```bash
ros2 topic list
```

/camera/left/image_raw
/camera/right/image_raw
/clicked_point
/cmd_vel
/cmd_vel_joy
/cmd_vel_nav
/diagnostics
/goal_pose
/initialpose
/joint_states
/joy
/joy/set_feedback
/odrive/left/encoder_count
/odrive/left/position
/odrive/left/velocity
/odrive/right/encoder_count
/odrive/right/position
/odrive/right/velocity
/parameter_events
/robot_description
/rosout
/scan
/tf
/tf_static

ODrive telemetry is 20Hz
Video Data is XXX

- [ ] Save both lists.

```bash
ros2 node list > rover_nodes.txt
ros2 topic list > rover_topics.txt
```

- [ ] Search for likely command/sensor topics.

```bash
ros2 topic list | grep -Ei "motor|wheel|drive|cmd|velocity|odom|encoder|odrive|imu|camera|image|telemetry"
```

ros2 topic list | grep -Ei "motor|wheel|drive|cmd|velocity|odom|encoder|odrive|imu|camera|image|telemetry"

**Pass condition:** ROS2 graph is visible and likely motor/camera/IMU/telemetry interfaces are identified.

---

## 6. Prove the Wheel-Velocity Command Interface

- [ ] Identify the manual-drive command topic.

```bash
ros2 topic info <command_topic> -v
```

- [ ] Inspect its message definition.

```bash
ros2 interface show <message_type>
```

- [ ] Echo the command while the existing teleop path drives the rover.

```bash
ros2 topic echo <command_topic>
```

- [ ] Physically verify and record values for forward.

```text
Expected canonical dataset convention:
left  > 0
right > 0
```

- [ ] Physically verify and record values for reverse.

```text
Expected canonical dataset convention:
left  < 0
right < 0
```

- [ ] Physically verify and record values for a left turn.

```text
Expected:
left < right
```

- [ ] Physically verify and record values for a right turn.

```text
Expected:
left > right
```

- [ ] Physically verify stop.

```text
Expected:
left  = 0
right = 0
```

- [ ] Record the exact interface.

```text
Command topic:
Message type:
Left field:
Right field:
Units:
Left positive direction:
Right positive direction:
Publisher:
Subscriber:
```

**Pass condition:** left/right command fields, units, and signs are confirmed from physical motion, not assumed.

---

## 7. Prove Command Rate and Watchdog Behavior

- [ ] Measure the command publication rate.

```bash
ros2 topic hz <command_topic>
```

- [ ] Record the observed rate.

```text
Observed command rate:
Required command rate:
```

- [ ] Confirm watchdog / timeout behavior with the hardware owner.

```text
Watchdog exists?:
Timeout:
Behavior when commands stop:
Does it command zero automatically?:
```

**Pass condition:** expected update rate and stale-command behavior are known.

---

## 8. Prove Safe Wheel-Velocity Limits

- [ ] Get hardware-approved velocity limits.

```text
left_wheel_velocity_min_mps:
left_wheel_velocity_max_mps:
right_wheel_velocity_min_mps:
right_wheel_velocity_max_mps:
```

- [ ] Do not guess missing limits.

**Pass condition:** all four limits are known, or explicitly marked unresolved.

---

## 9. Prove Whether Applied / Accepted Commands Are Available

- [ ] Search for accepted/applied command feedback.

```bash
ros2 topic list | grep -Ei "motor|wheel|drive|command|accepted|applied|velocity|encoder|odrive"
```

- [ ] Inspect each likely topic.

```bash
ros2 topic info <candidate_topic> -v
ros2 topic echo <candidate_topic>
```

- [ ] Record whether controller-applied velocity is published.

```text
Accepted/applied command available?:
Topic:
Message type:
Left field:
Right field:
Units:
Rate:
```

**Pass condition:** training action source can be classified as `controller_accepted` or, if unavailable, explicitly `operator_requested`.

---

## 10. Prove ODrive Telemetry Availability

- [ ] Open ODrive tooling if it is part of the existing hardware workflow.

```bash
odrivetool
```

- [ ] Determine whether each item can be exposed through ROS2.

```text
[ ] measured wheel velocity
[ ] encoder position/count
[ ] motor current
[ ] torque estimate
[ ] bus voltage
[ ] fault/error state
[ ] commanded velocity
[ ] controller state
```

- [ ] For each available signal, record:

```text
Field:
Unit:
ROS2 topic:
Message field:
Rate:
Timestamp source:
```

**Pass condition:** useful telemetry fields are known without inventing field names or semantics.

---

## 11. Prove the IMU Interface

- [ ] Find IMU topics.

```bash
ros2 topic list | grep -i imu
```

- [ ] Inspect the selected IMU topic.

```bash
ros2 topic info <imu_topic> -v
ros2 topic echo <imu_topic>
ros2 topic hz <imu_topic>
```

- [ ] Record which physical IMU is actually being used.

```text
[ ] camera-module IMU
[ ] BNO085
[ ] both
[ ] other:
```

- [ ] Record the interface.

```text
Topic:
Message type:
Rate:
Frame ID:
Timestamp source:
Orientation format:
Angular velocity populated?:
Linear acceleration populated?:
```

**Pass condition:** actual IMU source, message type, fields, timestamps, and rate are known. IMU remains optional for the VLA.

---

## 12. Prove the Camera Interface

- [ ] Search for ROS2 image topics.

```bash
ros2 topic list | grep -Ei "camera|image"
```

- [ ] Inspect candidate image topics.

```bash
ros2 topic info <image_topic> -v
ros2 topic hz <image_topic>
```

- [ ] Record both camera mappings.

```text
Front-left topic/device:
Front-right topic/device:
Message type:
Encoding:
Capture resolution:
Frame rate:
Timestamp source:
Frame ID:
Compressed or raw:
```

- [ ] If cameras are not ROS2 topics, inspect Linux video devices.

```bash
v4l2-ctl --list-devices
ls /dev/video*
```

- [ ] Inspect supported modes for each candidate device.

```bash
v4l2-ctl --device=/dev/video0 --list-formats-ext
```

- [ ] Physically verify which device is front-left and which is front-right.

**Known sensor-native resolution:** `3280 x 2464`

**Pass condition:** transport, physical camera mapping, runtime capture resolution/FPS, and timestamp source are known.

---

## 13. Grounding DINO Frame-Rate Check

> This step is only for **throughput / latency characterization**. It does not prove navigation quality, closed-loop autonomy, or final rover performance.

- [ ] Confirm the selected camera is visible to the existing OpenCV-based live grounding script.

```bash
python scripts/live_grounding.py \
    --camera 0 \
    --prompt "person" \
    --width 1280 \
    --height 720 \
    --fps 30 \
    --no-display \
    --no-record-video \
    --max-frames 300
```

- [ ] If `--camera 0` is not the verified front-left device, replace `0` with the physically confirmed camera index.

- [ ] If the IMX219 CSI camera is only exposed through GStreamer or ROS2 rather than a normal OpenCV camera index, mark this step blocked until that transport is connected to the grounding path. Do not invent a camera index.

- [ ] Find the newest grounding/tracking session.

```bash
SESSION=$(ls -td outputs/live_tracking/tracking_* | head -1)
echo "$SESSION"
```

- [ ] Generate the tracking/grounding performance summary.

```bash
python scripts/summarize_tracking_session.py "$SESSION"
```

- [ ] Inspect the summary.

```bash
cat "$SESSION/summary.json"
```

- [ ] Record these values.

```text
dino_latency_ms_p50:
dino_latency_ms_p95:
dino_calls_per_sec:
effective_target_update_fps:
tracker_fps_pure_tracking:
```

- [ ] Use DINO latency as a rough detector-only throughput sanity check.

```text
Approximate detector FPS ~= 1000 / DINO latency_ms
```

Examples:

```text
200 ms/inference ~= 5 detector inferences/sec
100 ms/inference ~= 10 detector inferences/sec
 50 ms/inference ~= 20 detector inferences/sec
```

- [ ] Keep these measurements separate.

```text
dino_calls_per_sec
    = how often the live pipeline actually invokes Grounding DINO

1000 / dino_latency_ms
    = approximate detector-only inference throughput

effective_target_update_fps
    = overall grounding + tracking target-update rate
```

The current live pipeline intentionally uses CSRT tracking between Grounding DINO verification calls, so `dino_calls_per_sec` can be much lower than the overall target-update FPS.

- [ ] Record the test conditions.

```text
Camera/device:
Resolution:
Requested FPS:
Actual camera FPS reported at startup:
Grounding DINO checkpoint:
Device (cuda/cpu):
Prompt:
Tracking enabled:
Semantic verification interval:
DINO latency P50:
DINO latency P95:
DINO calls/sec:
Effective target update FPS:
Tracker FPS:
```

**Pass condition:** Grounding DINO successfully processes real camera frames on the Jetson and the team captures detector latency plus effective live-pipeline FPS. This is a performance baseline only.

---

## 14. Prove Which Rover State Fields Actually Exist

- [ ] Determine the source for each canonical field.

```text
x_m
  available?:
  topic:
  field:

y_m
  available?:
  topic:
  field:

yaw_rad
  available?:
  topic:
  field:

linear_velocity_mps
  available?:
  topic:
  field:

angular_velocity_radps
  available?:
  topic:
  field:
```

- [ ] Do not fabricate unavailable state values.

**Pass condition:** each state field has a confirmed source or is explicitly identified as an integration blocker.

---

## 15. Prove the Jetson Environment

- [ ] Record kernel / architecture.

```bash
uname -a
```

- [ ] Record JetPack / L4T information.

```bash
cat /etc/nv_tegra_release
```

- [ ] Record memory.

```bash
free -h
```

- [ ] Record storage.

```bash
df -h
```

- [ ] Record current power mode without changing it.

```bash
sudo nvpmodel -q
```

- [ ] Run idle Jetson monitoring for approximately 20-30 seconds.

```bash
tegrastats --interval 1000
```

Stop with `Ctrl+C`.

- [ ] Record idle values.

```text
Idle RAM:
Idle GPU utilization:
Idle CPU utilization:
Idle VDD_IN:
Idle CPU temperature:
Idle GPU temperature:
Power mode:
```

**Pass condition:** Jetson software version, memory headroom, power mode, and idle resource baseline are captured.

---

## 16. Prove SmolVLA Can Load on the Jetson

> At the time this checklist was written, `scripts/benchmark_smolvla_jetson.py` was not yet present on `main`. Do not spend integration time writing it tonight.

- [ ] Run the existing VLA environment preflight.

```bash
python scripts/vla_smoke_test.py --preflight
```

- [ ] If a known checkpoint is already present locally, run one inference.

```bash
python scripts/vla_smoke_test.py \
    --checkpoint <checkpoint> \
    --inference-only
```

- [ ] Record:

```text
CUDA works?:
Model loads?:
One inference completes?:
Observed RAM during load/inference:
Board remains stable?:
```

**Pass condition:** model compatibility is known. Full Jetson performance characterization is a later benchmark task.

---

## 17. Prove Physical Motion Through the Existing Trusted Control Path

- [ ] Keep SmolVLA disconnected from the motors.

- [ ] Ensure the team's physical emergency-stop process is immediately available.

- [ ] At low speed, command forward.

- [ ] At low speed, command reverse.

- [ ] At low speed, command left.

- [ ] At low speed, command right.

- [ ] Command stop.

- [ ] During movement, observe the command topic.

```bash
ros2 topic echo <command_topic>
```

- [ ] If available, observe controller-applied feedback simultaneously.

```bash
ros2 topic echo <accepted_command_topic>
```

**Pass condition:** commanded signs/units match actual wheel motion and stop behavior is confirmed.

---

## 18. Final Integration Gate

Do not call initial integration complete until these are checked or explicitly marked unresolved.

- [ ] Exact left/right wheel velocity command topic known.
- [ ] ROS2 command message type known.
- [ ] Left/right message field names known.
- [ ] Units confirmed as m/s at the VLA/dataset boundary.
- [ ] Left wheel positive sign physically verified.
- [ ] Right wheel positive sign physically verified.
- [ ] Command update rate measured.
- [ ] Watchdog / timeout behavior known.
- [ ] Minimum and maximum per-wheel velocity limits known.
- [ ] Accepted/applied command availability known.
- [ ] Measured wheel velocity source known if available.
- [ ] Useful ODrive telemetry fields identified.
- [ ] Front-left camera interface and mapping known.
- [ ] Front-right camera interface and mapping known.
- [ ] Camera runtime resolution and FPS measured.
- [ ] Camera timestamp source known.
- [ ] Physical IMU selected.
- [ ] IMU topic/type/rate known.
- [ ] Sources for the canonical rover-state fields identified.
- [ ] Jetson power mode recorded.
- [ ] Jetson idle utilization baseline recorded.
- [ ] Grounding DINO real-camera latency and effective FPS baseline captured.
- [ ] SmolVLA CUDA/model-load compatibility checked if time permits.

---

## 19. What NOT to Do Tonight

- [ ] Do **not** connect SmolVLA directly to the physical motors.
- [ ] Do **not** train or fine-tune SmolVLA.
- [ ] Do **not** invent ROS2 topics, field names, limits, rates, or state values.
- [ ] Do **not** bypass collection preflight with fake hardware settings.
- [ ] Do **not** change `nvpmodel`, clocks, fan settings, governors, or thermal configuration just to improve numbers.
- [ ] Do **not** treat synthetic fixture data as physical rover evidence.
- [ ] Do **not** modify navigation/SLAM-owned components unless explicitly coordinated.

---

## 20. Definition of Success for Tonight

- [ ] Existing manual rover control works safely.
- [ ] Physical wheel-command signs and units are proven.
- [ ] Command rate and watchdog behavior are known.
- [ ] Camera interfaces are proven.
- [ ] IMU interface is proven or clearly unresolved.
- [ ] Telemetry/state interfaces are proven or clearly unresolved.
- [ ] ODrive/controller feedback availability is known.
- [ ] Jetson environment baseline is captured.
- [ ] Current dataset collector preflight blockers can each be mapped to a specific adapter/configuration task.

**Next milestone after tonight:** implement the real camera, telemetry, teleop-command, and controller-feedback adapters so:

```bash
python scripts/collect_rover_dataset.py \
    --config configs/teleop_collection.yaml \
    --preflight-only
```

returns:

```text
READY
```

Only after that should the team record the first physical Schema 2.0 teleoperation episode.
