        self.name = name
        self.optional = optional
        self.topic = topic
        self.message_type_name = "sensor_msgs/msg/Image"
        self.device_id = device_id or topic
        self.clock_source = "host_monotonic_receipt_alignment; ROS header retained diagnostically"
        self.last_timestamp_source: Optional[str] = None
        self.last_source_timestamp_s: Optional[float] = None
        self._last_generation_read = 0
        self._bridge = bridge
        self._preflight_timeout_s = preflight_timeout_s
        self._key = f"camera:{name}"
        # Camera drivers commonly publish sensor streams with BEST_EFFORT
        # reliability. Matching ROS2's standard sensor-data QoS avoids the
        # incompatible default RELIABLE subscription that can discover the
        # topic but never receive frames.
        try:
            from rclpy.qos import qos_profile_sensor_data
            camera_qos = qos_profile_sensor_data
        except Exception:
            camera_qos = 10
        bridge.subscribe(
            self._key,
            topic,
            sensor_msgs.msg.Image,
            has_header=True,
            qos=camera_qos,
        )

    def preflight(self) -> SourceStatus:
        if self._bridge.topic_publisher_count(self.topic) == 0:
            detail = f"no publisher seen yet on {self.topic}"
            entry, _ = wait_for_sample(self._bridge, self._key, timeout_s=self._preflight_timeout_s)
            if entry is None:
                return SourceStatus(self.name, ok=False, detail=detail, optional=self.optional)
        entry, _ = wait_for_sample(self._bridge, self._key, timeout_s=self._preflight_timeout_s)
        if entry is None:
            return SourceStatus(self.name, ok=False,
                                detail=f"no frame received on {self.topic} within {self._preflight_timeout_s}s",
                                optional=self.optional)
        try:
            image_message_to_rgb_array(entry.value)
        except Exception as exc:  # noqa: BLE001 -- surfaced as a preflight failure, not a crash
            return SourceStatus(self.name, ok=False, detail=f"received a frame on {self.topic} but could not decode it: {exc}",
                                optional=self.optional)
        return SourceStatus(self.name, ok=True,
                            detail=f"{self.topic} ({entry.timestamp_source} timestamp)", optional=self.optional)

    def read(self) -> Optional[CameraFrame]:
        entry = self._bridge.latest(self._key)
        if entry is None or entry.generation == self._last_generation_read:
            return None
        self._last_generation_read = entry.generation
        self.last_timestamp_source = entry.source_timestamp_source
        self.last_source_timestamp_s = entry.source_timestamp_s
        image = image_message_to_rgb_array(entry.value)
        return CameraFrame(
            camera_name=self.name,
            timestamp_s=entry.timestamp_s,
            device_id=self.device_id,
            image=image,
        )



class Ros2OdriveTelemetrySource(RobotStateSource):
    """Read-only aggregate over six independently published ODrive scalars.

    All persisted timestamps use host-monotonic callback receipt time. A
    snapshot is emitted at most once per new generation signature and only
    when every required field is present within max_skew_s, preventing stale
    mixed-age rows from looking coherent.
    """

    declared_fields = ODRIVE_FIELD_NAMES

    def __init__(
        self,
        name: str,
        bridge: Ros2TeleopBridge,
        topics: dict[str, Any],
        *,
        msg_type_name: str = "std_msgs/Float32",
        preflight_timeout_s: float = 3.0,
        max_skew_s: float = 0.075,
    ):
        missing = [f for f in ODRIVE_FIELD_NAMES if f not in topics]
        if missing:
            raise ValueError(
                f"Ros2OdriveTelemetrySource requires a topic for every one of {ODRIVE_FIELD_NAMES}; missing {missing}"
            )
        if max_skew_s < 0:
            raise ValueError("max_skew_s must be >= 0")

        self.name = name
        self.clock_source = "host_monotonic_receipt_alignment"
        self._bridge = bridge
        self._preflight_timeout_s = preflight_timeout_s
        self._max_skew_s = max_skew_s
        self._keys = {f: f"odrive:{f}" for f in ODRIVE_FIELD_NAMES}
        self._last_generation_signature: Optional[tuple[int, ...]] = None
        self._topics: dict[str, str] = {}
        self._message_types_by_field: dict[str, str] = {}

        for field_name, spec in topics.items():
            if isinstance(spec, str):
                topic = spec
                field_type_name = msg_type_name
            elif isinstance(spec, dict):
                topic = str(spec.get("topic") or "")
                field_type_name = str(spec.get("message_type") or msg_type_name)
            else:
                raise ValueError(f"ODrive topic spec for {field_name!r} must be a string or mapping")
            if not topic:
                raise ValueError(f"ODrive topic for {field_name!r} is empty")
            self._topics[field_name] = topic
            self._message_types_by_field[field_name] = field_type_name
            bridge.subscribe(
                self._keys[field_name],
                topic,
                resolve_message_type(field_type_name),
                has_header=False,
            )

        self.message_type_name = ",".join(sorted(set(self._message_types_by_field.values())))

    @property
    def topic(self) -> str:
        return ",".join(f"{f}={t}" for f, t in sorted(self._topics.items()))

    def preflight(self) -> SourceStatus:
        missing_publishers = [
            f for f, topic in self._topics.items()
            if self._bridge.topic_publisher_count(topic) == 0
        ]
        rates: list[float] = []
        for f in ODRIVE_FIELD_NAMES:
            wait_for_sample(self._bridge, self._keys[f], timeout_s=self._preflight_timeout_s)
            rate = self._bridge.rate_hz(self._keys[f])
            if rate is not None:
                rates.append(rate)

        sample = self.read()
        if sample is None:
            entries = [self._bridge.latest(self._keys[f]) for f in ODRIVE_FIELD_NAMES]
            if any(entry is None for entry in entries):