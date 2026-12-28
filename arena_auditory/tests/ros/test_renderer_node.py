from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pytest

ROBOT = "probe"
STEMS = ("raw_array", "stem_motor", "stem_pedestrian", "stem_ambient")


def _spin_until(nodes: list[object], predicate: Callable[[], bool], timeout_sec: float = 30.0) -> None:
    import rclpy

    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        for node in nodes:
            rclpy.spin_once(node, timeout_sec=0.01)
        if predicate():
            return
    raise AssertionError("timed out waiting for the renderer")


def _fleet(namespace: str) -> object:
    from arena_runtime_msgs.msg import RobotDescriptor, RobotFleet, RobotState

    fleet = RobotFleet()
    fleet.robots.append(RobotState(descriptor=RobotDescriptor(name=ROBOT, model="jackal", ns=f"{namespace}/{ROBOT}", frame=ROBOT)))
    return fleet


class Harness:
    """A renderer node built inside an event loop, in a unique namespace with its own /clock topic."""

    def __init__(self, *, role: str = "array", sim_time: bool = True, extra: dict[str, object] | None = None) -> None:
        from arena_auditory.renderer_node import RendererNode
        from rclpy.parameter import Parameter

        suffix = uuid.uuid4().hex[:8]
        self.namespace = f"/renderer_test_{suffix}"
        self.clock_topic = f"{self.namespace}/clock"
        overrides = {
            "use_sim_time": sim_time,
            "render.role": role,
            "render.lockstep.enabled": False,
            "array.spec": "four_mic",
            "output.device": "none",
            "output.enabled": False,
            "tdoa.enabled": False,
            **(extra or {}),
        }
        self.loop = asyncio.new_event_loop()

        async def build() -> RendererNode:
            return RendererNode(
                namespace=self.namespace,
                parameter_overrides=[Parameter(name, value=value) for name, value in overrides.items()],
                cli_args=["--ros-args", "-r", f"/clock:={self.clock_topic}"],
            )

        self.node = self.loop.run_until_complete(build())

    def close(self) -> None:
        self.node.destroy_node()
        self.loop.close()


@pytest.fixture
def array_harness(rclpy_context: object) -> Iterator[Harness]:
    harness = Harness()
    harness.node._on_fleet(_fleet(harness.namespace))
    yield harness
    harness.close()


@pytest.fixture
def spec_harness(request: pytest.FixtureRequest, rclpy_context: object) -> Iterator[Harness]:
    harness = Harness(extra={"array.spec": request.param})
    harness.node._on_fleet(_fleet(harness.namespace))
    yield harness
    harness.close()


def test_sim_time_rendering_rides_the_node_clock_without_a_second_clock_subscription(array_harness: Harness) -> None:
    from arena_rclpy_mixins.node import ArenaMixinNode
    from rclpy.parameter import Parameter

    async def build() -> ArenaMixinNode:
        return ArenaMixinNode(
            "renderer_base",
            namespace=array_harness.namespace,
            parameter_overrides=[Parameter("use_sim_time", value=True)],
            cli_args=["--ros-args", "-r", f"/clock:={array_harness.clock_topic}"],
        )

    base = array_harness.loop.run_until_complete(build())
    try:
        base_topics = [subscription.topic_name for subscription in base.subscriptions]
    finally:
        base.destroy_node()
    topics = [subscription.topic_name for subscription in array_harness.node.subscriptions]
    assert topics.count(array_harness.clock_topic) == base_topics.count(array_harness.clock_topic)
    assert "/clock" not in topics


@pytest.mark.parametrize(
    ("spec_harness", "block_size", "sample_rate", "names"),
    [
        ("four_mic", 320, 16000, ["front_left", "front_right", "rear_left", "rear_right"]),
        ("stereo", 512, 44100, ["left", "right"]),
        ("mono", 512, 44100, ["mono"]),
    ],
    indirect=["spec_harness"],
)
def test_each_clock_step_renders_one_block_on_raw_and_every_stem(spec_harness: Harness, block_size: int, sample_rate: int, names: list[str]) -> None:
    import rclpy
    from arena_robots_msgs.msg import AudioFrame
    from rosgraph_msgs.msg import Clock

    node = spec_harness.node
    driver = rclpy.create_node(f"renderer_clock_driver_{uuid.uuid4().hex[:8]}", namespace=spec_harness.namespace)
    clock_pub = driver.create_publisher(Clock, spec_harness.clock_topic, 10)
    frames: dict[str, list[AudioFrame]] = {name: [] for name in STEMS}
    topics = {name: f"{spec_harness.namespace}/{ROBOT}/audio/{name}" for name in STEMS}
    for name, received in frames.items():
        driver.create_subscription(AudioFrame, topics[name], received.append, 10)
    try:
        _spin_until([driver, node], lambda: clock_pub.get_subscription_count() > 0 and all(driver.count_publishers(topic) > 0 for topic in topics.values()))
        for step in range(3):
            stamp = Clock()
            stamp.clock.sec = 10
            stamp.clock.nanosec = step * block_size * 1_000_000_000 // sample_rate
            clock_pub.publish(stamp)
            _spin_until([driver, node], lambda count=step + 1: all(len(received) >= count for received in frames.values()))
    finally:
        driver.destroy_node()

    raw = frames["raw_array"]
    assert len(raw) == 3
    assert [frame.header.stamp.nanosec for frame in raw] == [round(step * block_size * 1e9 / sample_rate) for step in range(3)]
    assert all(frame.header.stamp.sec == 10 for frame in raw)
    assert all(len(frame.data) == len(names) * block_size and frame.frame_count == block_size for frame in raw)
    assert all(list(frame.channel_names) == names for frame in raw)
    assert [len(received) for received in frames.values()] == [3, 3, 3, 3]


def _source(**fields: object) -> object:
    from arena_auditory_msgs.msg import SoundSource

    source = SoundSource(reference_distance_m=1.0, active=True, level_db=60.0)
    for name, value in fields.items():
        setattr(source, name, value)
    return source


def _reception(listener_id: str, level_db: float = 50.0) -> object:
    from arena_auditory_msgs.msg import SoundReception

    return SoundReception(listener_id=listener_id, received_level_db=level_db, direct_delay_s=0.001, audible=True)


def _batch(*, source, reception) -> object:
    from arena_auditory_msgs.msg import ContinuousReceptions

    return ContinuousReceptions(
        source=source,
        listener_id=[reception.listener_id],
        listener_position=[reception.listener_position.x, reception.listener_position.y, reception.listener_position.z],
        distance_m=[reception.distance_m],
        bearing_rad=[reception.bearing_rad],
        received_level_db=[reception.received_level_db],
        threshold_db=[reception.threshold_db],
        direct_delay_s=[reception.direct_delay_s],
        audible=[reception.audible],
        occluded=[reception.occluded],
        stopped=[False],
        source_zone=[reception.source_zone],
        listener_zone=[reception.listener_zone],
        backend=[reception.backend],
        used_fallback=[reception.used_fallback],
        fallback_reason=[reception.fallback_reason],
        portal_offset=[0, 0],
        zone_offset=[0, 0],
        route_loss_db=[reception.route_loss_db],
        rir_key=[reception.rir_key],
    )


def _drivetrain_state(seed: int, *, kind: str = "motor") -> object:
    return _batch(
        source=_source(
            id="robot:other",
            kind=kind,
            asset_id="motor",
            variant_id="jackal_drivetrain",
            model="drivetrain",
            agent_kind="robot",
            agent_name="other",
            seed=seed,
            state_names=["left_velocity_mps", "right_velocity_mps"],
            state_values=[0.5, 0.5],
        ),
        reception=_reception(f"array:{ROBOT}:front_left"),
    )


@pytest.mark.usefixtures("default_sounds")
def test_drivetrain_seed_change_rebinds_the_source_on_the_prewarmed_field(array_harness: Harness) -> None:
    from arena_auditory.sources.drivetrain import cache_bytes

    node = array_harness.node
    held = cache_bytes()
    node._on_continuous(_drivetrain_state(910001))
    target = node._targets[ROBOT]
    assert target.streams["robot:other"].seed == 910001

    node._on_continuous(_drivetrain_state(910002))

    assert target.streams["robot:other"].seed == 910002
    assert held > 0
    assert cache_bytes() == held


def _own_drivetrain_state(mic: str) -> object:
    return _batch(
        source=_source(
            id=f"robot:{ROBOT}:motor",
            kind="motor",
            asset_id="motor",
            variant_id="jackal_drivetrain",
            model="drivetrain",
            agent_kind="robot",
            agent_name=ROBOT,
            seed=5,
            state_names=["left_velocity_mps", "right_velocity_mps"],
            state_values=[0.5, 0.5],
        ),
        reception=_reception(f"array:{ROBOT}:{mic}"),
    )


@pytest.mark.usefixtures("default_sounds")
def test_own_drivetrain_reaches_each_microphone_from_every_drive_point(array_harness: Harness) -> None:
    from arena_auditory.params import MotorGroup
    from arena_auditory.propagation.self_path import drive_distances
    from arena_robots.audio import SPEED_OF_SOUND_MPS

    node = array_harness.node
    for mic in node.spec.mics:
        node._on_continuous(_own_drivetrain_state(mic.name))
    node._on_continuous(_drivetrain_state(5))
    target = node._targets[ROBOT]
    own = target.streams[f"robot:{ROBOT}:motor"]
    other = target.streams["robot:other"]
    points = MotorGroup.defaults()[MotorGroup.DRIVE_POINTS_M.field]
    distances = np.asarray([drive_distances(points, mic.position_m) for mic in node.spec.mics])
    gains = np.asarray(own.gains).reshape(distances.shape)

    assert own.own_robot
    assert own.paths == len(points)
    np.testing.assert_allclose(own.delay_samples, (distances / SPEED_OF_SOUND_MPS * node.sample_rate).reshape(-1))
    np.testing.assert_allclose(gains * distances, gains[0, 0] * distances[0, 0])
    assert own.delay_samples[0:2] != own.delay_samples[2:4]
    assert not other.own_robot
    assert other.paths == 1
    assert len(other.gains) == len(other.delay_samples) == node.spec.channels


def test_output_switches_gate_their_stems_in_the_workstation_mix(array_harness: Harness) -> None:
    from arena_auditory.render.core import RenderResult
    from rclpy.parameter import Parameter

    node = array_harness.node
    ped = np.full((4, 8), 0.5, dtype=np.float32)
    ambient = np.full((4, 8), 0.25, dtype=np.float32)
    motor = np.full((4, 8), 0.5, dtype=np.float32)
    result = RenderResult(raw=np.clip(ped + ambient + motor, -1.0, 1.0), ped=ped, ambient=ambient, motor=motor, clipped_samples=32)

    assert node._audible_mix(result) is result.raw
    node.set_parameters([Parameter("output.motor.enabled", value=False)])
    np.testing.assert_allclose(node._audible_mix(result), 0.75)
    node.set_parameters([Parameter("output.ambient.enabled", value=False)])
    np.testing.assert_allclose(node._audible_mix(result), 0.5)
    node.set_parameters([Parameter("output.motor.enabled", value=True)])
    np.testing.assert_allclose(node._audible_mix(result), 1.0)


@pytest.fixture
def steady_harness(rclpy_context: object, default_sounds: object) -> Iterator[Harness]:
    harness = Harness(sim_time=False)
    harness.node._on_fleet(_fleet(harness.namespace))
    yield harness
    harness.close()


def _heard(kind: str, asset_id: str, variant_id: str, agent_kind: str, event_id: str) -> object:
    from arena_auditory_msgs.msg import HeardSoundEvent

    return HeardSoundEvent(
        source=_source(id=event_id, kind=kind, asset_id=asset_id, variant_id=variant_id, model="wav", agent_kind=agent_kind, agent_name="emitter"),
        reception=_reception(f"array:{ROBOT}:rear_left"),
    )


def _loop_state(kind: str, asset_id: str, variant_id: str, source_id: str) -> object:
    return _batch(
        source=_source(id=source_id, kind=kind, asset_id=asset_id, variant_id=variant_id, model="wav_loop", agent_kind="environment", loop=True),
        reception=_reception(f"array:{ROBOT}:front_right"),
    )


def _wait_for_loads(harness: Harness) -> None:
    target = harness.node._targets[ROBOT]
    futures = [load.future for load in target.event_loads.values() if load.future is not None]
    futures += [pending.future for pending in target.continuous_pending.values()]
    deadline = time.monotonic() + 30.0
    while not all(future.done() for future in futures):
        assert time.monotonic() < deadline, "sample decode timed out"
        time.sleep(0.05)
    harness.node._poll_loads(target)


def test_renderer_routes_each_source_to_the_stem_of_its_library_kind(steady_harness: Harness) -> None:
    node = steady_harness.node
    node._on_heard(_heard("footstep", "footstep", "footstep_default_01", "pedestrian", "footstep:1"))
    node._on_heard(_heard("speech", "greeting", "greeting_01", "pedestrian", "speech:pedestrian"))
    node._on_heard(_heard("speech", "greeting", "greeting_01", "robot", "speech:robot"))
    node._on_continuous(_loop_state("music", "radio_loop", "radio_loop_01", "radio"))
    node._on_continuous(_loop_state("alarm", "alarm_loop", "alarm_loop_01", "alarm"))
    node._on_continuous(_drivetrain_state(5))
    _wait_for_loads(steady_harness)

    target = node._targets[ROBOT]
    clip_stems = sorted((clip.asset_key, clip.stem) for clip in target.pending_clips)
    assert len(clip_stems) == 3
    assert {stem for _, stem in clip_stems} == {"pedestrian"}
    assert {key.split("#")[0] for key, _ in clip_stems} == {"footstep", "greeting"}
    assert target.continuous[("radio", 1)].stem == "ambient"
    assert target.continuous[("alarm", 1)].stem == "ambient"
    assert target.streams["robot:other"].stem == "motor"


def test_the_ambient_bed_puts_one_loop_per_microphone_at_its_a_weighted_level(rclpy_context: object) -> None:
    from arena_auditory.render.dsp import mems_gain
    from arena_auditory.renderer_node import BED_SOURCE_ID
    from arena_auditory.synthetic import a_weighted_rms, bed_key, bed_seed

    harness = Harness(sim_time=False, extra={"render.bed.enabled": True, "render.bed.level_dba": 40.0})
    try:
        harness.node._on_fleet(_fleet(harness.namespace))
        target = harness.node._targets[ROBOT]
        voices = [target.continuous[(BED_SOURCE_ID, channel)] for channel in range(4)]
        samples = [harness.node._samples[voice.asset_key] for voice in voices]

        assert [voice.asset_key for voice in voices] == [bed_key(bed_seed(ROBOT), channel) for channel in range(4)]
        assert all(voice.stem == "ambient" and voice.loop for voice in voices)
        assert [voice.gain for voice in voices] == [mems_gain(40.0, a_weighted_rms(sample.samples, 16000)) for sample in samples]
        harness.node._reset_voices()
        assert (BED_SOURCE_ID, 0) in target.continuous
    finally:
        harness.close()


def test_without_the_bed_the_array_carries_no_bed_voice(array_harness: Harness) -> None:
    from arena_auditory.renderer_node import BED_SOURCE_ID

    assert all(key[0] != BED_SOURCE_ID for key in array_harness.node._targets[ROBOT].continuous)


def test_continuous_source_without_updates_stops_after_the_stale_window(steady_harness: Harness) -> None:
    from arena_auditory.renderer_node import CONTINUOUS_STALE_S

    node = steady_harness.node
    node._on_continuous(_drivetrain_state(5))
    target = node._targets[ROBOT]
    gate = target.gates["robot:other"]
    gate.updated_ns = node._steady_clock.now().nanoseconds
    node._expire_gates(target)
    assert target.streams["robot:other"].active

    gate.updated_ns = node._steady_clock.now().nanoseconds - int((CONTINUOUS_STALE_S + 0.1) * 1e9)
    node._expire_gates(target)
    assert not target.streams["robot:other"].active
    assert "robot:other" not in target.gates


@pytest.mark.usefixtures("default_sounds")
def test_continuous_channel_past_the_max_age_stops_while_a_fresh_channel_keeps_rendering(array_harness: Harness) -> None:
    import rclpy
    from rclpy.parameter import Parameter
    from rosgraph_msgs.msg import Clock

    node = array_harness.node
    driver = rclpy.create_node(f"renderer_clock_driver_{uuid.uuid4().hex[:8]}", namespace=array_harness.namespace)
    clock_pub = driver.create_publisher(Clock, array_harness.clock_topic, 10)
    try:
        _spin_until([driver, node], lambda: clock_pub.get_subscription_count() > 0)
        now = Clock()
        now.clock.sec = 20
        clock_pub.publish(now)
        _spin_until([driver, node], lambda: node.sim_time.to_nanoseconds() == 20_000_000_000)
    finally:
        driver.destroy_node()
    assert node.set_parameters([Parameter("render.continuous.max_age_s", value=1.0)])[0].successful

    fresh = _drivetrain_state(5)
    fresh.header.stamp.sec = 19
    fresh.header.stamp.nanosec = 500_000_000
    stale = _drivetrain_state(5)
    stale.listener_id[0] = f"array:{ROBOT}:rear_right"
    stale.header.stamp.sec = 18
    node._on_continuous(fresh)
    node._on_continuous(stale)
    target = node._targets[ROBOT]
    front_left, rear_right = node.spec.channel_names.index("front_left"), node.spec.channel_names.index("rear_right")
    assert target.streams["robot:other"].active_channels[rear_right]

    node._expire_receptions(target)

    stream = target.streams["robot:other"]
    assert stream.active_channels[front_left]
    assert not stream.active_channels[rear_right]
    assert stream.gains[rear_right] == 0.0
    assert stream.gains[front_left] > 0.0
    assert set(target.gates["robot:other"].receptions) == {front_left}


def test_heard_event_starts_one_block_past_the_next_unrendered_block(steady_harness: Harness) -> None:
    node = steady_harness.node
    node._skip(5)
    node._on_heard(_heard("footstep", "footstep", "footstep_default_01", "pedestrian", "footstep:anchor"))
    anchor = node._sample_index + node.block_size
    assert node._targets[ROBOT].event_loads["footstep:anchor"].anchor == anchor
    _wait_for_loads(steady_harness)

    clips = node._targets[ROBOT].pending_clips
    assert [clip.anchor for clip in clips] == [anchor]
    assert clips[0].start >= anchor


def test_event_decoded_after_blocks_rendered_is_rescheduled_one_block_past_the_render_cursor(steady_harness: Harness) -> None:
    node = steady_harness.node
    node._on_heard(_heard("footstep", "footstep", "footstep_default_01", "pedestrian", "footstep:cold"))
    node._skip(4)
    _wait_for_loads(steady_harness)

    clips = node._targets[ROBOT].pending_clips
    assert [clip.anchor for clip in clips] == [node._sample_index + node.block_size]
    assert clips[0].start >= node._sample_index + node.block_size


def _impulse(key: str) -> object:
    from arena_auditory_msgs.msg import RoomImpulse

    return RoomImpulse(key=key, sample_rate_hz=16000, lead_samples=0, samples=[1.0, 0.5, 0.25, 0.125])


@pytest.fixture
def rir_harness(rclpy_context: object, default_sounds: object) -> Iterator[Harness]:
    harness = Harness(sim_time=False, extra={"render.rir.enabled": True})
    harness.node._on_fleet(_fleet(harness.namespace))
    yield harness
    harness.close()


def test_event_impulse_arriving_one_poll_late_is_applied_to_a_reanchored_clip(rir_harness: Harness) -> None:
    node = rir_harness.node
    target = node._targets[ROBOT]
    event = _heard("footstep", "footstep", "footstep_default_01", "pedestrian", "footstep:late_room")
    event.reception.rir_key = "room:late"
    node._on_heard(event)
    _wait_for_loads(rir_harness)
    assert target.pending_clips == []

    node._skip(1)
    node._on_impulse(_impulse("room:late"))
    node._poll_loads(target)

    clips = target.pending_clips
    assert [clip.rir_key for clip in clips] == ["room:late"]
    assert clips[0].anchor == node._sample_index + node.block_size


def test_event_without_its_impulse_renders_dry_once_the_wait_block_passed(rir_harness: Harness) -> None:
    from arena_auditory.renderer_node import IMPULSE_WAIT_BLOCKS

    node = rir_harness.node
    target = node._targets[ROBOT]
    event = _heard("footstep", "footstep", "footstep_default_01", "pedestrian", "footstep:lost_room")
    event.reception.rir_key = "room:lost"
    node._on_heard(event)
    _wait_for_loads(rir_harness)
    assert target.pending_clips == []

    node._skip(IMPULSE_WAIT_BLOCKS)
    node._poll_loads(target)

    clips = target.pending_clips
    assert [clip.rir_key for clip in clips] == [""]
    assert clips[0].anchor == node._sample_index + node.block_size


def test_continuous_voice_waits_for_the_impulse_of_its_first_room(rir_harness: Harness) -> None:
    node = rir_harness.node
    target = node._targets[ROBOT]
    state = _loop_state("music", "radio_loop", "radio_loop_01", "radio")
    state.rir_key[0] = "room:radio"
    node._on_continuous(state)
    _wait_for_loads(rir_harness)
    assert ("radio", 1) in target.continuous_pending
    assert target.continuous == {}

    node._skip(1)
    node._on_impulse(_impulse("room:radio"))
    node._poll_loads(target)

    assert target.continuous_pending == {}
    assert target.continuous[("radio", 1)].rir_key == "room:radio"


def test_robot_speech_streamed_as_a_robot_source_still_takes_the_speech_stem(steady_harness: Harness) -> None:
    node = steady_harness.node
    node._on_continuous(_drivetrain_state(6, kind="speech"))
    assert node._targets[ROBOT].streams["robot:other"].stem == "pedestrian"


def test_listener_renderer_wants_output_only_once_a_listener_is_selected(rclpy_context: object) -> None:
    from rclpy.parameter import Parameter

    harness = Harness(role="listener")
    node = harness.node
    try:
        assert node._idle()
        assert not node._wants_output("auto")
        assert node._routes == {}
        assert node._output is None

        node.set_parameters([Parameter("listener.id", value="microphone:runtime:1")])

        assert not node._idle()
        assert node._wants_output("auto")
        assert not node._wants_output("none")
        assert list(node._routes) == ["microphone:runtime:1"]
        assert node._output is None
    finally:
        harness.close()

def test_usar_worker_at_one_meter_is_calibrated_and_can_pause_without_muting_ambient(rclpy_context: object) -> None:
    from arena_rclpy_mixins.params import configure
    from arena_robots.audio import dbfs_to_spl, rms_from_dbfs
    from std_msgs.msg import Header

    from arena_auditory.materials import default_catalog
    from arena_auditory.params import BackendName, Level3Group, PortalGroup, PropagationGroup, RirGroup
    from arena_auditory.propagation import Emission, Listener, PortalConfig, PropagationConfig, PropagationScene, Propagator, RirConfig, continuous_batch
    from arena_auditory.render.core import render_block
    from arena_auditory.renderer_node import BED_SOURCE_ID
    from arena_auditory.synthetic import a_weighted_rms
    from arena_auditory.usar_audio import worker_source
    from arena_auditory.usar_timing import Fixture, seconds_ns

    fixture = Fixture("tuning", 7, "worker", (1.0, 2.0), 75.0, 1.0, ("jackal_1",), {"call_1": seconds_ns(1)}, seconds_ns(10), seconds_ns(2), seconds_ns(1))
    source = worker_source(fixture, 1, 0, (0.0, 0.0), active=True)
    config = configure(PropagationConfig, PropagationGroup, Level3Group, backend=BackendName.LEGACY, rir=configure(RirConfig, RirGroup), portal=configure(PortalConfig, PortalGroup))
    engine = Propagator(config, default_catalog())
    engine.set_scene(PropagationScene())
    mic = Listener.at(f"array:{ROBOT}:front_right", (2.0, 2.0, 0.25))
    reception = engine.propagate(Emission.from_source(source, source.position), mic)
    assert reception.received_level_db == pytest.approx(75.0)
    harness = Harness(sim_time=False, extra={"render.bed.enabled": True, "render.bed.level_dba": 40.0})
    try:
        node = harness.node
        node._on_fleet(_fleet(harness.namespace))
        message = source.to_msg()
        node._on_continuous(continuous_batch(Header(), message, [reception], [False]))
        _wait_for_loads(harness)
        target = node._targets[ROBOT]
        voice = target.continuous[(source.id, 1)]
        sample = node._samples[voice.asset_key]
        sound = voice.gain * sample.samples
        level_dbfs = 20.0 * np.log10(a_weighted_rms(sound, node.sample_rate) / rms_from_dbfs(0.0))
        level_dba = dbfs_to_spl(level_dbfs, node.spec.sensitivity_dbfs_at_94_dbspl)
        assert voice.stem == "motor"
        assert level_dba == pytest.approx(75.0, abs=0.01)
        audible = render_block(target.state, node._collect_inputs(target), node._params)
        assert np.any(audible.motor[1]) and np.any(audible.ambient[1])
        ambient = target.continuous[(BED_SOURCE_ID, 1)]
        message.active = False
        node._on_continuous(continuous_batch(Header(), message, [reception], [False]))
        assert (source.id, 1) not in target.continuous
        assert target.continuous[(BED_SOURCE_ID, 1)] is ambient
        quiet = render_block(target.state, node._collect_inputs(target), node._params)
        assert not np.any(quiet.motor[1]) and np.any(quiet.ambient[1])
    finally:
        harness.close()


def test_usar_commands_and_ack_replay_on_the_sim_clock(array_harness: Harness, tmp_path: Path) -> None:
    import json
    from types import SimpleNamespace

    import rclpy
    from arena_auditory_msgs.msg import ContinuousAudioSourceState
    from arena_rclpy_mixins.qos import reliable
    from arena_runtime_msgs.msg import EpisodeRecord
    from diagnostic_msgs.msg import KeyValue
    from rosgraph_msgs.msg import Clock
    from std_msgs.msg import Bool, Header, String

    from arena_auditory.constants import USAR_AUDIO_ACK
    from arena_auditory.usar_audio import UsarAudio
    from arena_auditory.usar_timing import seconds_ns

    path = tmp_path / "fixture.yaml"
    path.write_text("""world: tuning
config: {seed: 7, worker_level_dba: 75, call_phases_s: [1, 6], call_cycle_s: 10, call_on_s: 2, answer_delay_s: 1}
worker: {name: worker, reference_distance_m: 1}
robots:
  - {name: worker, model: tiago, start: [1, 3, 0]}
  - {name: jackal_1, model: jackal, start: [2, 3, 0]}
callers: [{name: caller_1}, {name: caller_2}]
""")
    node = array_harness.node
    driver = rclpy.create_node(f"usar_driver_{uuid.uuid4().hex[:8]}", namespace=array_harness.namespace)
    clock_pub = driver.create_publisher(Clock, array_harness.clock_topic, 10)
    acks: list[dict] = []
    sub = driver.create_subscription(String, USAR_AUDIO_ACK, lambda msg: acks.append(json.loads(msg.data)), reliable(64))
    outgoing: list[ContinuousAudioSourceState] = []
    adapter = UsarAudio(node, str(path), outgoing.append)
    world = SimpleNamespace(name="tuning", offset=(0.0, 0.0))
    record = EpisodeRecord(episode_id=3, world="tuning", seed=7, outcome_state=EpisodeRecord.RUNNING, modes=[KeyValue(key="robots", value="team_search")])
    record.start_time.sec = 30

    def clock(seconds: float) -> None:
        msg = Clock()
        msg.clock.sec, msg.clock.nanosec = divmod(seconds_ns(seconds), 1_000_000_000)
        clock_pub.publish(msg)
        _spin_until([driver, node], lambda: node.sim_time.to_nanoseconds() == seconds_ns(seconds))

    def send(request: str, operation: str, actor: str, at: float, **fields: object) -> None:
        adapter._on_command(String(data=json.dumps(dict(request_id=request, episode_id=3, operation=operation, actor=actor, at_ns=seconds_ns(at), **fields))))

    try:
        _spin_until([driver, node], lambda: clock_pub.get_subscription_count() > 0 and sub.get_publisher_count() > 0)
        clock(30)
        adapter._on_episode(record)
        source = _source(id="environment:env_0/call_1", kind="speech", asset_id="greeting", model="wav_loop", agent_kind="environment", agent_name="call_1")
        assert adapter.intercept(ContinuousAudioSourceState(header=Header(frame_id="map", stamp=record.start_time), source=source))
        send("pause", "pause", "worker", 31, duration_ns=seconds_ns(3))
        send("cue", "call_out", "jackal_1", 31)
        clock(31)
        adapter.tick(world, "map")
        worker, caller = [state.source for state in outgoing[-2:]]
        assert not worker.active and caller.active
        first_program = caller.program_start
        assert adapter.current_worker(worker) is worker
        send("pause", "pause", "worker", 31, duration_ns=seconds_ns(3))
        _spin_until([driver, node], lambda: any(ack.get("duplicate") for ack in acks))
        retry = next(ack for ack in acks if ack.get("duplicate"))
        assert retry["worker_applied"]["working"] is False
        assert retry["worker_applied"]["applied_ns"] == seconds_ns(31)

        clock(32)
        send("early-resume", "resume", "worker", 33, pause_id="pause")
        clock(33)
        adapter.tick(world, "map")
        worker, caller = [state.source for state in outgoing[-2:]]
        assert worker.active and caller.active and caller.program_start == first_program
        assert adapter.current_worker(worker) is worker
        _spin_until([driver, node], lambda: any(ack.get("resume_request_ids") == ["early-resume"] for ack in acks))
        recovered = next(ack for ack in acks if ack.get("resume_request_ids") == ["early-resume"])
        assert recovered["working"] is True
        assert recovered["applied_ns"] == seconds_ns(33)
        clock(34)
        adapter.tick(world, "map")
        assert outgoing[-2].source.active and not outgoing[-1].source.active
        send("short", "pause", "worker", 34.0333, duration_ns=33_300_000)
        clock(34.0333)
        adapter.worker_edge(world, "map")
        assert not outgoing[-1].source.active
        count = len(outgoing)
        adapter.worker_edge(world, "map")
        assert len(outgoing) == count
        clock(34.0666)
        adapter.worker_edge(world, "map")
        assert outgoing[-1].source.active
        _spin_until([driver, node], lambda: any(ack.get("pause_ids") == ["short"] for ack in acks))

        adapter._on_reset(Bool(data=True))
        assert all(not state.source.active for state in outgoing[-2:])
        send("stale", "pause", "worker", 35, duration_ns=seconds_ns(1))
        _spin_until([driver, node], lambda: any(ack.get("request_id") == "stale" for ack in acks))
        assert not next(ack for ack in acks if ack.get("request_id") == "stale")["accepted"]
    finally:
        driver.destroy_node()
