"""Export synchronized Arena acoustic recordings from MCAP."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import subprocess
import wave
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Protocol, Sequence, cast

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from arena_robots.audio import ArrayStream

from arena_auditory.constants import CONTINUOUS_HEARD_SOUNDS, SOUND_EVENTS

PCM_S16LE = 1
PCM_F32LE = 2
EXPORTED_STREAMS = (ArrayStream.RAW, ArrayStream.STEM_MOTOR, ArrayStream.STEM_PEDESTRIAN, ArrayStream.STEM_AMBIENT, ArrayStream.MONITOR)
STEMS = (ArrayStream.STEM_MOTOR, ArrayStream.STEM_PEDESTRIAN, ArrayStream.STEM_AMBIENT)
ATTRIBUTED_AGENT_META = re.compile(r"^\s*string\[\]\s+source_name\b", re.M)
AUDIO_TOPIC = re.compile(rf"(?P<environment>/.+)/(?P<robot>[^/]+)/audio/(?P<stream>{'|'.join(re.escape(stream) for stream in EXPORTED_STREAMS)})")
OUTCOME_LABELS = {0: "QUEUED", 1: "RUNNING", 2: "SUCCESS", 3: "FAILED", 4: "SKIPPED", 5: "FATAL"}
TERMINAL_OUTCOMES = frozenset((2, 3, 4, 5))


class StampLike(Protocol):
    """Structural type shared by ROS Time message instances."""

    sec: int
    nanosec: int


DecodedMessage = Any


class QuaternionLike(Protocol):
    """Structural type shared by geometry message quaternions."""

    x: float
    y: float
    z: float
    w: float


@dataclass
class _Quaternion:
    x: float
    y: float
    z: float
    w: float


class HeaderLike(Protocol):
    """Minimum ROS Header interface needed by the exporter."""

    stamp: StampLike


class HeaderWithFrameLike(HeaderLike, Protocol):
    """ROS Header which also supplies the coordinate-frame identifier."""

    frame_id: str


class HeaderMessageLike(Protocol):
    """Message which may expose a ROS Header."""

    @property
    def header(self) -> HeaderLike | None: ...


class Pose2DLike(Protocol):
    x: float
    y: float
    theta: float


class Vector3Like(Protocol):
    x: float
    y: float
    z: float


class AgentStateLike(Protocol):
    agent_id: int
    kind: int
    pose: Pose2DLike
    velocity: Vector3Like
    desired_velocity: float
    radius: float
    agent_type: str
    policy: str


class AgentStatesLike(Protocol):
    header: HeaderWithFrameLike
    agents: Iterable[AgentStateLike]


class AgentFrameLike(Protocol):
    header: HeaderWithFrameLike
    agent_id: Sequence[int]
    x: Sequence[float]
    y: Sequence[float]
    theta: Sequence[float]
    vx: Sequence[float]
    vy: Sequence[float]
    desired_velocity: Sequence[float]
    radius: Sequence[float]
    kind: bytes
    policy_idx: Sequence[int]


@dataclass(frozen=True)
class AudioBlock:
    topic: str
    timestamp_ns: int
    first_sample_index: int
    sample_rate: int
    channels: int
    encoding: int
    stream_id: str
    channel_names: tuple[str, ...]
    microphone_frame: str
    payload: bytes
    frame_ids: tuple[str, ...] = ()
    microphone_positions: tuple[tuple[float, float, float], ...] = ()
    microphone_yaw_rad: tuple[float, ...] = ()

    @property
    def frame_count(self) -> int:
        width = {PCM_S16LE: 2, PCM_F32LE: 4}.get(self.encoding)
        if not width or self.channels <= 0 or len(self.payload) % (width * self.channels):
            raise ValueError(f"{self.topic}: malformed PCM payload")
        return len(self.payload) // (width * self.channels)


def stamp_ns(stamp: StampLike) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def quaternion_yaw(q: QuaternionLike) -> float:
    return math.atan2(
        2.0 * (q.w * q.z + q.x * q.y),
        1.0 - 2.0 * (q.y * q.y + q.z * q.z),
    )


def _recorded_pedestrians(ros_msg: DecodedMessage, schema_name: str) -> Iterable[tuple[int, str, tuple[float, ...], tuple[float, ...], tuple[float, ...], int, str]]:
    if not schema_name.endswith("/PedestrianFrame"):
        for ped in ros_msg.pedestrians:
            pose, linear = ped.pose, ped.twist.linear
            yield (
                int(ped.id),
                str(ped.name),
                (float(pose.position.x), float(pose.position.y), float(pose.position.z)),
                (float(pose.orientation.x), float(pose.orientation.y), float(pose.orientation.z), float(pose.orientation.w)),
                (float(linear.x), float(linear.y), float(linear.z)),
                int(ped.animation_state),
                str(ped.model_uri),
            )
        return
    positions = np.asarray(ros_msg.position, dtype=np.float64).reshape(-1, 3)
    orientations = np.asarray(ros_msg.orientation, dtype=np.float64).reshape(-1, 4)
    linear = np.asarray(ros_msg.linear, dtype=np.float64).reshape(-1, 3)
    for row, ped_id in enumerate(ros_msg.id):
        yield (
            int(ped_id),
            str(ros_msg.name[row]),
            tuple(float(value) for value in positions[row]),
            tuple(float(value) for value in orientations[row]),
            tuple(float(value) for value in linear[row]),
            int(ros_msg.animation_state[row]),
            str(ros_msg.model_uri[row]),
        )


def _recorded_receptions(ros_msg: DecodedMessage, schema_name: str) -> Iterable[tuple[Any, str, bool, bool, float, float]]:
    if not schema_name.endswith("/ContinuousReceptions"):
        reception = ros_msg.reception
        yield ros_msg.source, str(reception.listener_id), bool(ros_msg.source.active), bool(reception.audible), float(reception.direct_delay_s), float(reception.received_level_db)
        return
    for row, listener_id in enumerate(ros_msg.listener_id):
        stopped = bool(ros_msg.stopped[row])
        yield (
            ros_msg.source,
            str(listener_id),
            bool(ros_msg.source.active) and not stopped,
            bool(ros_msg.audible[row]) and not stopped,
            float(ros_msg.direct_delay_s[row]),
            float(ros_msg.received_level_db[row]),
        )


def quaternion_values(q: QuaternionLike) -> tuple[float, float, float, float]:
    values = np.asarray((q.x, q.y, q.z, q.w), dtype=np.float64)
    norm = float(np.linalg.norm(values))
    if norm <= 1e-12 or not math.isfinite(norm):
        return (0.0, 0.0, 0.0, 1.0)
    x, y, z, w = (float(value) for value in values / norm)
    return (x, y, z, w)


def yaw_quaternion(yaw: float) -> tuple[float, float, float, float]:
    return (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))


def quaternion_multiply(left: Sequence[float], right: Sequence[float]) -> tuple[float, float, float, float]:
    lx, ly, lz, lw = left
    rx, ry, rz, rw = right
    values = np.asarray(
        (
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
            lw * rw - lx * rx - ly * ry - lz * rz,
        ),
        dtype=np.float64,
    )
    values /= max(float(np.linalg.norm(values)), 1e-12)
    x, y, z, w = (float(value) for value in values)
    return (x, y, z, w)


def quaternion_slerp(left: Sequence[float], right: Sequence[float], fraction: float) -> tuple[float, float, float, float]:
    first = np.asarray(left, dtype=np.float64)
    second = np.asarray(right, dtype=np.float64)
    dot = float(np.dot(first, second))
    if dot < 0.0:
        second, dot = -second, -dot
    dot = min(max(dot, -1.0), 1.0)
    if dot > 0.9995:
        result = first + fraction * (second - first)
        result /= max(float(np.linalg.norm(result)), 1e-12)
    else:
        angle = math.acos(dot)
        sine = math.sin(angle)
        result = math.sin((1.0 - fraction) * angle) / sine * first + math.sin(fraction * angle) / sine * second
    x, y, z, w = (float(value) for value in result)
    return (x, y, z, w)


def pcm_as_float32(chunk: AudioBlock) -> np.ndarray:
    if chunk.encoding == PCM_S16LE:
        values = np.frombuffer(chunk.payload, dtype="<i2").astype(np.float32) / 32768.0
    elif chunk.encoding == PCM_F32LE:
        values = np.frombuffer(chunk.payload, dtype="<f4").astype(np.float32, copy=False)
    else:
        raise ValueError(f"{chunk.topic}: unsupported encoding {chunk.encoding}")
    return values.reshape((-1, chunk.channels))


def clip_audio_chunks(chunks: Iterable[AudioBlock], start_ns: int, end_ns: int | None) -> list[AudioBlock]:
    """Clip chunks to a half-open simulation-time interval at sample precision."""
    clipped: list[AudioBlock] = []
    for chunk in chunks:
        width = {PCM_S16LE: 2, PCM_F32LE: 4}.get(chunk.encoding)
        if width is None:
            raise ValueError(f"{chunk.topic}: unsupported encoding {chunk.encoding}")
        frames = chunk.frame_count
        first = max(0, math.ceil((start_ns - chunk.timestamp_ns) * chunk.sample_rate / 1_000_000_000))
        last = frames
        if end_ns is not None:
            last = min(last, math.ceil((end_ns - chunk.timestamp_ns) * chunk.sample_rate / 1_000_000_000))
        first, last = min(frames, first), max(0, last)
        if first >= last:
            continue
        frame_bytes = width * chunk.channels
        clipped.append(
            AudioBlock(
                topic=chunk.topic,
                timestamp_ns=chunk.timestamp_ns + round(first * 1_000_000_000 / chunk.sample_rate),
                first_sample_index=chunk.first_sample_index + first,
                sample_rate=chunk.sample_rate,
                channels=chunk.channels,
                encoding=chunk.encoding,
                stream_id=chunk.stream_id,
                channel_names=chunk.channel_names,
                frame_ids=chunk.frame_ids,
                microphone_frame=chunk.microphone_frame,
                payload=chunk.payload[first * frame_bytes : last * frame_bytes],
                microphone_positions=chunk.microphone_positions,
                microphone_yaw_rad=chunk.microphone_yaw_rad,
            )
        )
    return clipped


def assemble_audio(chunks: Iterable[AudioBlock]) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    ordered = sorted(chunks, key=lambda item: (item.first_sample_index, item.timestamp_ns))
    if not ordered:
        raise ValueError("audio stream contains no chunks")
    first = ordered[0]
    rate, channels, encoding = first.sample_rate, first.channels, first.encoding
    if rate <= 0 or channels <= 0:
        raise ValueError("invalid audio format")

    pieces: list[np.ndarray] = []
    timing: list[dict[str, Any]] = []
    expected_index = first.first_sample_index
    origin_ns = first.timestamp_ns
    origin_index = first.first_sample_index
    gap_total = 0
    max_timestamp_error_ns = 0
    for chunk in ordered:
        if (chunk.sample_rate, chunk.channels, chunk.encoding) != (rate, channels, encoding):
            raise ValueError(f"{chunk.topic}: format changes are not allowed within a stream")
        delta = chunk.first_sample_index - expected_index
        if delta < 0:
            raise ValueError(f"{chunk.topic}: overlapping/out-of-order chunk at sample {chunk.first_sample_index}")
        if delta:
            pieces.append(np.zeros((delta, channels), dtype=np.float32))
            gap_total += delta
        expected_timestamp_ns = origin_ns + round((chunk.first_sample_index - origin_index) * 1_000_000_000 / rate)
        timestamp_error_ns = chunk.timestamp_ns - expected_timestamp_ns
        max_timestamp_error_ns = max(max_timestamp_error_ns, abs(timestamp_error_ns))
        frames = pcm_as_float32(chunk)
        output_sample_index = sum(piece.shape[0] for piece in pieces)
        pieces.append(frames)
        timing.append(
            {
                "topic": chunk.topic,
                "timestamp_ns": chunk.timestamp_ns,
                "expected_timestamp_ns": expected_timestamp_ns,
                "timestamp_error_ns": timestamp_error_ns,
                "first_sample_index": chunk.first_sample_index,
                "output_sample_index": output_sample_index,
                "frame_count": chunk.frame_count,
                "gap_frames_before": delta,
                "sample_rate": rate,
                "channels": channels,
                "encoding": encoding,
                "stream_id": chunk.stream_id,
                "microphone_frame": chunk.microphone_frame,
                "channel_names": list(chunk.channel_names),
                "frame_ids": list(chunk.frame_ids),
                "microphone_positions": list(chunk.microphone_positions),
                "microphone_yaw_rad": list(chunk.microphone_yaw_rad),
            }
        )
        expected_index = chunk.first_sample_index + chunk.frame_count

    audio = np.concatenate(pieces, axis=0)
    summary = {
        "topic": first.topic,
        "stream_id": first.stream_id,
        "sample_rate": rate,
        "channels": channels,
        "encoding": encoding,
        "channel_names": list(first.channel_names),
        "frame_ids": list(first.frame_ids),
        "microphone_frame": first.microphone_frame,
        "microphone_positions": list(first.microphone_positions),
        "microphone_yaw_rad": list(first.microphone_yaw_rad),
        "first_timestamp_ns": origin_ns,
        "first_sample_index": origin_index,
        "frames_with_gap_fill": int(audio.shape[0]),
        "recorded_frames": int(audio.shape[0] - gap_total),
        "gap_frames": gap_total,
        "max_timestamp_error_ns": max_timestamp_error_ns,
        "duration_seconds": float(audio.shape[0] / rate),
    }
    return audio, timing, summary


def _header_time_or_log_time(msg: HeaderMessageLike, log_time: int) -> int:
    header = msg.header
    if header is None:
        return int(log_time)
    return stamp_ns(header.stamp)


def _agent_states_pedestrians(
    message: AgentStatesLike | AgentFrameLike,
    schema: str,
    topic: str,
    log_time: int,
    policies: Sequence[str] = (),
    sources: dict[int, tuple[str, int]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Pedestrian samples from HumanSim's AgentStates or AgentFrame (policies and sources from AgentMeta), map frame when frame_id is empty, robots skipped."""
    timestamp_ns = _header_time_or_log_time(message, log_time)
    frame_id = str(message.header.frame_id).strip() or "map"
    if schema == "arena_humansim_msgs/msg/AgentFrame":
        frame = cast(AgentFrameLike, message)
        humans = np.frombuffer(frame.kind, dtype=np.uint8) == 0
        ids = np.asarray(frame.agent_id, dtype=np.int64)[humans].tolist()
        xs, ys, thetas, vxs, vys, radii, desired = (np.asarray(column, dtype=np.float64)[humans].tolist() for column in (frame.x, frame.y, frame.theta, frame.vx, frame.vy, frame.radius, frame.desired_velocity))
        names = [policies[index] if 0 <= index < len(policies) else "" for index in np.asarray(frame.policy_idx, dtype=np.int64)[humans].tolist()]
        agents = zip(ids, xs, ys, thetas, vxs, vys, [0.0] * len(ids), radii, desired, [""] * len(ids), names, strict=True)
    else:
        agents = ((agent.agent_id, agent.pose.x, agent.pose.y, agent.pose.theta, agent.velocity.x, agent.velocity.y, agent.velocity.z, agent.radius, agent.desired_velocity, agent.agent_type, agent.policy) for agent in cast(AgentStatesLike, message).agents if int(agent.kind) == 0)
    sources = sources or {}
    pedestrians: dict[str, list[dict[str, Any]]] = {}
    for raw_id, x, y, theta, vx, vy, vz, radius, desired_velocity, agent_type, policy in agents:
        agent_id = int(raw_id)
        key = f"agent_{agent_id}"
        source_name, source_seq = sources.get(agent_id, ("", 0))
        pedestrians.setdefault(key, []).append(
            {
                "timestamp_ns": timestamp_ns,
                "pedestrian_id": agent_id,
                "pedestrian_name": key,
                "x": float(x),
                "y": float(y),
                "z": 0.0,
                "yaw": float(theta),
                "qx": 0.0,
                "qy": 0.0,
                "qz": math.sin(float(theta) / 2.0),
                "qw": math.cos(float(theta) / 2.0),
                "vx": float(vx),
                "vy": float(vy),
                "vz": float(vz),
                "animation_state": None,
                "model_uri": "",
                "radius": float(radius),
                "desired_velocity": float(desired_velocity),
                "agent_type": str(agent_type),
                "policy": str(policy),
                "source_name": source_name,
                "source_seq": source_seq,
                "state_source": "agent_states",
                "state_source_topic": topic,
                "topic": topic,
                "frame_id": frame_id,
            }
        )
    return pedestrians


def _agent_meta_sources(agent_ids: Sequence[int], source_names: Sequence[str], source_seqs: Sequence[int]) -> dict[int, tuple[str, int]]:
    """Source name and release index per agent id of an AgentMeta, none when the arrays do not match agent_id."""
    if len(source_names) != len(agent_ids) or len(source_seqs) != len(agent_ids):
        return {}
    return {int(agent_id): (str(name), int(seq)) for agent_id, name, seq in zip(agent_ids, source_names, source_seqs, strict=True)}


def _merge_pedestrian_sources(
    arena_rows: dict[str, list[dict[str, Any]]],
    agent_rows: dict[str, list[dict[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    """Keep Arena pose/name/model data and enrich it with HumanSim metadata."""
    if not arena_rows:
        return agent_rows
    by_id: dict[int, list[dict[str, Any]]] = {}
    for rows in agent_rows.values():
        if rows:
            by_id.setdefault(int(rows[0]["pedestrian_id"]), []).extend(rows)
    for rows in by_id.values():
        rows.sort(key=lambda row: row["timestamp_ns"])

    merged: dict[str, list[dict[str, Any]]] = {}
    for key, rows in arena_rows.items():
        combined: list[dict[str, Any]] = []
        for row in rows:
            agent = _interp(by_id.get(int(row["pedestrian_id"]), []), row["timestamp_ns"], 250_000_000)
            if agent is None:
                combined.append(row)
                continue
            combined.append(
                {
                    **row,
                    "radius": agent.get("radius"),
                    "desired_velocity": agent.get("desired_velocity"),
                    "agent_type": agent.get("agent_type", ""),
                    "policy": agent.get("policy", ""),
                    "source_name": agent.get("source_name", ""),
                    "source_seq": agent.get("source_seq", 0),
                    "state_source": "arena_peds+agent_states",
                    "state_source_topic": [row["topic"], agent["topic"]],
                }
            )
        merged[key] = combined
    return merged


def read_mcap(path: Path) -> dict[str, Any]:
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory

    audio: dict[tuple[str, str], dict[ArrayStream, list[AudioBlock]]] = {}
    odom: dict[str, list[dict[str, Any]]] = {}
    arena_pedestrians: dict[str, list[dict[str, Any]]] = {}
    agent_state_pedestrians: dict[str, list[dict[str, Any]]] = {}
    agent_policies: dict[str, list[str]] = {}
    agent_sources: dict[str, dict[int, tuple[str, int]]] = {}
    maps: dict[str, list[dict[str, Any]]] = {"map": [], "door_mask": []}
    transforms: dict[tuple[str, str], list[dict[str, Any]]] = {}
    clocks: list[int] = []
    episode_events: list[dict[str, Any]] = []
    sound_events: list[dict[str, Any]] = []
    continuous_sound_states: list[dict[str, Any]] = []
    rendered_sound_activity: list[dict[str, Any]] = []
    topic_types: dict[str, str] = {}

    with path.open("rb") as source:
        reader = make_reader(source, decoder_factories=[DecoderFactory()])
        for schema, channel, message, ros_msg in reader.iter_decoded_messages(log_time_order=True):
            assert schema is not None
            topic = "/" + channel.topic.strip("/")
            topic_types[topic] = schema.name
            audio_match = AUDIO_TOPIC.fullmatch(topic)
            if audio_match is not None:
                if str(ros_msg.encoding) != "32FC1" or not bool(ros_msg.interleaved):
                    raise ValueError(f"{topic}: expected interleaved 32FC1 AudioFrame, got encoding={ros_msg.encoding!r} interleaved={ros_msg.interleaved!r}")
                channels = int(ros_msg.channel_count)
                frames = int(ros_msg.frame_count)
                values = np.asarray(ros_msg.data, dtype="<f4")
                if channels <= 0 or frames <= 0 or values.size != channels * frames:
                    raise ValueError(f"{topic}: malformed AudioFrame dimensions")
                robot_streams = audio.setdefault((audio_match["environment"], audio_match["robot"]), {})
                robot_streams.setdefault(ArrayStream(audio_match["stream"]), []).append(
                    AudioBlock(
                        topic=topic,
                        timestamp_ns=stamp_ns(ros_msg.header.stamp),
                        first_sample_index=0,
                        sample_rate=int(ros_msg.sample_rate),
                        channels=channels,
                        encoding=PCM_F32LE,
                        stream_id=topic,
                        channel_names=tuple(str(item) for item in ros_msg.channel_names),
                        frame_ids=tuple(str(item) for item in ros_msg.frame_ids),
                        microphone_frame=str(ros_msg.header.frame_id),
                        payload=values.tobytes(),
                        microphone_positions=tuple((float(point.x), float(point.y), float(point.z)) for point in ros_msg.microphone_positions),
                        microphone_yaw_rad=tuple(float(value) for value in ros_msg.microphone_yaw_rad),
                    )
                )
            elif topic == "/clock":
                clocks.append(stamp_ns(ros_msg.clock))
            elif topic.endswith("/door_mask") or (topic.endswith("/map") and "/costmap" not in topic):
                role = "door_mask" if topic.endswith("/door_mask") else "map"
                info = ros_msg.info
                map_data = np.asarray(ros_msg.data, dtype=np.int8).reshape((int(info.height), int(info.width)))
                maps[role].append(
                    {
                        "timestamp_ns": _header_time_or_log_time(ros_msg, message.log_time),
                        "topic": topic,
                        "frame_id": str(ros_msg.header.frame_id),
                        "resolution": float(info.resolution),
                        "width": int(info.width),
                        "height": int(info.height),
                        "origin_x": float(info.origin.position.x),
                        "origin_y": float(info.origin.position.y),
                        "origin_z": float(info.origin.position.z),
                        "origin_yaw": quaternion_yaw(info.origin.orientation),
                        "data": map_data,
                    }
                )
            elif topic in ("/tf", "/tf_static"):
                for transform in ros_msg.transforms:
                    transform_time = stamp_ns(transform.header.stamp)
                    if transform_time == 0:
                        transform_time = int(message.log_time)
                    parent = str(transform.header.frame_id).strip("/")
                    child = str(transform.child_frame_id).strip("/")
                    value = transform.transform
                    transforms.setdefault((parent, child), []).append(
                        {
                            "timestamp_ns": transform_time,
                            "x": float(value.translation.x),
                            "y": float(value.translation.y),
                            "z": float(value.translation.z),
                            "yaw": quaternion_yaw(value.rotation),
                            **dict(zip(("qx", "qy", "qz", "qw"), quaternion_values(value.rotation), strict=True)),
                            "static": topic == "/tf_static",
                        }
                    )
            elif topic.endswith("/odom"):
                ts = _header_time_or_log_time(ros_msg, message.log_time)
                pose, twist = ros_msg.pose.pose, ros_msg.twist.twist
                odom.setdefault(topic, []).append(
                    {
                        "timestamp_ns": ts,
                        "x": float(pose.position.x),
                        "y": float(pose.position.y),
                        "z": float(pose.position.z),
                        "yaw": quaternion_yaw(pose.orientation),
                        **dict(zip(("qx", "qy", "qz", "qw"), quaternion_values(pose.orientation), strict=True)),
                        "vx": float(twist.linear.x),
                        "vy": float(twist.linear.y),
                        "vz": float(twist.linear.z),
                        "yaw_rate": float(twist.angular.z),
                        "frame_id": str(ros_msg.header.frame_id),
                        "child_frame_id": str(ros_msg.child_frame_id),
                        "topic": topic,
                    }
                )
            elif topic.endswith("/arena_peds"):
                ts = _header_time_or_log_time(ros_msg, message.log_time)
                for ped_id, ped_name, position, orientation, linear, animation_state, model_uri in _recorded_pedestrians(ros_msg, schema.name):
                    quaternion = _Quaternion(*orientation)
                    key = ped_name or str(ped_id)
                    arena_pedestrians.setdefault(key, []).append(
                        {
                            "timestamp_ns": ts,
                            "pedestrian_id": ped_id,
                            "pedestrian_name": ped_name,
                            "x": position[0],
                            "y": position[1],
                            "z": position[2],
                            "yaw": quaternion_yaw(quaternion),
                            **dict(zip(("qx", "qy", "qz", "qw"), quaternion_values(quaternion), strict=True)),
                            "vx": linear[0],
                            "vy": linear[1],
                            "vz": linear[2],
                            "animation_state": animation_state,
                            "model_uri": model_uri,
                            "radius": None,
                            "desired_velocity": None,
                            "agent_type": "",
                            "policy": "",
                            "source_name": "",
                            "source_seq": 0,
                            "state_source": "arena_peds",
                            "state_source_topic": topic,
                            "topic": topic,
                            "frame_id": str(ros_msg.header.frame_id),
                        }
                    )
            elif topic.endswith("/agent_meta"):
                agent_policies[topic.removesuffix("/agent_meta")] = list(ros_msg.policies)
                agent_sources[topic.removesuffix("/agent_meta")] = _agent_meta_sources(ros_msg.agent_id, ros_msg.source_name, ros_msg.source_seq) if ATTRIBUTED_AGENT_META.search(schema.data.decode()) else {}
            elif topic.endswith("/agent_states"):
                prefix = topic.removesuffix("/agent_states")
                decoded = _agent_states_pedestrians(ros_msg, schema.name, topic, message.log_time, agent_policies.get(prefix, ()), agent_sources.get(prefix))
                for key, rows in decoded.items():
                    agent_state_pedestrians.setdefault(key, []).extend(rows)
            elif topic.endswith(f"/{SOUND_EVENTS}"):
                source_msg = ros_msg.source
                duration_ns = stamp_ns(source_msg.duration)
                start_ns = stamp_ns(ros_msg.header.stamp)
                sound_events.append(
                    {
                        "topic": topic,
                        "event_id": str(source_msg.id),
                        "source_agent_id": int(source_msg.agent_id),
                        "source_agent_name": str(source_msg.agent_name),
                        "source_type": str(source_msg.agent_kind),
                        "sound_type": str(source_msg.kind),
                        "asset_id": str(source_msg.asset_id),
                        "start_time_ns": start_ns,
                        "end_time_ns": start_ns + duration_ns,
                        "duration_ns": duration_ns,
                        "source_x": float(source_msg.position.x),
                        "source_y": float(source_msg.position.y),
                        "source_z": float(source_msg.position.z),
                        "source_yaw": float(source_msg.yaw_rad),
                        "source_volume_db": float(source_msg.level_db),
                        "loop": bool(source_msg.loop),
                    }
                )
            elif topic.endswith(f"/{CONTINUOUS_HEARD_SOUNDS}"):
                for source_msg, listener_id, active, audible, delay_s, level_db in _recorded_receptions(ros_msg, schema.name):
                    continuous_sound_states.append(
                        {
                            "topic": topic,
                            "timestamp_ns": stamp_ns(ros_msg.header.stamp),
                            "source_id": str(source_msg.id),
                            "listener_id": listener_id,
                            "source_agent_id": int(source_msg.agent_id),
                            "source_agent_name": str(source_msg.agent_name),
                            "source_model": str(source_msg.model),
                            "sound_type": str(source_msg.kind),
                            "source_backend": str(source_msg.model),
                            "asset_id": str(source_msg.asset_id),
                            "program_start_time_ns": stamp_ns(source_msg.program_start),
                            "active": active,
                            "audible": audible,
                            "direct_delay_sec": delay_s,
                            "received_volume_db": level_db,
                            # uint64 on the wire, stored as decimal text since int64 overflows on high-bit seeds
                            "deterministic_seed": str(int(source_msg.seed)),
                        }
                    )
            elif topic.endswith(f"/audio/{ArrayStream.ACTIVITY}"):
                source_msg = ros_msg.source
                rendered_sound_activity.append(
                    {
                        "topic": topic,
                        "stream_id": str(ros_msg.stream_id),
                        "event_id": str(source_msg.id),
                        "source_id": str(source_msg.id),
                        "source_agent_id": int(source_msg.agent_id),
                        "source_agent_name": str(source_msg.agent_name),
                        "source_type": str(source_msg.agent_kind),
                        "sound_type": str(source_msg.kind),
                        "asset_id": str(source_msg.asset_id),
                        "channel_name": str(ros_msg.channel_name),
                        "continuous": bool(ros_msg.continuous),
                        "active": bool(ros_msg.active),
                        "start_sample_index": int(ros_msg.start_sample_index),
                        "end_sample_index": int(ros_msg.end_sample_index),
                        "start_time_ns": stamp_ns(ros_msg.start_time),
                        "end_time_ns": stamp_ns(ros_msg.end_time),
                    }
                )
            elif topic.endswith("/state/episode"):
                episode_events.append(
                    {
                        "timestamp_ns": int(message.log_time),
                        "start_time_ns": stamp_ns(ros_msg.start_time),
                        "episode_id": str(ros_msg.episode_id),
                        "outcome_state": int(ros_msg.outcome_state),
                        "outcome_info": str(ros_msg.outcome_info),
                        "world": str(ros_msg.world),
                    }
                )
    # header.stamp is the simulation time of the first sample
    for robot_streams in audio.values():
        for stream, chunks in robot_streams.items():
            ordered = sorted(chunks, key=lambda item: item.timestamp_ns)
            origin_ns = ordered[0].timestamp_ns
            rate = ordered[0].sample_rate
            robot_streams[stream] = [
                replace(
                    chunk,
                    first_sample_index=round((chunk.timestamp_ns - origin_ns) * rate / 1_000_000_000),
                )
                for chunk in ordered
            ]

    pedestrians = _merge_pedestrian_sources(arena_pedestrians, agent_state_pedestrians)
    return {
        "audio": audio,
        "odom": odom,
        "pedestrians": pedestrians,
        "pedestrian_state_source": "arena_peds+agent_states" if arena_pedestrians and agent_state_pedestrians else ("arena_peds" if arena_pedestrians else ("agent_states" if agent_state_pedestrians else None)),
        "clock": clocks,
        "episodes": episode_events,
        "sound_events": sound_events,
        "continuous_sound_states": continuous_sound_states,
        "rendered_sound_activity": rendered_sound_activity,
        "topic_types": topic_types,
        "maps": maps,
        "transforms": transforms,
    }


def _choose_odom(odom: dict[str, list[dict[str, Any]]], requested: str | None) -> tuple[str, list[dict[str, Any]]]:
    if requested:
        key = "/" + requested.strip("/")
        if key not in odom:
            raise ValueError(f"requested odometry topic {key!r} is absent; found {sorted(odom)}")
        return key, odom[key]
    preferred = {key: rows for key, rows in odom.items() if "velocity_controller" not in key}
    candidates = preferred or odom
    if len(candidates) != 1:
        raise ValueError(f"cannot infer one robot odometry topic; pass --robot-odom-topic from {sorted(candidates)}")
    return next(iter(candidates.items()))


def _owned_by(name: str, robot: str | None) -> bool:
    return robot is None or robot in name.strip("/").split("/")


def robot_trajectory_from_tf(
    transforms: dict[tuple[str, str], list[dict[str, Any]]],
    target_frame: str,
    robot: str | None = None,
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """Recover robot pose when the recorded odometry relay emitted nothing."""
    target = target_frame.strip("/")
    base_candidates = [(key, sorted(rows, key=lambda row: row["timestamp_ns"])) for key, rows in transforms.items() if key[1].strip("/").endswith("/base_link") and _owned_by(key[1], robot) and any(not row["static"] for row in rows)]
    chains: list[tuple[tuple[str, str], list[dict[str, Any]], tuple[str, str] | None, dict[str, Any]]] = []
    for base_key, base_rows in base_candidates:
        odom_frame = base_key[0].strip("/")
        if _same_frame(odom_frame, target):
            chains.append((base_key, base_rows, None, {"x": 0.0, "y": 0.0, "z": 0.0, "yaw": 0.0, "qx": 0.0, "qy": 0.0, "qz": 0.0, "qw": 1.0}))
            continue
        parents = [(key, rows) for key, rows in transforms.items() if _same_frame(key[0], target) and key[1].strip("/") == odom_frame and rows and all(row["static"] for row in rows)]
        if len(parents) == 1:
            parent_key, parent_rows = parents[0]
            chains.append((base_key, base_rows, parent_key, parent_rows[-1]))
    if len(chains) != 1:
        raise ValueError(f"robot odometry is absent and TF does not contain exactly one {target!r}->odom->base_link trajectory; found {[(base, parent) for base, _rows, parent, _tf in chains]}")

    base_key, base_rows, parent_key, parent = chains[0]
    cosine, sine = math.cos(parent["yaw"]), math.sin(parent["yaw"])
    rows: list[dict[str, Any]] = []
    for value in base_rows:
        orientation = quaternion_multiply(
            tuple(parent.get(field, fallback) for field, fallback in zip(("qx", "qy", "qz", "qw"), yaw_quaternion(parent["yaw"]), strict=True)),
            tuple(value.get(field, fallback) for field, fallback in zip(("qx", "qy", "qz", "qw"), yaw_quaternion(value["yaw"]), strict=True)),
        )
        rows.append(
            {
                "timestamp_ns": int(value["timestamp_ns"]),
                "x": parent["x"] + cosine * value["x"] - sine * value["y"],
                "y": parent["y"] + sine * value["x"] + cosine * value["y"],
                "z": parent["z"] + value["z"],
                "yaw": math.atan2(math.sin(parent["yaw"] + value["yaw"]), math.cos(parent["yaw"] + value["yaw"])),
                **dict(zip(("qx", "qy", "qz", "qw"), orientation, strict=True)),
                "vx": 0.0,
                "vy": 0.0,
                "vz": 0.0,
                "yaw_rate": 0.0,
                "frame_id": target,
                "child_frame_id": base_key[1],
                "topic": "/tf",
                "state_source": "tf_fallback",
            }
        )
    if len(rows) < 2:
        raise ValueError("TF robot trajectory contains fewer than two samples")
    for index, row in enumerate(rows):
        left = rows[max(0, index - 1)]
        right = rows[min(len(rows) - 1, index + 1)]
        elapsed = (right["timestamp_ns"] - left["timestamp_ns"]) / 1_000_000_000
        if elapsed <= 0.0:
            continue
        row["vx"] = (right["x"] - left["x"]) / elapsed
        row["vy"] = (right["y"] - left["y"]) / elapsed
        row["vz"] = (right["z"] - left["z"]) / elapsed
        yaw_delta = math.atan2(math.sin(right["yaw"] - left["yaw"]), math.cos(right["yaw"] - left["yaw"]))
        row["yaw_rate"] = yaw_delta / elapsed
    source = f"/tf:{parent_key or target}->{base_key}"
    return (
        source,
        rows,
        {
            "source_frame": base_key[1],
            "target_frame": target,
            "transform": f"{parent_key or target}->{base_key[0]}->{base_key[1]}",
            "state_source": "tf_fallback",
        },
    )


def _interp(rows: list[dict[str, Any]], timestamp_ns: int, max_gap_ns: int) -> dict[str, Any] | None:
    if not rows:
        return None
    times = np.fromiter((row["timestamp_ns"] for row in rows), dtype=np.int64)
    right = int(np.searchsorted(times, timestamp_ns, side="left"))
    if right == 0:
        return rows[0] if abs(int(times[0]) - timestamp_ns) <= max_gap_ns else None
    if right == len(rows):
        return rows[-1] if abs(timestamp_ns - int(times[-1])) <= max_gap_ns else None
    left = right - 1
    if timestamp_ns - int(times[left]) > max_gap_ns or int(times[right]) - timestamp_ns > max_gap_ns:
        return None
    denominator = int(times[right]) - int(times[left])
    if denominator == 0:
        result = dict(rows[right])
        result["timestamp_ns"] = timestamp_ns
        return result
    fraction = (timestamp_ns - int(times[left])) / denominator
    result = dict(rows[left])
    for field in ("x", "y", "z", "vx", "vy", "vz", "yaw_rate"):
        if field in rows[left] and field in rows[right]:
            result[field] = float(rows[left][field] + fraction * (rows[right][field] - rows[left][field]))
    if "yaw" in rows[left]:
        delta = math.atan2(math.sin(rows[right]["yaw"] - rows[left]["yaw"]), math.cos(rows[right]["yaw"] - rows[left]["yaw"]))
        result["yaw"] = math.atan2(math.sin(rows[left]["yaw"] + fraction * delta), math.cos(rows[left]["yaw"] + fraction * delta))
    quaternion_fields = ("qx", "qy", "qz", "qw")
    if all(field in rows[left] and field in rows[right] for field in quaternion_fields):
        interpolated = quaternion_slerp(
            tuple(rows[left][field] for field in quaternion_fields),
            tuple(rows[right][field] for field in quaternion_fields),
            fraction,
        )
        result.update(dict(zip(quaternion_fields, interpolated, strict=True)))
    result["timestamp_ns"] = timestamp_ns
    return result


def _same_frame(left: str, right: str) -> bool:
    left, right = left.strip("/"), right.strip("/")
    return left == right or left.endswith("/" + right) or right.endswith("/" + left)


def transform_robot_trajectory(
    rows: list[dict[str, Any]],
    transforms: dict[tuple[str, str], list[dict[str, Any]]],
    target_frame: str,
    max_gap_ns: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Express odometry poses/velocities in the same map frame as pedestrians."""
    if not rows:
        raise ValueError("robot odometry is empty")
    source_frames = {str(row["frame_id"]).strip("/") for row in rows}
    if len(source_frames) != 1:
        raise ValueError(f"robot odometry changes frame_id: {sorted(source_frames)}")
    source_frame = next(iter(source_frames))
    target_frame = target_frame.strip("/")
    if _same_frame(source_frame, target_frame):
        return rows, {"source_frame": source_frame, "target_frame": target_frame, "transform": "identity"}

    candidates = [(key, values) for key, values in transforms.items() if _same_frame(key[0], target_frame) and _same_frame(key[1], source_frame)]
    if len(candidates) != 1:
        raise ValueError(f"need exactly one TF transform {target_frame!r}->{source_frame!r} to align robot and pedestrians; found {[key for key, _ in candidates]}")
    (parent, child), tf_rows = candidates[0]
    tf_rows = sorted(tf_rows, key=lambda row: row["timestamp_ns"])
    is_static = all(row["static"] for row in tf_rows)
    aligned: list[dict[str, Any]] = []
    for row in rows:
        transform = tf_rows[-1] if is_static else _interp(tf_rows, row["timestamp_ns"], max_gap_ns)
        if transform is None:
            continue
        cosine, sine = math.cos(transform["yaw"]), math.sin(transform["yaw"])
        transform_q = tuple(transform.get(field, fallback) for field, fallback in zip(("qx", "qy", "qz", "qw"), yaw_quaternion(transform["yaw"]), strict=True))
        row_q = tuple(row.get(field, fallback) for field, fallback in zip(("qx", "qy", "qz", "qw"), yaw_quaternion(row["yaw"]), strict=True))
        orientation = quaternion_multiply(transform_q, row_q)
        aligned.append(
            {
                **row,
                "x": transform["x"] + cosine * row["x"] - sine * row["y"],
                "y": transform["y"] + sine * row["x"] + cosine * row["y"],
                "z": transform["z"] + row["z"],
                "yaw": math.atan2(math.sin(transform["yaw"] + row["yaw"]), math.cos(transform["yaw"] + row["yaw"])),
                **dict(zip(("qx", "qy", "qz", "qw"), orientation, strict=True)),
                "vx": cosine * row["vx"] - sine * row["vy"],
                "vy": sine * row["vx"] + cosine * row["vy"],
                "source_frame_id": row["frame_id"],
                "frame_id": target_frame,
            }
        )
    if not aligned:
        raise ValueError(f"TF {parent}->{child} has no samples close enough to robot odometry")
    return aligned, {
        "source_frame": source_frame,
        "target_frame": target_frame,
        "transform": f"{parent}->{child}",
        "static": is_static,
    }


def _audio_features(audio: np.ndarray, start: int, stop: int, prefix: str) -> dict[str, float]:
    window = audio[start:stop]
    if window.shape[0] == 0:
        raise ValueError(f"{prefix} audio label window is empty")
    result: dict[str, float] = {}
    for channel in range(window.shape[1]):
        values = window[:, channel]
        result[f"{prefix}_ch{channel}_rms"] = float(np.sqrt(np.mean(values * values)))
        result[f"{prefix}_ch{channel}_peak"] = float(np.max(np.abs(values)))
    return result


def occupancy_ray_labels(snapshot: dict[str, Any], start_xy: tuple[float, float], end_xy: tuple[float, float]) -> dict[str, Any]:
    """Trace a world-space source/listener ray through the recorded OccupancyGrid."""
    resolution = float(snapshot["resolution"])
    if resolution <= 0:
        raise ValueError("occupancy-map resolution must be positive")
    origin_yaw = float(snapshot["origin_yaw"])
    cosine, sine = math.cos(origin_yaw), math.sin(origin_yaw)

    def grid_xy(point: tuple[float, float]) -> tuple[float, float]:
        dx = point[0] - float(snapshot["origin_x"])
        dy = point[1] - float(snapshot["origin_y"])
        return ((cosine * dx + sine * dy) / resolution, (-sine * dx + cosine * dy) / resolution)

    start_grid, end_grid = grid_xy(start_xy), grid_xy(end_xy)
    steps = max(1, math.ceil(math.dist(start_grid, end_grid) * 2.0))
    cols = np.floor(np.linspace(start_grid[0], end_grid[0], steps + 1)).astype(np.int64)
    rows = np.floor(np.linspace(start_grid[1], end_grid[1], steps + 1)).astype(np.int64)
    valid = (cols >= 0) & (rows >= 0) & (cols < int(snapshot["width"])) & (rows < int(snapshot["height"]))
    if not np.all(valid):
        return {
            "line_of_sight": False,
            "ray_out_of_map": True,
            "ray_occupied_cell_count": 0,
            "ray_unknown_fraction": 1.0,
        }
    cells = np.unique(np.column_stack((rows, cols)), axis=0)
    values = np.asarray(snapshot["data"], dtype=np.int8)[cells[:, 0], cells[:, 1]]
    occupied = int(np.count_nonzero(values >= 50))
    unknown = int(np.count_nonzero(values < 0))
    return {
        "line_of_sight": occupied == 0 and unknown == 0,
        "ray_out_of_map": False,
        "ray_occupied_cell_count": occupied,
        "ray_unknown_fraction": float(unknown / len(values)),
    }


def build_rendered_activity_intervals(
    records: list[dict[str, Any]],
    *,
    capture_start_ns: int,
    capture_end_ns: int,
    sample_rate: int,
    first_sample_index: int,
) -> list[dict[str, Any]]:
    """Collapse per-microphone rendered annotations into source intervals."""
    intervals: list[dict[str, Any]] = []
    discrete: dict[str, list[dict[str, Any]]] = {}
    transitions: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for record in records:
        if record["continuous"]:
            transitions.setdefault((record["source_id"], record["channel_name"]), []).append(record)
        else:
            discrete.setdefault(record["event_id"], []).append(record)

    for channels in discrete.values():
        exemplar = channels[0]
        start_ns = min(row["start_time_ns"] for row in channels)
        end_ns = max(row["end_time_ns"] for row in channels)
        intervals.append(
            {
                **{
                    key: exemplar.get(key)
                    for key in (
                        "event_id",
                        "source_id",
                        "source_agent_id",
                        "source_agent_name",
                        "source_type",
                        "sound_type",
                        "asset_id",
                    )
                },
                "continuous": False,
                "start_time_ns": start_ns,
                "end_time_ns": end_ns,
                "channel_names": sorted({row["channel_name"] for row in channels}),
            }
        )

    channel_intervals: list[dict[str, Any]] = []
    for (_source_id, channel_name), rows in transitions.items():
        active_start: dict[str, Any] | None = None
        for row in sorted(rows, key=lambda item: item["start_time_ns"]):
            if row["active"] and active_start is None:
                active_start = row
            elif not row["active"] and active_start is not None:
                channel_intervals.append(
                    {
                        **active_start,
                        "start_time_ns": active_start["start_time_ns"],
                        "end_time_ns": row["start_time_ns"],
                        "channel_names": [channel_name],
                    }
                )
                active_start = None
        if active_start is not None:
            channel_intervals.append(
                {
                    **active_start,
                    "start_time_ns": active_start["start_time_ns"],
                    "end_time_ns": capture_end_ns,
                    "channel_names": [channel_name],
                }
            )

    for source_id in sorted({row["source_id"] for row in channel_intervals}):
        source_rows = sorted(
            (row for row in channel_intervals if row["source_id"] == source_id),
            key=lambda item: item["start_time_ns"],
        )
        merged: list[dict[str, Any]] = []
        for row in source_rows:
            if merged and row["start_time_ns"] <= merged[-1]["end_time_ns"]:
                merged[-1]["end_time_ns"] = max(merged[-1]["end_time_ns"], row["end_time_ns"])
                merged[-1]["channel_names"] = sorted(set(merged[-1]["channel_names"]) | set(row["channel_names"]))
            else:
                merged.append(
                    {
                        **{
                            key: row.get(key)
                            for key in (
                                "event_id",
                                "source_id",
                                "source_agent_id",
                                "source_agent_name",
                                "source_type",
                                "sound_type",
                                "asset_id",
                            )
                        },
                        "continuous": True,
                        "start_time_ns": row["start_time_ns"],
                        "end_time_ns": row["end_time_ns"],
                        "channel_names": list(row["channel_names"]),
                    }
                )
        intervals.extend(merged)

    output: list[dict[str, Any]] = []
    for row in intervals:
        start_ns = max(int(row["start_time_ns"]), capture_start_ns)
        end_ns = min(int(row["end_time_ns"]), capture_end_ns)
        if end_ns <= start_ns:
            continue
        output.append(
            {
                **row,
                "start_time_ns": start_ns,
                "end_time_ns": end_ns,
                "start_recording_sample_offset": round((start_ns - capture_start_ns) * sample_rate / 1_000_000_000),
                "end_recording_sample_offset": round((end_ns - capture_start_ns) * sample_rate / 1_000_000_000),
                "start_audio_sample_index": first_sample_index + round((start_ns - capture_start_ns) * sample_rate / 1_000_000_000),
                "end_audio_sample_index": first_sample_index + round((end_ns - capture_start_ns) * sample_rate / 1_000_000_000),
            }
        )
    return sorted(output, key=lambda row: (row["start_time_ns"], row["source_id"]))


def activity_labels(intervals: list[dict[str, Any]], start_ns: int, end_ns: int) -> dict[str, Any]:
    active = [row for row in intervals if row["start_time_ns"] < end_ns and row["end_time_ns"] > start_ns]
    pedestrian = [row for row in active if row.get("source_type") == "pedestrian"]
    pedestrian_ids = sorted({int(row["source_agent_id"]) for row in pedestrian})
    event_ids = sorted({str(row["event_id"]) for row in active})
    sound_types = sorted({str(row["sound_type"]) for row in active})
    motor_active = any(row.get("source_type") == "robot" or row.get("sound_type") == "motor" for row in active)
    count = len(pedestrian_ids)
    if count == 0:
        activity_class = "motor_only" if motor_active else "silence"
    elif count == 1:
        activity_class = "single_pedestrian_plus_motor" if motor_active else "single_pedestrian"
    else:
        activity_class = "multiple_pedestrians_plus_motor" if motor_active else "multiple_pedestrians"
    return {
        "activity_annotations_available": True,
        "pedestrian_sound_active": count > 0,
        "active_pedestrian_count": count,
        "active_pedestrian_ids": pedestrian_ids,
        "active_event_ids": event_ids,
        "active_sound_types": sound_types,
        "motor_active": motor_active,
        "activity_class": activity_class,
        "clean_single_source": count == 1 and not motor_active,
    }


def build_labels(
    rendered: np.ndarray,
    rendered_summary: dict[str, Any],
    raw: np.ndarray,
    raw_summary: dict[str, Any],
    robot_rows: list[dict[str, Any]],
    pedestrians: dict[str, list[dict[str, Any]]],
    *,
    frame_ms: float,
    max_pose_gap_ms: float,
    emit_robot_only: bool = False,
    context: dict[str, Any] | None = None,
    occupancy_map: dict[str, Any] | None = None,
    door_mask: dict[str, Any] | None = None,
    activity_intervals: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    rate = int(rendered_summary["sample_rate"])
    hop = max(1, round(rate * frame_ms / 1000.0))
    origin_ns = int(rendered_summary["first_timestamp_ns"])
    max_gap_ns = round(max_pose_gap_ms * 1_000_000)
    rows: list[dict[str, Any]] = []
    for start in range(0, rendered.shape[0], hop):
        stop = min(start + hop, rendered.shape[0])
        timestamp_ns = origin_ns + round(start * 1_000_000_000 / rate)
        window_end_ns = origin_ns + round(stop * 1_000_000_000 / rate)
        robot = _interp(robot_rows, timestamp_ns, max_gap_ns)
        if robot is None:
            continue
        common: dict[str, Any] = {
            **(context or {}),
            "timestamp_ns": timestamp_ns,
            "timestamp_seconds": timestamp_ns / 1_000_000_000,
            "recording_time_seconds": start / rate,
            "recording_sample_offset": start,
            "audio_sample_index": int(rendered_summary["first_sample_index"]) + start,
            "audio_frame_count": stop - start,
            "audio_window_length_ns": window_end_ns - timestamp_ns,
            "audio_sample_rate": rate,
            "microphone_frame": rendered_summary.get("microphone_frame"),
            "raw_channel_names": raw_summary.get("channel_names"),
            "raw_frame_ids": raw_summary.get("frame_ids"),
            "raw_microphone_frame": raw_summary.get("microphone_frame"),
            "raw_microphone_positions": raw_summary.get("microphone_positions"),
            "raw_microphone_yaw_rad": raw_summary.get("microphone_yaw_rad"),
            "robot_x": robot["x"],
            "robot_y": robot["y"],
            "robot_z": robot["z"],
            "robot_yaw": robot["yaw"],
            "robot_qx": robot.get("qx", 0.0),
            "robot_qy": robot.get("qy", 0.0),
            "robot_qz": robot.get("qz", math.sin(robot["yaw"] / 2.0)),
            "robot_qw": robot.get("qw", math.cos(robot["yaw"] / 2.0)),
            "robot_vx": robot["vx"],
            "robot_vy": robot["vy"],
            "robot_vz": robot.get("vz", 0.0),
            "robot_linear_speed_mps": math.sqrt(robot["vx"] ** 2 + robot["vy"] ** 2 + robot.get("vz", 0.0) ** 2),
            "robot_yaw_rate": robot["yaw_rate"],
            **_audio_features(rendered, start, stop, "rendered"),
            **(activity_labels(activity_intervals, timestamp_ns, window_end_ns) if activity_intervals is not None else {"activity_annotations_available": False}),
        }
        raw_rate = int(raw_summary["sample_rate"])
        raw_offset = round((timestamp_ns - raw_summary["first_timestamp_ns"]) * raw_rate / 1_000_000_000)
        raw_stop = round((window_end_ns - raw_summary["first_timestamp_ns"]) * raw_rate / 1_000_000_000)
        if 0 <= raw_offset < raw.shape[0] and raw_stop > raw_offset:
            raw_stop = min(raw_stop, raw.shape[0])
            common.update(
                {
                    "raw_recording_sample_offset": raw_offset,
                    "raw_audio_sample_index": int(raw_summary["first_sample_index"]) + raw_offset,
                    "raw_audio_frame_count": raw_stop - raw_offset,
                    "raw_audio_sample_rate": raw_rate,
                    **_audio_features(raw, raw_offset, raw_stop, "raw"),
                }
            )
        else:
            raise ValueError(f"raw audio does not cover rendered label window {timestamp_ns}:{window_end_ns}")
        if not pedestrians and emit_robot_only:
            rows.append({**common, "pedestrian_present": False})
            continue
        for ped_key, ped_rows in pedestrians.items():
            ped = _interp(ped_rows, timestamp_ns, max_gap_ns)
            if ped is None:
                continue
            dx, dy = ped["x"] - robot["x"], ped["y"] - robot["y"]
            dz = ped["z"] - robot["z"]
            relative_x_robot = math.cos(robot["yaw"]) * dx + math.sin(robot["yaw"]) * dy
            relative_y_robot = -math.sin(robot["yaw"]) * dx + math.cos(robot["yaw"]) * dy
            bearing = math.atan2(math.sin(math.atan2(dy, dx) - robot["yaw"]), math.cos(math.atan2(dy, dx) - robot["yaw"]))
            distance = math.hypot(dx, dy)
            radial_velocity = ((ped["vx"] - robot["vx"]) * dx + (ped["vy"] - robot["vy"]) * dy) / distance if distance else 0.0
            ray_labels = occupancy_ray_labels(occupancy_map, (robot["x"], robot["y"]), (ped["x"], ped["y"])) if occupancy_map is not None else {}
            door_ray_labels = {f"door_mask_{key}": value for key, value in occupancy_ray_labels(door_mask, (robot["x"], robot["y"]), (ped["x"], ped["y"])).items()} if door_mask is not None else {}
            rows.append(
                {
                    **common,
                    "pedestrian_key": ped_key,
                    "pedestrian_id": ped["pedestrian_id"],
                    "pedestrian_name": ped["pedestrian_name"],
                    "pedestrian_x": ped["x"],
                    "pedestrian_y": ped["y"],
                    "pedestrian_z": ped["z"],
                    "pedestrian_yaw": ped["yaw"],
                    "pedestrian_qx": ped.get("qx", 0.0),
                    "pedestrian_qy": ped.get("qy", 0.0),
                    "pedestrian_qz": ped.get("qz", math.sin(ped["yaw"] / 2.0)),
                    "pedestrian_qw": ped.get("qw", math.cos(ped["yaw"] / 2.0)),
                    "pedestrian_vx": ped["vx"],
                    "pedestrian_vy": ped["vy"],
                    "pedestrian_vz": ped.get("vz", 0.0),
                    "pedestrian_speed_mps": math.sqrt(ped["vx"] ** 2 + ped["vy"] ** 2 + ped.get("vz", 0.0) ** 2),
                    "pedestrian_model_uri": ped["model_uri"],
                    "pedestrian_radius_m": ped.get("radius"),
                    "pedestrian_desired_velocity_mps": ped.get("desired_velocity"),
                    "pedestrian_agent_type": ped.get("agent_type", ""),
                    "pedestrian_policy": ped.get("policy", ""),
                    "pedestrian_source_name": ped.get("source_name", ""),
                    "pedestrian_source_seq": ped.get("source_seq", 0),
                    "pedestrian_state_source": ped.get("state_source", "arena_peds"),
                    "pedestrian_state_source_topic": ped.get("state_source_topic", ped.get("topic")),
                    "relative_x_world": dx,
                    "relative_y_world": dy,
                    "relative_z_world": dz,
                    "relative_x_robot": relative_x_robot,
                    "relative_y_robot": relative_y_robot,
                    "relative_z_robot": dz,
                    "range_m": distance,
                    "range_3d_m": math.sqrt(dx * dx + dy * dy + dz * dz),
                    "bearing_robot_rad": bearing,
                    "elevation_robot_rad": math.atan2(dz, distance),
                    "radial_velocity_mps": radial_velocity,
                    **ray_labels,
                    **door_ray_labels,
                }
            )
    if not rows:
        raise ValueError("no labels could be aligned; check odometry/pedestrian topics and --max-pose-gap-ms")
    return rows


def write_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    if rows:
        pq.write_table(pa.Table.from_pylist(rows), path, compression="zstd")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write synchronized training labels in a dependency-free tabular form."""
    if not rows:
        raise ValueError("cannot write an empty metadata CSV")
    fieldnames = list(rows[0])
    for row in rows[1:]:
        fieldnames.extend(key for key in row if key not in fieldnames)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, separators=(",", ":")) if isinstance(value, (dict, list, tuple)) else value for key, value in row.items()})


def write_flac(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required for FLAC export (Ubuntu: sudo apt install ffmpeg)")
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "f32le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(audio.shape[1]),
        "-i",
        "pipe:0",
        "-c:a",
        "flac",
        "-compression_level",
        "8",
        str(path),
    ]
    subprocess.run(command, input=np.asarray(audio, dtype="<f4").tobytes(), check=True)


def write_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    """Write dependency-free stereo PCM when FFmpeg/FLAC is unavailable."""
    pcm = np.rint(np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(int(audio.shape[1]))
        stream.setsampwidth(2)
        stream.setframerate(int(sample_rate))
        stream.writeframes(pcm.tobytes())


def select_map_snapshot(rows: list[dict[str, Any]], timestamp_ns: int) -> dict[str, Any] | None:
    if not rows:
        return None
    ordered = sorted(rows, key=lambda row: row["timestamp_ns"])
    preceding = [row for row in ordered if row["timestamp_ns"] <= timestamp_ns]
    return preceding[-1] if preceding else ordered[0]


def write_map_snapshot(path: Path, snapshot: dict[str, Any]) -> dict[str, Any]:
    data = np.asarray(snapshot["data"], dtype=np.int8)
    metadata = {key: value for key, value in snapshot.items() if key != "data"}
    digest = hashlib.sha256(json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8") + data.tobytes()).hexdigest()
    np.savez_compressed(
        path,
        occupancy=data,
        timestamp_ns=np.int64(metadata["timestamp_ns"]),
        resolution=np.float64(metadata["resolution"]),
        origin=np.asarray(
            [metadata["origin_x"], metadata["origin_y"], metadata["origin_z"], metadata["origin_yaw"]],
            dtype=np.float64,
        ),
        frame_id=np.asarray(metadata["frame_id"]),
        topic=np.asarray(metadata["topic"]),
    )
    return {**metadata, "sha256": digest, "file": path.name}


def audio_statistics(audio: np.ndarray, channel_names: Sequence[str]) -> dict[str, Any]:
    per_channel = []
    for index in range(audio.shape[1]):
        values = audio[:, index]
        per_channel.append(
            {
                "index": index,
                "name": channel_names[index] if index < len(channel_names) else f"ch{index}",
                "rms": float(np.sqrt(np.mean(values * values))),
                "peak": float(np.max(np.abs(values))),
                "clipped_fraction": float(np.mean(np.abs(values) >= 0.999)),
            }
        )
    return {
        "rms": float(np.sqrt(np.mean(audio * audio))),
        "peak": float(np.max(np.abs(audio))),
        "clipped_fraction": float(np.mean(np.abs(audio) >= 0.999)),
        "per_channel": per_channel,
    }


def assemble_stem(
    name: str,
    chunks: list[AudioBlock],
    raw: np.ndarray,
    raw_summary: dict[str, Any],
    raw_namespace: str,
    robot_name: str,
    allow_audio_gaps: bool,
) -> tuple[np.ndarray | None, list[dict[str, Any]], dict[str, Any] | None, dict[str, Any] | None]:
    """Assemble one optional four-channel stem and check it lines up with raw_array."""
    if not chunks:
        return None, [], None, None
    stem, timing, summary = assemble_audio(chunks)
    if not np.all(np.isfinite(stem)):
        raise ValueError(f"{name} audio contains NaN or infinite values")
    if not allow_audio_gaps and summary["gap_frames"]:
        raise ValueError(f"{name} audio has missing sample frames; inspect audio_timing.parquet or use --allow-audio-gaps")
    if stem.shape[1] != 4:
        raise ValueError(f"{name} must contain exactly four microphone channels, got {stem.shape[1]}")
    if stem.shape[0] != raw.shape[0]:
        raise ValueError(f"{name} must cover the same samples as raw_array, got {stem.shape[0]} frames against {raw.shape[0]}")
    if summary["sample_rate"] != raw_summary["sample_rate"]:
        raise ValueError(f"{name} and raw_array sample rates differ")
    if summary["channel_names"] != raw_summary["channel_names"]:
        raise ValueError(f"{name} channel_names must match raw_array")
    if summary["first_timestamp_ns"] != raw_summary["first_timestamp_ns"]:
        raise ValueError(f"{name} and raw_array do not start on the same sample")
    if summary["max_timestamp_error_ns"] > round(1_000_000_000 / summary["sample_rate"]):
        raise ValueError(f"{name} timestamps are not sample-contiguous")
    if summary["topic"] != f"{raw_namespace}/{robot_name}/audio/{name}":
        raise ValueError(f"{name} {summary['topic']!r} does not belong to the raw_array robot {raw_namespace}/{robot_name}")
    return stem, timing, summary, audio_statistics(stem, summary["channel_names"])


def flatten_transforms(transforms: dict[tuple[str, str], list[dict[str, Any]]]) -> list[dict[str, Any]]:
    return [{"parent_frame": parent, "child_frame": child, **row} for (parent, child), rows in transforms.items() for row in rows]


def load_episode_metadata(mcap_path: Path, run_dir: Path) -> tuple[dict[str, Any], str | None]:
    candidates = sorted(mcap_path.parent.glob("episode_*.yaml"))
    if not candidates:
        candidates = sorted(run_dir.glob("episode_*/episode_*.yaml"))
    if len(candidates) > 1:
        raise ValueError(f"multiple episode metadata files found for {mcap_path}")
    if not candidates:
        return {}, None
    value = yaml.safe_load(candidates[0].read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"episode metadata is not a mapping: {candidates[0]}")
    return value, str(candidates[0])


def resolve_mcap(path: Path) -> tuple[Path, Path]:
    path = path.resolve()
    if path.is_file():
        run_dir = path.parent.parent if path.parent.name == "recording" else path.parent
        return path, run_dir
    candidates = sorted(path.glob("recording/*.mcap")) + sorted(path.glob("episode_*/*.mcap")) + sorted(path.glob("*.mcap"))
    if len(candidates) != 1:
        raise ValueError(f"expected exactly one MCAP below {path}, found {len(candidates)}")
    run_dir = path.parent if path.name == "recording" else path
    return candidates[0], run_dir


@dataclass(frozen=True)
class RobotAudio:
    """One robot's episode audio, its raw array, headphone monitor and optional stems."""

    namespace: str
    name: str
    raw: np.ndarray
    raw_timing: list[dict[str, Any]]
    raw_summary: dict[str, Any]
    raw_statistics: dict[str, Any]
    rendered: np.ndarray
    rendered_timing: list[dict[str, Any]]
    rendered_summary: dict[str, Any]
    rendered_statistics: dict[str, Any]
    stems: dict[ArrayStream, tuple[np.ndarray | None, list[dict[str, Any]], dict[str, Any] | None, dict[str, Any] | None]]


def assemble_robot_audio(
    namespace: str,
    robot: str,
    streams: dict[ArrayStream, list[AudioBlock]],
    args: argparse.Namespace,
    start_ns: int,
    end_ns: int | None,
) -> RobotAudio:
    """Clip one robot's streams to the episode and check they line up."""
    for stream in (ArrayStream.RAW, ArrayStream.MONITOR):
        if stream not in streams:
            raise ValueError(f"{namespace}/{robot}/audio/{stream} was not recorded")
    raw, raw_timing, raw_summary = assemble_audio(clip_audio_chunks(streams[ArrayStream.RAW], start_ns, end_ns))
    rendered, rendered_timing, rendered_summary = assemble_audio(clip_audio_chunks(streams[ArrayStream.MONITOR], start_ns, end_ns))
    if not np.all(np.isfinite(raw)) or not np.all(np.isfinite(rendered)):
        raise ValueError(f"{robot} audio contains NaN or infinite values")
    if not args.allow_audio_gaps and (raw_summary["gap_frames"] or rendered_summary["gap_frames"]):
        raise ValueError(f"{robot} audio has missing sample frames; inspect audio_timing.parquet or use --allow-audio-gaps")
    if args.expected_duration is not None:
        for summary in (raw_summary, rendered_summary):
            recorded_duration = summary["recorded_frames"] / summary["sample_rate"]
            if recorded_duration + args.duration_tolerance < args.expected_duration:
                raise ValueError(f"{summary['topic']} has only {recorded_duration:.3f}s of samples; expected {args.expected_duration:.3f}s")
    if rendered.shape[1] != 2:
        raise ValueError(f"{rendered_summary['topic']} must be stereo, got {rendered.shape[1]} channels")
    if rendered_summary["channel_names"] != ["left", "right"]:
        raise ValueError(f"{rendered_summary['topic']} channel_names must be [left, right]")
    if raw.shape[1] != 4:
        raise ValueError(f"{raw_summary['topic']} must contain exactly four microphone channels, got {raw.shape[1]}")
    if len(raw_summary["channel_names"]) != raw_summary["channels"]:
        raise ValueError(f"{raw_summary['topic']} must provide one channel name per channel")
    for field in ("frame_ids", "microphone_positions", "microphone_yaw_rad"):
        if len(raw_summary[field]) != raw_summary["channels"]:
            raise ValueError(f"{raw_summary['topic']} must provide one {field} value per microphone channel")
    if not str(raw_summary["microphone_frame"]).strip():
        raise ValueError(f"{raw_summary['topic']} microphone frame is empty")
    for summary in (raw_summary, rendered_summary):
        if summary["max_timestamp_error_ns"] > round(1_000_000_000 / summary["sample_rate"]):
            raise ValueError(f"{summary['topic']} timestamps are not sample-contiguous")
    stems = {stem: assemble_stem(stem, clip_audio_chunks(streams.get(stem, []), start_ns, end_ns), raw, raw_summary, namespace, robot, args.allow_audio_gaps) for stem in STEMS}
    rendered_statistics = audio_statistics(rendered, rendered_summary["channel_names"])
    if rendered_statistics["rms"] <= args.silence_rms_threshold:
        raise ValueError(f"{rendered_summary['topic']} is silent (RMS {rendered_statistics['rms']:g})")
    if rendered_statistics["clipped_fraction"] > args.clipping_fraction_threshold:
        raise ValueError(f"{rendered_summary['topic']} clipping fraction {rendered_statistics['clipped_fraction']:g} exceeds {args.clipping_fraction_threshold:g}")
    return RobotAudio(
        namespace=namespace,
        name=robot,
        raw=raw,
        raw_timing=raw_timing,
        raw_summary=raw_summary,
        raw_statistics=audio_statistics(raw, raw_summary["channel_names"]),
        rendered=rendered,
        rendered_timing=rendered_timing,
        rendered_summary=rendered_summary,
        rendered_statistics=rendered_statistics,
        stems=stems,
    )


def write_robot_index(path: Path, episode_id: str, namespace: str, validations: dict[str, str]) -> None:
    """Top-level validation of a multi-robot export, naming each robot's own validation file."""
    path.write_text(json.dumps({"valid": True, "episode_id": episode_id, "environment_namespace": namespace, "robots": validations}, indent=2) + "\n", encoding="utf-8")


def export(args: argparse.Namespace) -> Path:
    mcap_path, run_dir = resolve_mcap(args.input)
    indexed_run = re.fullmatch(r"(?P<index>[0-9]+)_(?P<scenario>.+)", run_dir.name)
    output = (args.output or run_dir / "acoustics_export").resolve()
    if output.exists() and any(output.iterdir()) and not args.force:
        raise FileExistsError(f"refusing to replace non-empty {output}; use --force")
    output.mkdir(parents=True, exist_ok=True)

    data = read_mcap(mcap_path)
    episode_metadata, episode_metadata_file = load_episode_metadata(mcap_path, run_dir)
    running_events = [event for event in data["episodes"] if event["outcome_state"] == 1]
    if not running_events:
        raise ValueError("recording has no RUNNING EpisodeRecord; refusing to mix simulator startup audio into the episode")
    episode_event = running_events[0]
    terminal_events = [event for event in data["episodes"] if event["episode_id"] == episode_event["episode_id"] and event["outcome_state"] in TERMINAL_OUTCOMES]
    terminal_event = terminal_events[-1] if terminal_events else None
    if terminal_event is None and not args.allow_nonterminal_episode:
        raise ValueError("recording has no terminal EpisodeRecord; the episode action must be cleanly completed or cancelled")
    episode_start_ns = episode_event["start_time_ns"] or episode_event["timestamp_ns"]
    episode_end_ns = None if args.expected_duration is None else episode_start_ns + round(args.expected_duration * 1_000_000_000)
    if not data["audio"]:
        raise ValueError("recording has no robot audio streams")
    namespaces = sorted({namespace for namespace, _robot in data["audio"]})
    if len(namespaces) != 1:
        raise ValueError(f"robot audio must share one environment namespace, found {namespaces}")
    raw_namespace = namespaces[0]
    tracks = [assemble_robot_audio(namespace, robot, streams, args, episode_start_ns, episode_end_ns) for (namespace, robot), streams in sorted(data["audio"].items())]
    multi_robot = len(tracks) > 1
    if multi_robot and args.robot_odom_topic:
        raise ValueError(f"--robot-odom-topic names one robot's odometry, the recording has robots {[track.name for track in tracks]}")
    artifact_prefix = args.artifact_prefix or (indexed_run.group("index") if indexed_run else None)
    run_prefix = f"{artifact_prefix}_" if artifact_prefix else ""
    run_validation_name = f"{run_prefix}validation.json"

    if args.basic_audio_pedestrians:
        pedestrian_rows = [row for rows in data["pedestrians"].values() for row in rows]
        if not pedestrian_rows:
            raise ValueError("recording has no pedestrian pose samples")
        robot_validations: dict[str, str] = {}
        for track in tracks:
            prefix = f"{run_prefix}{track.name}_" if multi_robot else run_prefix
            audio_name = f"{prefix}recording.wav" if prefix else "rendered.wav"
            pedestrians_name = f"{prefix}pedestrian_positions.parquet"
            validation_name = f"{prefix}validation.json"
            write_wav(output / audio_name, track.rendered, track.rendered_summary["sample_rate"])
            write_parquet(output / pedestrians_name, pedestrian_rows)
            (output / validation_name).write_text(
                json.dumps(
                    {
                        "valid": True,
                        "export_mode": "basic_audio_pedestrians",
                        "episode_id": episode_event["episode_id"],
                        "episode_start_ns": episode_start_ns,
                        "episode_end_ns": episode_end_ns,
                        "robot_name": track.name,
                        "rendered": track.rendered_summary,
                        "rendered_audio_statistics": track.rendered_statistics,
                        "rendered_audio_file": audio_name,
                        "pedestrian_positions_file": pedestrians_name,
                        "pedestrian_count": len(data["pedestrians"]),
                        "pedestrian_position_rows": len(pedestrian_rows),
                        "pedestrian_state_source": data["pedestrian_state_source"],
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            robot_validations[track.name] = validation_name
        if multi_robot:
            write_robot_index(output / run_validation_name, episode_event["episode_id"], raw_namespace, robot_validations)
        return output

    map_snapshot = select_map_snapshot(data["maps"]["map"], episode_start_ns)
    if map_snapshot is None:
        raise ValueError("recording has no environment occupancy map")
    if map_snapshot["data"].size != map_snapshot["width"] * map_snapshot["height"]:
        raise ValueError("recorded occupancy map dimensions do not match its data")
    if map_snapshot["topic"] != f"{raw_namespace}/map":
        raise ValueError(f"recorded map {map_snapshot['topic']!r} does not belong to audio environment {raw_namespace!r}")
    map_frame = str(map_snapshot["frame_id"]).strip("/")
    if not map_frame:
        raise ValueError("recorded occupancy map has an empty frame_id")
    pedestrian_frames = {str(row["frame_id"]).strip("/") for rows in data["pedestrians"].values() for row in rows}
    if not pedestrian_frames:
        if not args.allow_missing_pedestrians:
            raise ValueError("recording has no pedestrian pose samples; it cannot produce source-position labels (use --allow-missing-pedestrians only for audio/robot-only export)")
    elif any(not frame or not _same_frame(frame, map_frame) for frame in pedestrian_frames):
        raise ValueError(f"pedestrian poses must use occupancy-map frame {map_frame!r}; found {sorted(pedestrian_frames)}")
    scenario_source = run_dir / "scenario.yaml"
    if args.scenario_name and not scenario_source.is_file():
        raise ValueError(f"copied scenario.yaml is missing from run directory: {scenario_source}")
    scenario_sha256 = hashlib.sha256(scenario_source.read_bytes()).hexdigest() if scenario_source.is_file() else None
    if scenario_source.is_file():
        scenario_document = yaml.safe_load(scenario_source.read_text(encoding="utf-8")) or {}
        expected_pedestrian_count = len(scenario_document.get("dynamic") or [])
        recorded_pedestrian_count = len(data["pedestrians"])
        if recorded_pedestrian_count != expected_pedestrian_count:
            raise ValueError(f"recorded pedestrian count does not match scenario.yaml: expected {expected_pedestrian_count}, recorded {recorded_pedestrian_count}")
    scenario_target = output / "scenario.yaml"
    if scenario_source.is_file() and scenario_source.resolve() != scenario_target.resolve():
        shutil.copy2(scenario_source, scenario_target)
    outcome_state = terminal_event["outcome_state"] if terminal_event else episode_metadata.get("outcome_state")
    outcome_info = terminal_event["outcome_info"] if terminal_event else episode_metadata.get("outcome_info", "")
    door_snapshot = select_map_snapshot(data["maps"]["door_mask"], episode_start_ns)
    if door_snapshot is not None:
        if door_snapshot["data"].size != door_snapshot["width"] * door_snapshot["height"]:
            raise ValueError("recorded door-mask dimensions do not match its data")
        if door_snapshot["topic"] != f"{raw_namespace}/door_mask":
            raise ValueError("recorded door mask does not belong to the audio environment")
        if not _same_frame(str(door_snapshot["frame_id"]), map_frame):
            raise ValueError("door mask and occupancy map use different coordinate frames")

    robot_validations = {}
    for track in tracks:
        robot = track.name if multi_robot else None
        raw, raw_summary, rendered, rendered_summary = track.raw, track.raw_summary, track.rendered, track.rendered_summary
        stem_motor, stem_motor_timing, stem_motor_summary, stem_motor_statistics = track.stems[ArrayStream.STEM_MOTOR]
        stem_pedestrian, stem_pedestrian_timing, stem_pedestrian_summary, stem_pedestrian_statistics = track.stems[ArrayStream.STEM_PEDESTRIAN]
        stem_ambient, stem_ambient_timing, stem_ambient_summary, stem_ambient_statistics = track.stems[ArrayStream.STEM_AMBIENT]
        robot_odom = {topic: rows for topic, rows in data["odom"].items() if _owned_by(topic, robot)}
        if robot_odom or args.robot_odom_topic:
            odom_topic, robot_rows = _choose_odom(robot_odom, args.robot_odom_topic)
            robot_rows, robot_frame_transform = transform_robot_trajectory(
                robot_rows,
                data["transforms"],
                map_frame,
                round(args.max_pose_gap_ms * 1_000_000),
            )
        else:
            odom_topic, robot_rows, robot_frame_transform = robot_trajectory_from_tf(data["transforms"], map_frame, robot)
        prefix = f"{run_prefix}{track.name}_" if multi_robot else run_prefix
        rendered_audio_name = f"{prefix}recording.wav" if prefix else "rendered.wav"
        context = {
            "world": args.world_name or episode_event["world"] or run_dir.parent.name,
            "scenario": args.scenario_name or (indexed_run.group("scenario") if indexed_run else run_dir.name),
            "execution_index": (args.execution_index if args.execution_index is not None else (int(indexed_run.group("index")) if indexed_run else None)),
            "recording_file": rendered_audio_name,
            "scenario_config_file": "scenario.yaml",
            "scenario_config_sha256": scenario_sha256,
            "episode_id": episode_event["episode_id"],
            "episode_outcome_state": outcome_state,
            "episode_outcome": OUTCOME_LABELS.get(outcome_state, str(outcome_state)) if outcome_state is not None else None,
            "episode_outcome_info": outcome_info,
        }
        activity_topic = f"{track.namespace}/{track.name}/audio/{ArrayStream.ACTIVITY}"
        activity_records = [record for record in data["rendered_sound_activity"] if record["topic"] == activity_topic]
        activity_intervals = (
            build_rendered_activity_intervals(
                activity_records,
                capture_start_ns=int(raw_summary["first_timestamp_ns"]),
                capture_end_ns=int(raw_summary["first_timestamp_ns"]) + round(raw.shape[0] * 1_000_000_000 / raw_summary["sample_rate"]),
                sample_rate=int(raw_summary["sample_rate"]),
                first_sample_index=int(raw_summary["first_sample_index"]),
            )
            if activity_records
            else None
        )
        if args.require_activity_annotations and not activity_intervals:
            raise ValueError(f"{track.name} has no rendered sound activity interval overlapping the capture; rebuild the microphone array and recorder before generating the final dataset")
        labels = build_labels(
            rendered,
            rendered_summary,
            raw,
            raw_summary,
            robot_rows,
            data["pedestrians"],
            frame_ms=args.label_frame_ms,
            max_pose_gap_ms=args.max_pose_gap_ms,
            emit_robot_only=args.allow_missing_pedestrians,
            context=context,
            occupancy_map=map_snapshot,
            door_mask=door_snapshot,
            activity_intervals=activity_intervals,
        )
        rendered_flac_name = f"{prefix}recording.flac" if prefix else "rendered.flac"
        raw_wav_name = f"{prefix}raw.wav" if prefix else "raw.wav"
        stem_motor_wav_name = f"{prefix}stem_motor.wav" if prefix else "stem_motor.wav"
        stem_pedestrian_wav_name = f"{prefix}stem_pedestrian.wav" if prefix else "stem_pedestrian.wav"
        stem_ambient_wav_name = f"{prefix}stem_ambient.wav" if prefix else "stem_ambient.wav"
        raw_flac_name = f"{prefix}raw.flac" if prefix else "raw.flac"
        metadata_csv_name = f"{prefix}meta.csv" if prefix else "metadata.csv"
        timing_name = f"{prefix}audio_timing.parquet"
        robot_positions_name = f"{prefix}robot_positions.parquet"
        pedestrian_positions_name = f"{prefix}pedestrian_positions.parquet"
        frame_labels_name = f"{prefix}frame_labels.parquet"
        episode_events_name = f"{prefix}episode_events.parquet"
        tf_transforms_name = f"{prefix}tf_transforms.parquet"
        sound_events_name = f"{prefix}sound_events.parquet"
        continuous_states_name = f"{prefix}continuous_sound_states.parquet"
        sound_activity_name = f"{prefix}sound_activity.parquet"
        occupancy_map_name = f"{prefix}occupancy_map.npz"
        door_mask_name = f"{prefix}door_mask.npz"
        validation_name = f"{prefix}validation.json"
        manifest_name = f"{prefix}manifest.yaml" if prefix else "dataset_manifest.yaml"

        write_wav(output / rendered_audio_name, rendered, rendered_summary["sample_rate"])
        write_wav(output / raw_wav_name, raw, raw_summary["sample_rate"])
        if stem_motor is not None:
            write_wav(output / stem_motor_wav_name, stem_motor, raw_summary["sample_rate"])
        if stem_pedestrian is not None:
            write_wav(output / stem_pedestrian_wav_name, stem_pedestrian, raw_summary["sample_rate"])
        if stem_ambient is not None:
            write_wav(output / stem_ambient_wav_name, stem_ambient, raw_summary["sample_rate"])
        if args.flac:
            write_flac(output / rendered_flac_name, rendered, rendered_summary["sample_rate"])
        if args.raw_flac:
            write_flac(output / raw_flac_name, raw, raw_summary["sample_rate"])
        write_csv(output / metadata_csv_name, labels)
        write_parquet(output / timing_name, track.raw_timing + stem_motor_timing + stem_pedestrian_timing + stem_ambient_timing + track.rendered_timing)
        write_parquet(output / robot_positions_name, robot_rows)
        write_parquet(output / pedestrian_positions_name, [row for rows in data["pedestrians"].values() for row in rows])
        write_parquet(output / frame_labels_name, labels)
        write_parquet(output / episode_events_name, data["episodes"])
        write_parquet(output / tf_transforms_name, flatten_transforms(data["transforms"]))
        write_parquet(output / sound_events_name, data["sound_events"])
        write_parquet(output / continuous_states_name, data["continuous_sound_states"])
        write_parquet(output / sound_activity_name, activity_intervals or [])
        map_metadata = write_map_snapshot(output / occupancy_map_name, map_snapshot)
        door_metadata = write_map_snapshot(output / door_mask_name, door_snapshot) if door_snapshot is not None else None

        validation = {
            "valid": True,
            "timestamp_semantics": "AudioFrame.header.stamp is simulation time of first sample frame",
            "raw_lossless_location": str(mcap_path),
            "scenario_config_file": "scenario.yaml" if scenario_source.is_file() else None,
            "scenario_config_sha256": scenario_sha256,
            "episode_metadata_file": episode_metadata_file,
            "episode_id": episode_event["episode_id"],
            "episode_outcome_state": outcome_state,
            "episode_outcome": OUTCOME_LABELS.get(outcome_state, str(outcome_state)) if outcome_state is not None else None,
            "episode_outcome_info": outcome_info,
            "terminal_episode_recorded": terminal_event is not None,
            "ros_distribution": episode_metadata.get("ros_distro"),
            "arena_git_revision": episode_metadata.get("arena_git_sha"),
            "arena_git_dirty": episode_metadata.get("arena_git_dirty"),
            "recorded_topics": episode_metadata.get("recorded_topics") or sorted(data["topic_types"]),
            "raw": raw_summary,
            "stem_motor": stem_motor_summary,
            "stem_pedestrian": stem_pedestrian_summary,
            "stem_ambient": stem_ambient_summary,
            "rendered": rendered_summary,
            "raw_audio_statistics": track.raw_statistics,
            "stem_motor_audio_statistics": stem_motor_statistics,
            "stem_pedestrian_audio_statistics": stem_pedestrian_statistics,
            "stem_ambient_audio_statistics": stem_ambient_statistics,
            "rendered_audio_statistics": track.rendered_statistics,
            "robot_odom_topic": odom_topic,
            "robot_frame_transform": robot_frame_transform,
            "environment_namespace": raw_namespace,
            "robot_name": track.name,
            "occupancy_map": map_metadata,
            "door_mask": door_metadata,
            "pedestrian_count": len(data["pedestrians"]),
            "pedestrian_state_source": data["pedestrian_state_source"],
            "has_pedestrian_labels": bool(data["pedestrians"]),
            "label_rows": len(labels),
            "sound_event_count": len(data["sound_events"]),
            "continuous_sound_state_count": len(data["continuous_sound_states"]),
            "rendered_sound_activity_record_count": len(activity_records),
            "sound_activity_interval_count": len(activity_intervals or []),
            "activity_annotations_available": activity_intervals is not None,
            "rendered_rms": track.rendered_statistics["rms"],
            "rendered_peak": track.rendered_statistics["peak"],
            "rendered_clipped_fraction": track.rendered_statistics["clipped_fraction"],
            "rendered_left_right_difference_rms": float(np.sqrt(np.mean((rendered[:, 0] - rendered[:, 1]) ** 2))),
            "clock_first_ns": min(data["clock"]) if data["clock"] else None,
            "clock_last_ns": max(data["clock"]) if data["clock"] else None,
            "episode_start_ns": episode_start_ns,
            "episode_end_ns": episode_end_ns,
            "rendered_audio_file": rendered_audio_name,
            "raw_audio_file": raw_wav_name,
            "stem_motor_audio_file": stem_motor_wav_name if stem_motor is not None else None,
            "stem_pedestrian_audio_file": stem_pedestrian_wav_name if stem_pedestrian is not None else None,
            "stem_ambient_audio_file": stem_ambient_wav_name if stem_ambient is not None else None,
            "metadata_csv_file": metadata_csv_name,
            "audio_timing_file": timing_name,
            "episode_events_file": episode_events_name,
            "tf_transforms_file": tf_transforms_name,
        }
        (output / validation_name).write_text(json.dumps(validation, indent=2) + "\n", encoding="utf-8")
        (output / manifest_name).write_text(
            yaml.safe_dump(
                {
                    "schema_version": 3,
                    **context,
                    "recording_mcap": str(mcap_path),
                    "episode_metadata": episode_metadata_file,
                    "rendered_audio": rendered_audio_name,
                    "metadata_csv": metadata_csv_name,
                    "raw_audio": raw_wav_name,
                    "raw_audio_flac": raw_flac_name if args.raw_flac else None,
                    "stem_motor_audio": stem_motor_wav_name if stem_motor is not None else None,
                    "stem_pedestrian_audio": stem_pedestrian_wav_name if stem_pedestrian is not None else None,
                    "stem_ambient_audio": stem_ambient_wav_name if stem_ambient is not None else None,
                    "raw_lossless_location": str(mcap_path),
                    "audio_timing": timing_name,
                    "episode_events": episode_events_name,
                    "frame_labels": frame_labels_name,
                    "robot_positions": robot_positions_name,
                    "pedestrian_positions": pedestrian_positions_name,
                    "tf_transforms": tf_transforms_name,
                    "sound_events": sound_events_name if data["sound_events"] else None,
                    "continuous_sound_states": continuous_states_name if data["continuous_sound_states"] else None,
                    "sound_activity": sound_activity_name if activity_intervals else None,
                    "robot_frame_transform": robot_frame_transform,
                    "occupancy_map": map_metadata,
                    "door_mask": door_metadata,
                    "validation": validation_name,
                    "timestamp_unit": "nanoseconds",
                    "timestamp_clock": "ROS simulation time (/clock)",
                    "label_frame_ms": args.label_frame_ms,
                    "max_pose_gap_ms": args.max_pose_gap_ms,
                    "expected_duration_seconds": args.expected_duration,
                    "topics": data["topic_types"],
                    "episode": {
                        "id": episode_event["episode_id"],
                        "outcome_state": outcome_state,
                        "outcome": OUTCOME_LABELS.get(outcome_state, str(outcome_state)) if outcome_state is not None else None,
                        "outcome_info": outcome_info,
                    },
                    "runtime": {
                        "ros_distribution": episode_metadata.get("ros_distro"),
                        "arena_git_revision": episode_metadata.get("arena_git_sha"),
                        "arena_git_dirty": episode_metadata.get("arena_git_dirty"),
                        "recorded_topics": episode_metadata.get("recorded_topics") or sorted(data["topic_types"]),
                    },
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        robot_validations[track.name] = validation_name
    if multi_robot:
        write_robot_index(output / run_validation_name, episode_event["episode_id"], raw_namespace, robot_validations)
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export synchronized raw/rendered acoustics and source-position labels from an Arena MCAP")
    parser.add_argument("input", type=Path, help="run directory or recording MCAP")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--artifact-prefix", help="safe filename prefix, for example the execution index 0001")
    parser.add_argument("--execution-index", type=int)
    parser.add_argument("--world-name")
    parser.add_argument("--scenario-name")
    parser.add_argument("--robot-odom-topic")
    parser.add_argument("--label-frame-ms", type=float, default=20.0)
    parser.add_argument("--max-pose-gap-ms", type=float, default=100.0)
    parser.add_argument("--expected-duration", type=float)
    parser.add_argument("--duration-tolerance", type=float, default=0.25)
    parser.add_argument("--allow-audio-gaps", action="store_true")
    parser.add_argument("--silence-rms-threshold", type=float, default=1e-5)
    parser.add_argument(
        "--basic-audio-pedestrians",
        action="store_true",
        help="export only rendered audio and pedestrian positions (useful for backends without robot odometry)",
    )
    parser.add_argument("--clipping-fraction-threshold", type=float, default=0.01)
    parser.add_argument("--raw-flac", action="store_true", help="also make a listening-oriented FLAC; float MCAP remains the lossless raw representation")
    parser.add_argument("--flac", action="store_true", help="also export rendered FLAC (requires FFmpeg); WAV is always written")
    parser.add_argument(
        "--require-activity-annotations",
        action="store_true",
        help="reject recordings without sample-clock rendered source annotations",
    )
    parser.add_argument(
        "--allow-nonterminal-episode",
        action="store_true",
        help="export a legacy/incomplete bag without a terminal EpisodeRecord (not accepted by the dataset runner)",
    )
    parser.add_argument(
        "--allow-missing-pedestrians",
        action="store_true",
        help="export audio/robot-only metadata when no pedestrian state samples were recorded; not valid source-position training data",
    )
    parser.add_argument("--force", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.artifact_prefix and (args.artifact_prefix in {".", ".."} or any(character in args.artifact_prefix for character in "/\\\0")):
        print("export_acoustics_recording: ERROR: --artifact-prefix must be one safe filename component")
        return 2
    try:
        output = export(args)
    except (FileExistsError, FileNotFoundError, RuntimeError, subprocess.CalledProcessError, ValueError) as exc:
        print(f"export_acoustics_recording: ERROR: {exc}")
        return 2
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
