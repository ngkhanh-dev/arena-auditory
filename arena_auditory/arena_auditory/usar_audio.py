"""USAR fixture sources on the regular continuous propagation path."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import cast

import attrs
from arena_auditory_msgs.msg import ContinuousAudioSourceState, SoundSource
from arena_rclpy_mixins import ArenaMixinNode
from arena_rclpy_mixins.qos import latched, reliable
from arena_rclpy_mixins.Time import Time
from arena_runtime_msgs.msg import EpisodeRecord
from arena_simulation_setup.tree.assets.sound_catalog import AgentKind
from std_msgs.msg import Bool, Header, String

from arena_auditory.constants import (
    STATE_EPISODE,
    USAR_AUDIO_ACK,
    USAR_AUDIO_COMMAND,
    USAR_AUDIO_TRACE,
    USAR_WORKER_TAG,
)
from arena_auditory.shared import SourceSpec
from arena_auditory.synthetic import bed_key
from arena_auditory.usar_timing import Command, Fixture, Timeline
from arena_auditory.world import AcousticWorld


def worker_source(
    fixture: Fixture,
    episode_id: int,
    start_ns: int,
    offset: tuple[float, float],
    *,
    active: bool,
) -> SourceSpec:
    x, y = fixture.worker_xy
    return SourceSpec(
        id=f"usar:{episode_id}:{fixture.worker}:work",
        kind="motor",
        asset_id=bed_key(fixture.seed, 0),
        model="wav_loop",
        agent_kind=AgentKind.ENVIRONMENT,
        agent_name=fixture.worker,
        position=(x + offset[0], y + offset[1], 0.25),
        reference_distance_m=fixture.reference_distance_m,
        level_db=fixture.worker_level_dba,
        loop=True,
        active=active,
        program_start_ns=start_ns,
        tags=(USAR_WORKER_TAG,),
    )


class UsarAudio:
    def __init__(
        self,
        node: ArenaMixinNode,
        fixture_path: str,
        submit: Callable[[ContinuousAudioSourceState], None],
    ) -> None:
        self._node = node
        self._fixture = Fixture.load(Path(fixture_path))
        self._submit = submit
        self._timeline: Timeline | None = None
        self._episode_id = -1
        self._controls_callers = False
        self._call_inputs: dict[str, ContinuousAudioSourceState] = {}
        self._call_states: dict[str, tuple[bool, bool]] = {}
        self._program_starts: dict[str, int] = {}
        self._last_worker: ContinuousAudioSourceState | None = None
        self._applied: dict[str, object] | None = None
        self._acks = node.create_publisher(String, USAR_AUDIO_ACK, reliable(64))
        self._trace = node.create_publisher(String, USAR_AUDIO_TRACE, reliable(64))
        node.create_subscription(String, USAR_AUDIO_COMMAND, self._on_command, reliable(64))
        node.create_subscription(EpisodeRecord, STATE_EPISODE, self._on_episode, latched(20))
        node.create_subscription(Bool, "state/resetting", self._on_reset, latched(1))

    def _report(self, event: str, **fields: object) -> None:
        self._trace.publish(
            String(
                data=json.dumps(
                    {
                        "event": event,
                        "episode_id": self._episode_id,
                        "sim_ns": self._node.sim_time.to_nanoseconds(),
                        **fields,
                    }
                )
            )
        )

    def _on_command(self, msg: String) -> None:
        now = self._node.sim_time.to_nanoseconds()
        timeline = self._timeline
        ack: dict[str, object] = {
            "event": "command_ack",
            "episode_id": self._episode_id,
            "received_ns": now,
        }
        try:
            fields: object = json.loads(msg.data)
            if isinstance(fields, dict):
                ack["request_id"] = cast(dict[str, object], fields).get("request_id")
            command = Command.parse(fields)
            ack.update(operation=command.operation, requested_ns=command.at_ns)
            if timeline is None:
                raise ValueError("USAR audio fixture is not running")
            when, duplicate = timeline.accept(command, now)
            ack.update(
                accepted=True,
                scheduled_ns=when,
                duplicate=duplicate,
                worker_applied=self._applied,
            )
        except (TypeError, ValueError) as exc:
            ack.update(accepted=False, reason=str(exc))
        self._acks.publish(String(data=json.dumps(ack)))
        self._trace.publish(String(data=json.dumps(ack)))

    def _on_episode(self, msg: EpisodeRecord) -> None:
        episode_id = int(msg.episode_id)
        if msg.outcome_state == EpisodeRecord.RUNNING and episode_id != self._episode_id:
            self._retire()
            self._episode_id = episode_id
            self._controls_callers = (msg.world, msg.seed) == (
                self._fixture.world,
                self._fixture.seed,
            ) and any(mode.key == "robots" and mode.value == "team_search" for mode in msg.modes)
            if self._controls_callers:
                self._timeline = Timeline(
                    self._fixture,
                    episode_id,
                    Time.from_msg(msg.start_time).to_nanoseconds(),
                )
                self._report(
                    "episode_start",
                    worker=self._fixture.worker,
                    profile="seeded_pink_work_noise",
                    waveform_seed=self._fixture.seed,
                    weighting="A",
                    level_dba=self._fixture.worker_level_dba,
                    reference_distance_m=self._fixture.reference_distance_m,
                )
        elif msg.outcome_state > EpisodeRecord.RUNNING and episode_id == self._episode_id:
            self._retire()

    def _on_reset(self, msg: Bool) -> None:
        if msg.data:
            self._retire()

    def _retire(self) -> None:
        if self._timeline is not None:
            sources = list(self._call_inputs.values())
            if self._last_worker is not None:
                sources.append(self._last_worker)
            for state in sources:
                self._send(
                    state.header.frame_id,
                    attrs.evolve(SourceSpec.from_msg(state.source), active=False),
                )
            self._report("episode_end")
        self._timeline = None
        self._call_inputs.clear()
        self._call_states.clear()
        self._program_starts.clear()
        self._last_worker = None
        self._applied = None

    def intercept(self, msg: ContinuousAudioSourceState) -> bool:
        if not self._controls_callers or not msg.source.id.startswith("environment:"):
            return False
        caller = msg.source.agent_name.rsplit("/", 1)[-1]
        if caller not in self._fixture.caller_phases:
            return False
        if self._timeline is not None and Time.from_msg(msg.header.stamp).to_nanoseconds() >= self._timeline.start_ns:
            self._call_inputs[caller] = msg
        return True

    def _send(self, frame: str, source: SourceSpec) -> ContinuousAudioSourceState:
        state = ContinuousAudioSourceState(
            header=Header(frame_id=frame, stamp=self._node.sim_time.to_msg()),
            source=source.to_msg(),
        )
        self._submit(state)
        return state

    def tick(self, world: AcousticWorld | None, frame: str | None) -> None:
        timeline = self._timeline
        now = self._node.sim_time.to_nanoseconds()
        if timeline is None or now < timeline.start_ns:
            return
        if world is None or frame is None or world.name != self._fixture.world:
            return
        for request, robot, scheduled in timeline.due_cues(now):
            self._report("call_out", request_id=request, actor=robot, scheduled_ns=scheduled)
        self._update_worker(timeline, now, world, frame)
        for caller, state in self._call_inputs.items():
            spontaneous, answer = timeline.caller_state(caller, now)
            previous = self._call_states.get(caller, (False, False))
            if (spontaneous or answer) and not any(previous):
                self._program_starts[caller] = now
            if (spontaneous, answer) != previous:
                self._report("caller_gate", caller=caller, spontaneous=spontaneous, answer=answer)
            self._call_states[caller] = (spontaneous, answer)
            source = attrs.evolve(
                SourceSpec.from_msg(state.source),
                active=spontaneous or answer,
                program_start_ns=self._program_starts.get(caller, 0),
            )
            self._send(state.header.frame_id, source)

    def worker_edge(self, world: AcousticWorld | None, frame: str | None) -> None:
        """Apply short pauses between propagation updates, without advancing callers."""
        timeline = self._timeline
        if timeline is None or not timeline.pauses or world is None or frame is None or world.name != self._fixture.world:
            return
        now = self._node.sim_time.to_nanoseconds()
        if now < timeline.start_ns:
            return
        active = not timeline.active_pauses(now)
        if self._last_worker is None or active != self._last_worker.source.active:
            self._update_worker(timeline, now, world, frame)

    def _update_worker(self, timeline: Timeline, now: int, world: AcousticWorld, frame: str) -> None:
        pauses = timeline.active_pauses(now)
        worker = worker_source(self._fixture, timeline.episode_id, timeline.start_ns, world.offset, active=not pauses)
        content = (
            ("pause_ids", json.dumps(pauses)),
            ("resume_request_ids", json.dumps(timeline.effective_resumes(now) if not pauses else [])),
        )
        self._last_worker = self._send(frame, attrs.evolve(worker, content=content))
        # Paused work is a source transition even outside microphone range.
        self.emitted(self._last_worker.source, self._last_worker.header)

    def current_worker(self, source: SoundSource) -> SoundSource | None:
        if self._timeline is None or self._last_worker is None or self._last_worker.source.id != source.id:
            return None
        return self._last_worker.source

    def emitted(self, source: SoundSource, stamp: Header) -> None:
        if USAR_WORKER_TAG not in source.tags or self.current_worker(source) is not source:
            return
        active = bool(source.active)
        if self._applied is not None and active == self._applied["working"]:
            return
        spec = SourceSpec.from_msg(source)
        resumed = active and self._applied is not None and not self._applied["working"]
        self._applied = {
            "event": "worker_applied",
            "episode_id": self._episode_id,
            "worker": self._fixture.worker,
            "working": active,
            "pause_ids": json.loads(spec.content_value("pause_ids") or "[]"),
            "resume_request_ids": json.loads(spec.content_value("resume_request_ids") or "[]") if resumed else [],
            "applied_ns": self._node.sim_time.to_nanoseconds(),
            "source_ns": Time.from_msg(stamp.stamp).to_nanoseconds(),
        }
        report = String(data=json.dumps(self._applied))
        self._acks.publish(report)
        self._trace.publish(report)
