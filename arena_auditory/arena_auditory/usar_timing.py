"""Sim-time acoustic scheduling for the shared USAR tuning fixture."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal, cast

import attrs
import yaml
from arena_robots.audio import NS_PER_S

type Operation = Literal["pause", "resume", "call_out"]


@attrs.frozen
class Fixture:
    world: str
    seed: int
    worker: str
    worker_xy: tuple[float, float]
    worker_level_dba: float
    reference_distance_m: float
    searchers: tuple[str, ...]
    caller_phases: dict[str, int]
    cycle_ns: int
    call_ns: int
    answer_delay_ns: int

    @classmethod
    def load(cls, path: Path) -> Fixture:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        config = raw["config"]
        worker = raw["worker"]["name"]
        (x, y, _) = next(row["start"] for row in raw["robots"] if row["name"] == worker)
        phases = [seconds_ns(value) for value in config["call_phases_s"]]
        cycle = seconds_ns(config["call_cycle_s"])
        duration = seconds_ns(config["call_on_s"])
        level = float(config["worker_level_dba"])
        reference = float(raw["worker"]["reference_distance_m"])
        if not all(math.isfinite(value) for value in (x, y, level, reference)) or reference <= 0.0:
            raise ValueError("worker needs a finite position and sound level and a positive reference distance")
        if not phases or duration <= 0 or any(phase + duration > cycle for phase in phases):
            raise ValueError("fixture call windows must fit within the cycle")
        if len(phases) != len(raw["callers"]):
            raise ValueError("fixture needs one call phase per caller")
        callers = {f"call_{index}": phase for index, phase in enumerate(phases, 1)}
        return cls(
            raw["world"],
            config["seed"],
            worker,
            (x, y),
            level,
            reference,
            tuple(row["name"] for row in raw["robots"] if row["model"] == "jackal" and row["name"] != worker),
            callers,
            cycle,
            duration,
            seconds_ns(config["answer_delay_s"]),
        )


def seconds_ns(value: float) -> int:
    if not math.isfinite(value) or value < 0:
        raise ValueError("times in seconds must be finite and nonnegative")
    return round(value * NS_PER_S)


@attrs.frozen
class Command:
    request_id: str
    episode_id: int
    operation: Operation
    actor: str
    at_ns: int
    duration_ns: int = 0
    pause_id: str = ""

    @classmethod
    def parse(cls, fields: object) -> Command:
        if not isinstance(fields, dict):
            raise ValueError("expected an acoustic command object")
        data = cast(dict[str, object], fields)
        operation = data.get("operation")
        if operation not in ("pause", "resume", "call_out"):
            raise ValueError("operation must be pause, resume or call_out")
        request_id, actor = data.get("request_id"), data.get("actor")
        if not isinstance(request_id, str) or not request_id.strip() or not isinstance(actor, str) or not actor.strip():
            raise ValueError("request_id and actor must be nonempty strings")
        episode_id, at_ns = data.get("episode_id"), data.get("at_ns")
        if type(episode_id) is not int or type(at_ns) is not int or episode_id < 0 or at_ns < 0:
            raise ValueError("episode_id and at_ns must be nonnegative integers")
        duration = data.get("duration_ns", 0)
        pause_id = data.get("pause_id", "")
        if operation == "pause" and (type(duration) is not int or duration <= 0):
            raise ValueError("pause needs a positive integer duration_ns")
        if operation == "resume" and (not isinstance(pause_id, str) or not pause_id.strip()):
            raise ValueError("resume needs the pause_id it closes")
        return cls(request_id, episode_id, cast(Operation, operation), actor, at_ns, duration if type(duration) is int else 0, pause_id if isinstance(pause_id, str) else "")


type Window = tuple[int, int]


class Timeline:
    def __init__(self, fixture: Fixture, episode_id: int, start_ns: int) -> None:
        self.fixture = fixture
        self.episode_id = episode_id
        self.start_ns = start_ns
        self.pauses: dict[str, Window] = {}
        self.answers: dict[str, Window] = {}
        self._cues: dict[str, tuple[int, str]] = {}
        self._resumes: dict[str, tuple[str, int]] = {}
        self._accepted: dict[str, tuple[Command, int]] = {}

    def accept(self, command: Command, now_ns: int) -> tuple[int, bool]:
        if command.episode_id != self.episode_id or command.at_ns < self.start_ns:
            raise ValueError("command belongs to another episode")
        existing = self._accepted.get(command.request_id)
        if existing is not None:
            if existing[0] != command:
                raise ValueError("request_id was already used for different data")
            return existing[1], True
        when = max(now_ns, command.at_ns)
        if command.operation == "call_out":
            if command.actor not in self.fixture.searchers:
                raise ValueError("call-out must name a fixture search robot")
            self._cues[command.request_id] = (when, command.actor)
        elif command.actor != self.fixture.worker:
            raise ValueError("pause and resume must name the fixture worker")
        elif command.operation == "pause":
            end = command.at_ns + command.duration_ns
            if end <= when:
                raise ValueError("pause window already expired")
            self.pauses[command.request_id] = (when, end)
        else:
            if command.pause_id not in self.pauses:
                raise ValueError("unknown pause_id")
            start, end = self.pauses[command.pause_id]
            new_end = max(start, when)
            if new_end < end:
                self.pauses[command.pause_id] = (start, new_end)
                self._resumes[command.pause_id] = (command.request_id, end)
        self._accepted[command.request_id] = command, when
        return when, False

    def due_cues(self, now_ns: int) -> list[tuple[str, str, int]]:
        due = sorted((when, request, actor) for request, (when, actor) in self._cues.items() if when <= now_ns)
        for _, request, _ in due:
            del self._cues[request]
            answer_start = now_ns + self.fixture.answer_delay_ns
            for caller in self.fixture.caller_phases:
                if self.answers.get(caller, (0, 0))[1] <= now_ns:
                    self.answers[caller] = (
                        answer_start,
                        answer_start + self.fixture.call_ns,
                    )
        return [(request, actor, when) for when, request, actor in due]

    def active_pauses(self, now_ns: int) -> list[str]:
        return sorted(request for request, (start, end) in self.pauses.items() if start <= now_ns < end)

    def effective_resumes(self, now_ns: int) -> list[str]:
        """Resume requests whose shortening still affects the worker gate at this tick."""
        return sorted(
            request for pause_id, (request, previous_end) in self._resumes.items()
            if self.pauses[pause_id][0] < self.pauses[pause_id][1] <= now_ns < previous_end
        )

    def caller_state(self, caller: str, now_ns: int) -> tuple[bool, bool]:
        elapsed = now_ns - self.start_ns
        phase = self.fixture.caller_phases[caller]
        begin, end = self.answers.get(caller, (0, 0))
        return (
            elapsed >= 0 and phase <= elapsed % self.fixture.cycle_ns < phase + self.fixture.call_ns,
            begin <= now_ns < end,
        )
