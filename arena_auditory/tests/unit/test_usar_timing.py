from pathlib import Path

import pytest

from arena_auditory.usar_timing import Command, Fixture, Timeline, seconds_ns


def fixture() -> Fixture:
    return Fixture(
        "tuning",
        7,
        "worker",
        (1.0, 3.0),
        75.0,
        1.0,
        ("jackal_1", "jackal_2"),
        {"call_1": seconds_ns(1), "call_2": seconds_ns(6)},
        seconds_ns(10),
        seconds_ns(2),
        seconds_ns(1),
    )


def test_overlapping_pause_windows_only_resume_when_the_last_pause_ends() -> None:
    timeline = Timeline(fixture(), 1, 0)
    timeline.accept(Command("a", 1, "pause", "worker", 10, 20), 0)
    timeline.accept(Command("b", 1, "pause", "worker", 20, 30), 0)
    assert timeline.active_pauses(20) == ["a", "b"]
    timeline.accept(Command("end-a", 1, "resume", "worker", 25, pause_id="a"), 24)
    assert timeline.active_pauses(25) == ["b"]
    assert timeline.active_pauses(49) == ["b"]
    assert timeline.active_pauses(50) == []


def test_retry_after_missing_ack_keeps_original_pause_and_rejects_conflict() -> None:
    timeline = Timeline(fixture(), 1, 0)
    command = Command("a", 1, "pause", "worker", 10, 20)
    assert timeline.accept(command, 12) == (12, False)
    assert timeline.accept(command, 32) == (12, True)
    assert timeline.active_pauses(32) == []
    with pytest.raises(ValueError, match="different data"):
        timeline.accept(Command("a", 1, "pause", "worker", 10, 25), 12)


def test_fresh_episode_clears_pause_and_pending_answers() -> None:
    old = Timeline(fixture(), 1, 0)
    old.accept(Command("a", 1, "pause", "worker", 0, seconds_ns(12)), 0)
    old.accept(Command("cue", 1, "call_out", "jackal_1", 0), 0)
    old.due_cues(0)
    assert old.active_pauses(1) == ["a"]
    new = Timeline(fixture(), 2, seconds_ns(1))
    with pytest.raises(ValueError, match="another episode"):
        new.accept(Command("a", 1, "pause", "worker", 0, 1), seconds_ns(2))
    assert new.active_pauses(seconds_ns(2)) == []
    assert new.caller_state("call_1", seconds_ns(2)) == (True, False)


def test_callout_delay_and_overlapping_spontaneous_answer() -> None:
    timeline = Timeline(fixture(), 1, seconds_ns(30))
    timeline.accept(Command("a", 1, "call_out", "jackal_1", seconds_ns(31)), seconds_ns(31))
    assert timeline.due_cues(seconds_ns(31)) == [("a", "jackal_1", seconds_ns(31))]
    timeline.accept(Command("b", 1, "call_out", "jackal_2", seconds_ns(31.5)), seconds_ns(31.5))
    timeline.due_cues(seconds_ns(31.5))
    assert timeline.caller_state("call_1", seconds_ns(31.9)) == (True, False)
    assert timeline.caller_state("call_1", seconds_ns(32)) == (True, True)
    assert timeline.caller_state("call_1", seconds_ns(33)) == (False, True)
    assert timeline.caller_state("call_1", seconds_ns(34)) == (False, False)
    assert timeline.caller_state("call_2", seconds_ns(36)) == (True, False)


def test_fixture_uses_two_call_phases_and_worker_pose(tmp_path: Path) -> None:
    path = tmp_path / "fixture.yaml"
    path.write_text("""world: test
config: {seed: 7, worker_level_dba: 75, call_phases_s: [1, 6], call_cycle_s: 10, call_on_s: 2, answer_delay_s: 1}
worker: {name: worker, reference_distance_m: 1}
robots:
  - {name: worker, model: tiago, start: [1, 3, 0]}
  - {name: jackal_1, model: jackal, start: [2, 3, 0]}
callers: [{name: caller_1}, {name: caller_2}]
""")
    loaded = Fixture.load(path)
    assert loaded.worker_xy == (1.0, 3.0)
    assert loaded.searchers == ("jackal_1",)
    assert loaded.caller_phases == {"call_1": seconds_ns(1), "call_2": seconds_ns(6)}


def test_resume_provenance_only_covers_effective_shortening() -> None:
    timeline = Timeline(fixture(), 1, 0)
    timeline.accept(Command("a", 1, "pause", "worker", 10, 30), 0)
    timeline.accept(Command("b", 1, "pause", "worker", 15, 15), 0)
    early = Command("early", 1, "resume", "worker", 20, pause_id="a")
    timeline.accept(early, 20)
    assert timeline.accept(early, 25) == (20, True)
    timeline.accept(Command("redundant", 1, "resume", "worker", 26, pause_id="a"), 26)
    assert timeline.active_pauses(25) == ["b"]
    assert timeline.active_pauses(30) == []
    assert timeline.effective_resumes(30) == ["early"]
    assert timeline.effective_resumes(40) == []
    timeline.accept(Command("expired", 1, "resume", "worker", 45, pause_id="a"), 45)
    assert timeline.effective_resumes(45) == []
