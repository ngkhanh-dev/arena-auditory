from __future__ import annotations

import argparse
import csv

import attrs
import numpy as np
import pytest
import yaml
from arena_robots.audio import ArraySpec
from scipy.io import wavfile
from tools import render_doorway_corpus as corpus


@pytest.fixture
def corridor(tmp_path):
    """Five rooms with an off-centre opening at each partition."""
    path = tmp_path / "worlds" / "corridor"
    path.mkdir(parents=True)
    zones = [{"name": f"room-{i}", "polygon": [[4 * i, 0], [4 * (i + 1), 0], [4 * (i + 1), 5], [4 * i, 5]]} for i in range(5)]
    walls = [{"path": [[x, 0], [x, 5]]} for x in range(4, 20, 4)]
    doors = [{"name": f"door-{i}", "span": [[4 * i, 0.65], [4 * i, 1.65]]} for i in range(1, 5)]
    world_data = {"format": "arena-world/2", "levels": [{"id": "0", "zones": zones, "walls": walls, "doors": doors}]}
    (path / "world.yaml").write_text(yaml.safe_dump(world_data), encoding="utf-8")
    return corpus.load_world(path)


def test_routes_are_ordered_from_the_caller_and_reference_the_final_opening(corridor):
    config = corpus.propagation_config().portal
    stops = corpus.listen_stops(corridor)
    reference = next(stop for stop in stops if stop.room_id == "room-2" and stop.xy[0] < 10)
    routes = [corpus.route_to_stop(corridor, (x, 3.25), f"room-{i}", reference, config, 343.0) for i, x in enumerate([2.0, 6.0, 10.0])]
    first, second = sorted(corridor.graph.portals, key=lambda portal: portal.center_xy[0])[:2]
    assert [route.portal_ids for route in routes] == [(first.portal_id, second.portal_id), (second.portal_id,), ()]
    assert routes[0].last_portal_xy == second.center_xy
    assert routes[2].last_portal_xy is None
    assert routes[2].length_m < routes[1].length_m < routes[0].length_m
    assert routes[1].stop.xy[0] > second.center_xy[0]
    assert abs(corpus.angular_separation((6.0, 3.25), routes[1])) > corpus.MIN_DIRECTION_RAD
    assert all(portal.loss_db == corridor.config.opening_loss_db for portal in corridor.graph.portals)


def test_pair_requires_a_different_door_and_preserves_the_nearest_reference(corridor):
    config = corpus.propagation_config().portal
    stops = corpus.listen_stops(corridor)
    reference = corpus.route_to_stop(corridor, (6.0, 3.25), "room-1", stops[0], config, 343.0)
    same_door = attrs.evolve(reference, length_m=reference.length_m + 1)
    different_door = attrs.evolve(same_door, stop=attrs.evolve(reference.stop, door_id="different"))
    nearer = attrs.evolve(different_door, length_m=reference.length_m - 1)
    assert corpus.distinct_door_reference(reference, [same_door, nearer]) is None
    assert corpus.distinct_door_reference(reference, [same_door, nearer, different_door]) == different_door


def test_seeded_selection_meets_all_quotas_and_assigns_unique_positions(corridor):
    args = (corridor, corpus.propagation_config().portal, 343.0, 2046, 4)
    selected, audit = corpus.select_placements(*args)
    assert (selected, audit) == corpus.select_placements(*args)
    assert corpus.enough_coverage(selected, quota=4)
    assert len({place.caller_xy for place in selected}) == 12
    for place in selected:
        if place.opening_count:
            assert corpus.angular_separation(place.caller_xy, place.reference) > corpus.MIN_DIRECTION_RAD
        if place.alternate:
            assert place.alternate.stop.door_id != place.reference.stop.door_id
            assert place.reference.length_m < place.alternate.length_m
    assert {row["status"] for row in audit} >= {"selected", "selected_h1b", "quota_filled"}


def test_survey_does_not_publish_unobserved_rooms_or_cell_coordinates(corridor):
    places, _ = corpus.select_placements(corridor, corpus.propagation_config().portal, 343.0, 2046, 4)
    place = next(place for place in places if place.opening_count == 0)
    survey = corpus.survey_world(corridor, place.listeners)
    assert sorted(np.unique(survey.occupancy)) == [-1, 0, 100]
    assert 0 < len(survey.rooms) < len(corridor.rooms)
    assert all(survey.occupancy[r, c] == 0 for room in survey.rooms for r, c in room["cells_rc"])
    assert all(survey.occupancy[r, c] == 0 for frontier in survey.frontiers for r, c in frontier["cells_rc"])
    assert set().union(*(door["observed_room_ids"] for door in survey.doors)) <= {room["room_id"] for room in survey.rooms}


def test_incomplete_geometry_writes_audit_without_starting_renderer(tmp_path, corridor, monkeypatch):
    def fail_if_called(*args, **kwargs):
        pytest.fail("rendering cannot start with missing world quotas")

    monkeypatch.setattr(corpus, "export_split", fail_if_called)
    output = tmp_path / "incomplete"
    args = argparse.Namespace(
        worlds=corridor.path.parent,
        output=output,
        materials=corpus.MATERIALS,
        seed=2046,
        playbacks=1,
        places_per_group=2,
        geometry_only=False,
    )
    with pytest.raises(ValueError, match="insufficient geometric coverage"):
        corpus.build_corpus(args)
    with (output / "geometry_coverage.csv").open() as stream:
        assert next(csv.DictReader(stream))["world"] == "corridor"
    assert (output / "placement_audit.csv").is_file()
    assert not (output / "corpus").exists()


def test_pyroom_corpus_exports_native_array_channels_and_rendered_routes(tmp_path, corridor):
    pytest.importorskip("pyroomacoustics")
    config = corpus.propagation_config()
    materials = corpus.AcousticMaterialCatalog(corpus.MATERIALS)
    speed = corpus.PyroomacousticsAdapter(materials, config.rir).speed_of_sound_mps
    backend = corpus.PyroomBackend(config, materials, corpus.RirCache(32))
    places, _ = corpus.select_placements(corridor, config.portal, speed, 2046, 4)
    picked = [next(place for place in places if place.opening_count == n) for n in range(3)]
    array = ArraySpec.from_dict(
        {
            "name": "four_mic",
            "sample_rate_hz": 16000,
            "block_size": 320,
            "sensitivity_dbfs_at_94_dbspl": -26.0,
            "rectangular": {"length_m": 0.42, "width_m": 0.31, "height_m": 0.22, "corner_inset_m": 0.02},
        }
    )
    t = np.arange(32000) / 16000
    mono = np.sin(2 * np.pi * 430 * t).astype(np.float32)
    manifests = [corpus.export_split(tmp_path / name, "corpus", [(corridor, picked)], backend, array, mono, 0.707, 1, 2046, {}) for name in ("first", "second")]
    assert manifests[0] == manifests[1]
    root = tmp_path / "first" / "corpus"
    assert (root / "manifest.sha256").read_text().split()[0] == corpus.sha256(root / "manifest.yaml")
    with (root / "rendered_routes.csv").open() as stream:
        rendered = list(csv.DictReader(stream))
    for n, place in enumerate(manifests[0]["places"]):
        assert place["opening_count"] == n
        for recording in place["recordings"]:
            wav = root / recording["wav"]
            rate, audio = wavfile.read(wav)
            expected = place["portal_routes"][recording["listener_id"]]["portal_ids"]
            per_mic = [row for row in rendered if row["place_id"] == place["place_id"] and row["listener_id"] == recording["listener_id"]]
            assert len(per_mic) == 4 and all(row["portal_ids"] == "|".join(expected) for row in per_mic)
            assert rate == 16000 and audio.shape == (8 * rate, 4)
            assert recording["channel_order"] == [0, 1, 2, 3]
            assert recording["mics_m"] == [list(mic.position_m) for mic in array.mics]
            assert recording["sha256"] == corpus.sha256(wav)
            assert np.abs(audio).max() < 1
