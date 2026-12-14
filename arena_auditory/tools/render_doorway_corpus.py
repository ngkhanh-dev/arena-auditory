#!/usr/bin/env python3
"""Render stationary microphone-array takes on existing Arena worlds."""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
from collections import Counter
from pathlib import Path

import attrs
import numpy as np
import shapely
import yaml
from arena_rclpy_mixins.params import configure
from arena_robots.audio import ArraySpec, load_array_spec, rms_from_dbfs, spl_to_dbfs, transform
from arena_simulation_setup.kg import Scene
from arena_simulation_setup.tree.assets.sound_catalog import AgentKind
from arena_simulation_setup.tree.assets.sound_level import active_rms
from arena_simulation_setup.tree.World import WorldView
from scipy.io import wavfile
from scipy.signal import resample_poly

from arena_auditory.materials import AcousticMaterialCatalog
from arena_auditory.params import Level3Group, PortalGroup, PropagationGroup, RirGroup, WorldGroup
from arena_auditory.propagation import BackendUnavailable, Emission, Listener, PropagationConfig, PropagationScene, Reception, RirCache
from arena_auditory.propagation.portal import PortalConfig
from arena_auditory.propagation.pyroom import PyroomBackend
from arena_auditory.propagation.pyroom_adapter import PyroomacousticsAdapter, RirConfig
from arena_auditory.render.core import impulse_shape, prepare_clip
from arena_auditory.rooms import AcousticPortalRoute, AcousticRoomSpecBuilder, AcousticWorldGraph, Point2D
from arena_auditory.shared import ListenerKind
from arena_auditory.world import AcousticScene, AcousticWorld, WorldConfig, _bresenham, compact_authored_world

NS_PER_S = 1_000_000_000
CALL_S = 2
PERIOD_S = 10
LEAD_S = 3
TAIL_S = 3
CALL_LEVEL_DB = 60.0
AMBIENT_LEVEL_DB = 25.0
CALL_HEIGHT_M = 1.5
MIN_DIRECTION_RAD = math.radians(20)
MIN_FOOTPRINT_CLEARANCE_M = 0.35
SURVEY_RESOLUTION_M = 0.10
SURVEY_RANGE_M = 5.0
MATERIALS = Path(__file__).resolve().parents[1] / "config" / "acoustic_materials.yaml"


@attrs.frozen
class ListenStop:
    listener_id: str
    door_id: str
    room_id: str
    xy: Point2D
    yaw_rad: float


@attrs.frozen
class ListenRoute:
    stop: ListenStop
    route: AcousticPortalRoute
    length_m: float

    @property
    def portal_ids(self) -> tuple[str, ...]:
        return tuple(portal.portal_id for portal in self.route.portals)

    @property
    def last_portal_xy(self) -> Point2D | None:
        return self.route.portals[-1].center_xy if self.route.portals else None


@attrs.frozen
class Placement:
    caller_xy: Point2D
    caller_room_id: str
    reference: ListenRoute
    alternate: ListenRoute | None = None

    @property
    def opening_count(self) -> int:
        return self.reference.route.hop_count

    @property
    def listeners(self) -> tuple[ListenRoute, ...]:
        return (self.reference,) if self.alternate is None else (self.reference, self.alternate)


@attrs.frozen
class Survey:
    occupancy: np.ndarray = attrs.field(eq=False)
    origin_xy: Point2D
    rooms: list[dict]
    doors: list[dict]
    frontiers: list[dict]


def propagation_config() -> PropagationConfig:
    return configure(
        PropagationConfig,
        PropagationGroup,
        Level3Group,
        rir=configure(RirConfig, RirGroup),
        portal=configure(PortalConfig, PortalGroup),
    )


def load_world(path: Path) -> AcousticWorld:
    """Load directly from a world directory in the authored map frame."""
    config = configure(WorldConfig, WorldGroup, PortalGroup)
    view = WorldView(path)
    authored = view.load()
    level, origin = compact_authored_world(view, authored)
    rooms = AcousticRoomSpecBuilder(config).from_world(level)
    graph = AcousticWorldGraph.from_world(level, rooms, config, authored.kg if authored.kg is not None else Scene())
    portals = tuple(attrs.evolve(portal, loss_db=config.opening_loss_db) for portal in graph.portals)
    return AcousticWorld(
        name=path.name,
        path=path,
        config=config,
        scene=AcousticScene.from_world(level, ceiling_height_m=config.ceiling_height_m),
        rooms=rooms,
        graph=attrs.evolve(graph, portals=portals),
        microphones=(),
        authored_origin=origin,
    )


def listen_stops(world: AcousticWorld) -> tuple[ListenStop, ...]:
    stops = []
    for portal in sorted(world.graph.portals, key=lambda item: item.portal_id):
        for room_id in (portal.zone_a, portal.zone_b):
            room = world.room(room_id)
            if room is None:
                continue
            polygon = shapely.Polygon(room.corners_xy)
            safe = polygon.buffer(-MIN_FOOTPRINT_CLEARANCE_M)
            if safe.is_empty:
                continue
            center = np.asarray(portal.center_xy)
            tangent = np.subtract(portal.end, portal.start)
            tangent = tangent / np.linalg.norm(tangent)
            normal = np.array([-tangent[1], tangent[0]])
            for depth in (1.05, -1.05, 0.75, -0.75):
                pose = center + depth * normal
                if safe.covers(shapely.Point(pose)):
                    xy = (float(pose[0]), float(pose[1]))
                    yaw = math.atan2(center[1] - xy[1], center[0] - xy[0])
                    stops.append(ListenStop(f"listener-{len(stops):03d}", portal.portal_id, room_id, xy, yaw))
                    break
    return tuple(stops)


def route_to_stop(world: AcousticWorld, xy: Point2D, room_id: str, stop: ListenStop, config: PortalConfig, speed_mps: float) -> ListenRoute | None:
    route = world.graph.find_portal_route(
        room_id,
        stop.room_id,
        source_xy=xy,
        listener_xy=stop.xy,
        max_hops=config.effective_max_hops,
        route_loss_db_per_m=config.route_loss_db_per_m,
        door_loss_db=config.door_loss_db,
        opening_loss_db=config.opening_loss_db,
        corner_reference_hz=config.corner_reference_hz,
        speed_of_sound_mps=speed_mps,
    )
    if route is None:
        return None
    points = (xy, *(portal.center_xy for portal in route.portals), stop.xy)
    return ListenRoute(stop, route, sum(math.dist(a, b) for a, b in zip(points[:-1], points[1:], strict=True)))


def angular_separation(xy: Point2D, listener: ListenRoute) -> float:
    portal = listener.last_portal_xy
    if portal is None:
        return 0.0
    x, y = listener.stop.xy
    turn = math.atan2(xy[1] - y, xy[0] - x) - math.atan2(portal[1] - y, portal[0] - x)
    return abs(math.atan2(math.sin(turn), math.cos(turn)))


def distinct_door_reference(reference: ListenRoute, routes: list[ListenRoute]) -> ListenRoute | None:
    """Find a different door without changing the nearest listener for this take."""
    return next((route for route in routes if route.stop.door_id != reference.stop.door_id and route.length_m > reference.length_m), None)


def select_placements(world: AcousticWorld, config: PortalConfig, speed_mps: float, seed: int, quota: int) -> tuple[list[Placement], list[dict]]:
    """Choose unique positions without looking at detector results."""
    rng = np.random.default_rng(seed)
    stops = listen_stops(world)
    candidates = []
    for room in world.rooms:
        safe = shapely.Polygon(room.corners_xy).buffer(-0.6)
        if safe.is_empty:
            continue
        x_min, y_min, x_max, y_max = safe.bounds
        for x in np.arange(x_min + 0.2, x_max, 0.8):
            for y in np.arange(y_min + 0.2, y_max, 0.8):
                if safe.covers(shapely.Point(x, y)):
                    candidates.append((room.zone_name, (float(x), float(y))))
    rng.shuffle(candidates)
    selected, audit, deferred = [], [], []
    counts = Counter()
    paired = Counter()
    for room_id, xy in candidates:
        row = {"world": world.name, "room": room_id, "x_m": xy[0], "y_m": xy[1], "status": "no_eligible_route", "openings": ""}
        audit.append(row)
        routes = sorted(
            (route for stop in stops if (route := route_to_stop(world, xy, room_id, stop, config, speed_mps)) is not None and route.length_m >= 1.5),
            key=lambda route: (route.length_m, route.stop.listener_id),
        )
        # Alternate references for a caller produce different candidate strata.
        # Place harder two-opening paired takes first, so they retain their quota.
        for openings in (2, 1):
            if paired[openings] >= quota // 2:
                continue
            for route in routes:
                if route.route.hop_count != openings or angular_separation(xy, route) <= MIN_DIRECTION_RAD:
                    continue
                alternate = distinct_door_reference(route, routes)
                if alternate is not None:
                    selected.append(Placement(xy, room_id, route, alternate))
                    paired[openings] += 1
                    counts[openings] += 1
                    row.update(status="selected_h1b", openings=openings)
                    break
            if row["status"] == "selected_h1b":
                break
        else:
            deferred.append((xy, room_id, routes, row))
    for xy, room_id, routes, row in deferred:
        eligible = {}
        for route in routes:
            openings = route.route.hop_count
            if openings == 0 or openings in (1, 2) and angular_separation(xy, route) > MIN_DIRECTION_RAD:
                eligible.setdefault(openings, route)
        for openings in (2, 1, 0):
            if openings in eligible and counts[openings] < quota:
                selected.append(Placement(xy, room_id, eligible[openings]))
                counts[openings] += 1
                row.update(status="selected", openings=openings)
                break
        else:
            if eligible:
                row.update(status="quota_filled", openings=",".join(map(str, sorted(eligible))))
    return selected, audit


def survey_world(world: AcousticWorld, listeners: tuple[ListenRoute, ...]) -> Survey:
    """Raycast from the listening stops and expose only observed cells and annotations."""
    polygons = [(room.zone_name, shapely.Polygon(room.corners_xy)) for room in world.rooms]
    x, y, end_x, end_y = shapely.union_all([polygon for _, polygon in polygons]).bounds
    res = SURVEY_RESOLUTION_M
    xx, yy = np.meshgrid(np.arange(x + res / 2, end_x, res), np.arange(y + res / 2, end_y, res))
    labels = np.full(xx.shape, -1, dtype=np.int16)
    for index, (_, polygon) in enumerate(polygons):
        labels[shapely.intersects_xy(polygon, xx, yy)] = index
    walls = shapely.union_all([wall.geometry.buffer(res * 0.65) for wall in world.scene.walls])
    blocked = shapely.intersects_xy(walls, xx, yy)
    for portal in world.graph.portals:
        opening = shapely.LineString([portal.start, portal.end]).buffer(res * 1.5)
        blocked[shapely.intersects_xy(opening, xx, yy)] = False
    solid = blocked | (labels < 0)
    observed = np.full(xx.shape, -1, dtype=np.int8)

    def cell(xy: Point2D) -> tuple[int, int]:
        return int(math.floor((xy[0] - x) / res)), int(math.floor((xy[1] - y) / res))

    for listener in listeners:
        sx, sy = cell(listener.stop.xy)
        for theta in np.linspace(-math.pi, math.pi, 360, endpoint=False):
            dx = round(SURVEY_RANGE_M * math.cos(theta) / res)
            dy = round(SURVEY_RANGE_M * math.sin(theta) / res)
            for col, row in _bresenham(sx, sy, sx + dx, sy + dy):
                if not (0 <= row < xx.shape[0] and 0 <= col < xx.shape[1]):
                    break
                observed[row, col] = 100 if solid[row, col] else 0
                if solid[row, col]:
                    break
    rooms = []
    for index, (name, _) in enumerate(polygons):
        cells = np.argwhere((observed == 0) & (labels == index))
        if len(cells):
            rooms.append({"room_id": name, "cells_rc": cells.tolist()})
    known = {room["room_id"] for room in rooms}
    doors = []
    for portal in world.graph.portals:
        col, row = cell(portal.center_xy)
        if 0 <= row < xx.shape[0] and 0 <= col < xx.shape[1] and observed[row, col] == 0:
            sides = [room for room in (portal.zone_a, portal.zone_b) if room in known]
            doors.append({"door_id": portal.portal_id, "center_xy_m": list(portal.center_xy), "observed_room_ids": sides})
    unknown = np.pad(observed < 0, 1, constant_values=True)
    adjacent_unknown = unknown[:-2, 1:-1] | unknown[2:, 1:-1] | unknown[1:-1, :-2] | unknown[1:-1, 2:]
    frontiers = []
    for index, (name, _) in enumerate(polygons):
        cells = np.argwhere((observed == 0) & adjacent_unknown & (labels == index))
        if len(cells):
            frontiers.append({"frontier_id": f"frontier-{index:03d}", "room_id": name, "cells_rc": cells.tolist()})
    return Survey(observed, (x, y), rooms, doors, frontiers)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_call(path: Path, rate: int) -> tuple[np.ndarray, float]:
    source_rate, samples = wavfile.read(path)
    audio = samples.astype(np.float32)
    if np.issubdtype(samples.dtype, np.integer):
        info = np.iinfo(samples.dtype)
        scale = (info.max - info.min + 1) // 2
        if info.min == 0:
            audio -= scale
        audio /= scale
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    divisor = math.gcd(source_rate, rate)
    mono = resample_poly(audio, rate // divisor, source_rate // divisor)[: CALL_S * rate]
    mono = np.pad(mono, (0, CALL_S * rate - len(mono)))
    level = active_rms(mono, rate)
    if level <= 0 or not math.isfinite(level):
        raise ValueError(f"{path}: call clip must contain finite, non-silent audio")
    return mono, level


def render_recording(
    backend: PyroomBackend,
    world: AcousticWorld,
    array: ArraySpec,
    caller_xy: Point2D,
    listener: ListenRoute,
    mono: np.ndarray,
    active_level: float,
    call_level_db: float,
    playbacks: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[Reception]]:
    stop = listener.stop
    emission = Emission("caller", AgentKind.PEDESTRIAN, "caller", (*caller_xy, CALL_HEIGHT_M), call_level_db)
    mics = transform(array.mics, position_m=(*stop.xy, 0.0), yaw_rad=stop.yaw_rad)
    receivers = tuple(Listener(f"{stop.listener_id}/{mic.name}", ListenerKind.MICROPHONE, stop.listener_id, position) for mic, position in zip(array.mics, mics, strict=True))
    rate = array.sample_rate_hz
    duration = LEAD_S + (playbacks - 1) * PERIOD_S + CALL_S + TAIL_S
    noise_gain = rms_from_dbfs(spl_to_dbfs(AMBIENT_LEVEL_DB, array.sensitivity_dbfs_at_94_dbspl))
    recording = rng.standard_normal((duration * rate, len(mics)), dtype=np.float32) * noise_gain
    receptions = []
    for i, receiver in enumerate(receivers):
        try:
            result = backend.propagate(emission, receiver, PropagationScene(world=world))
        except BackendUnavailable as exc:
            raise ValueError(f"{world.name}/{receiver.id}: {exc.reason}: {exc.detail}") from exc
        if result.portal_ids != listener.portal_ids or result.impulse is None:
            raise ValueError(f"{world.name}/{stop.listener_id}/{receiver.id}: planned portals {listener.portal_ids}, rendered {result.portal_ids}")
        impulse = result.impulse
        rendered = impulse_shape(impulse.samples, impulse.sample_rate_hz, impulse.lead_samples, rate)
        delay, arrival = prepare_clip(mono, result.received_level_db, array.sensitivity_dbfs_at_94_dbspl, result.direct_delay_s * rate, level_rms=active_level, impulse=rendered)
        for index in range(playbacks):
            start = (LEAD_S + index * PERIOD_S) * rate + delay
            recording[start : start + len(arrival), i] += arrival
        receptions.append(result)
    if not np.all(np.isfinite(recording)) or np.max(np.abs(recording)) >= 1.0:
        raise ValueError(f"{world.name}/{stop.listener_id}: render contains non-finite or clipped audio")
    return recording, receptions


def enough_coverage(places: list[Placement], quota: int) -> bool:
    totals = Counter(place.opening_count for place in places)
    paired = Counter(place.opening_count for place in places if place.alternate is not None)
    return all(totals[n] == quota for n in range(3)) and all(paired[n] == quota // 2 for n in (1, 2))


def export_split(
    output: Path,
    split: str,
    groups: list[tuple[AcousticWorld, list[Placement]]],
    backend: PyroomBackend,
    array: ArraySpec,
    mono: np.ndarray,
    level_rms: float,
    playbacks: int,
    seed: int,
    provenance: dict,
) -> dict:
    root = output / split
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=({"corpus": 0, "calibration": 1, "tuning": 2}[split],)))
    rows, rendered_routes = [], []
    max_delay = 0.0
    for world, places in groups:
        print(f"{split}: rendering {len(places)} placements in {world.name}", flush=True)
        surveys = {}
        for index, placement in enumerate(places):
            place_id = f"{world.name}-{placement.opening_count}-{index:03d}"
            levels = (30.0, 40.0, 50.0, 60.0, 70.0) if split == "calibration" else (CALL_LEVEL_DB,)
            listener_key = tuple(route.stop.listener_id for route in placement.listeners)
            if listener_key not in surveys:
                survey = survey_world(world, placement.listeners)
                name = f"{world.name}-{'-'.join(listener_key)}.npz"
                (root / "snapshots").mkdir(exist_ok=True)
                np.savez_compressed(root / "snapshots" / name, occupancy=survey.occupancy, origin_x=survey.origin_xy[0], origin_y=survey.origin_xy[1], resolution_m=SURVEY_RESOLUTION_M, frame_id="map")
                surveys[listener_key] = {
                    "snapshot_id": name.removesuffix(".npz"),
                    "stamp_ns": 0,
                    "frame_id": "map",
                    "occupancy": f"snapshots/{name}",
                    "origin_m": list(survey.origin_xy),
                    "resolution_m": SURVEY_RESOLUTION_M,
                    "rooms": survey.rooms,
                    "doors": survey.doors,
                    "frontiers": survey.frontiers,
                }
            for level in levels:
                take_id = f"{place_id}-{int(level)}db" if split == "calibration" else place_id
                target = root / "audio" / take_id
                target.mkdir(parents=True, exist_ok=True)
                recordings, labels = [], {}
                for listener in placement.listeners:
                    stop = listener.stop
                    audio, receptions = render_recording(backend, world, array, placement.caller_xy, listener, mono, level_rms, level, playbacks, rng)
                    wav = target / f"{stop.listener_id}.wav"
                    wavfile.write(wav, array.sample_rate_hz, audio)
                    max_delay = max(max_delay, *(item.direct_delay_s for item in receptions))
                    recordings.append(
                        {
                            "listener_id": stop.listener_id,
                            "door_id": stop.door_id,
                            "wav": str(wav.relative_to(root)),
                            "sha256": sha256(wav),
                            "provenance": f"pyroomacoustics:{world.name}",
                            "frame_id": "map",
                            "x_m": stop.xy[0],
                            "y_m": stop.xy[1],
                            "yaw_rad": stop.yaw_rad,
                            "channel_order": list(range(len(array.mics))),
                            "mics_m": [list(mic.position_m) for mic in array.mics],
                            "clock": {"local_start_ns": 0, "global_start_ns": 0, "scale": 1.0},
                        }
                    )
                    labels[stop.listener_id] = {"portal_ids": list(listener.portal_ids), "last_portal_xy_m": None if listener.last_portal_xy is None else list(listener.last_portal_xy)}
                    for reception in receptions:
                        rendered_routes.append(
                            {
                                "place_id": take_id,
                                "listener_id": stop.listener_id,
                                "mic_id": reception.listener.id,
                                "source_room": reception.source_zone,
                                "listener_room": reception.listener_zone,
                                "portal_ids": "|".join(reception.portal_ids),
                                "direct_delay_s": reception.direct_delay_s,
                                "received_level_db": reception.received_level_db,
                                "backend": reception.backend,
                                "route_loss_db": reception.route_loss_db,
                            }
                        )
                rows.append(
                    {
                        "building_id": world.name,
                        "place_id": take_id,
                        "opening_count": placement.opening_count,
                        "reference_listener_id": placement.reference.stop.listener_id,
                        "include_h1b": placement.alternate is not None,
                        "recordings": recordings,
                        "snapshots": [surveys[listener_key]],
                        "portal_routes": labels,
                        "call_level_db_at_1m": level,
                        "playbacks": [{"call_id": f"call-{p + 1:02d}", "stamp_ns": (LEAD_S + p * PERIOD_S) * NS_PER_S, "duration_ns": CALL_S * NS_PER_S, "caller_xy_m": list(placement.caller_xy), "room_id": placement.caller_room_id} for p in range(playbacks)],
                    }
                )
    manifest = {
        "schema_version": 1,
        "corpus_id": f"doorway-{split}",
        "frame_id": "map",
        "seed": seed,
        "parameters_version": "doorway-render-v1",
        "calibration": None,
        "sync_tolerance_ns": 0,
        "max_propagation_ns": math.ceil(max_delay * NS_PER_S),
        "provenance": provenance,
        "places": rows,
    }
    manifest_path = root / "manifest.yaml"
    manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    (root / "manifest.sha256").write_text(f"{sha256(manifest_path)}  manifest.yaml\n", encoding="utf-8")
    write_csv(root / "rendered_routes.csv", rendered_routes)
    return manifest


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_corpus(args: argparse.Namespace) -> int:
    if args.seed < 0 or not 1 <= args.playbacks <= 60 or args.places_per_group < 2 or args.places_per_group % 2:
        raise ValueError("seed must be non-negative, playbacks must be 1–60 and places-per-group must be a positive even integer")
    args.output.mkdir(parents=True, exist_ok=False)
    materials = AcousticMaterialCatalog(args.materials)
    config = propagation_config()
    speed = PyroomacousticsAdapter(materials, config.rir).speed_of_sound_mps
    groups = {"corpus": [], "calibration": [], "tuning": []}
    audit, coverage = [], []
    for path in sorted(args.worlds.iterdir()):
        if not (path / "world.yaml").is_file():
            continue
        world = load_world(path)
        if len(world.rooms) < 5:
            coverage.append({"world": world.name, "split": "", "zero": 0, "one": 0, "two": 0, "paired_one": 0, "paired_two": 0, "status": "fewer_than_five_rooms"})
            continue
        split = "corpus" if len(groups["corpus"]) < 3 else "calibration" if not groups["calibration"] else "tuning"
        quota = args.places_per_group if split == "corpus" else 2
        placements, candidates = select_placements(world, config.portal, speed, args.seed, quota)
        counts = Counter(place.opening_count for place in placements)
        paired = Counter(place.opening_count for place in placements if place.alternate)
        enough = enough_coverage(placements, quota)
        coverage.append(
            {
                "world": world.name,
                "split": split if enough else "",
                "zero": counts[0],
                "one": counts[1],
                "two": counts[2],
                "paired_one": paired[1],
                "paired_two": paired[2],
                "status": "selected" if enough else "insufficient_geometry",
            }
        )
        audit.extend(candidates)
        if enough:
            groups[split].append((world, placements))
        if groups["tuning"]:
            break
    write_csv(args.output / "geometry_coverage.csv", coverage)
    write_csv(args.output / "placement_audit.csv", audit)
    if len(groups["corpus"]) != 3 or not groups["calibration"] or not groups["tuning"]:
        raise ValueError(f"insufficient geometric coverage; see {args.output / 'geometry_coverage.csv'}")
    if args.geometry_only:
        return 0
    array = load_array_spec(args.array)
    if array.channels != 4 or array.sample_rate_hz != 16_000:
        raise ValueError("expected a four-channel 16 kHz array spec")
    mono, level_rms = load_call(args.call, array.sample_rate_hz)
    provenance = {
        "call_file": args.call.name,
        "call_sha256": sha256(args.call),
        "array": array.name,
        "seed": args.seed,
        "propagation_config_digest": config.rir_digest,
        "ambient_level_db": AMBIENT_LEVEL_DB,
        "call_seconds": CALL_S,
        "silence_seconds": PERIOD_S - CALL_S,
        "sensitivity_dbfs_at_94_dbspl": array.sensitivity_dbfs_at_94_dbspl,
    }
    backend = PyroomBackend(config, materials, RirCache(512))
    for split, worlds in groups.items():
        export_split(args.output, split, worlds, backend, array, mono, level_rms, args.playbacks, args.seed, provenance)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", type=Path, required=True, help="directory of existing Arena worlds")
    parser.add_argument("--output", type=Path, required=True, help="new corpus output directory")
    parser.add_argument("--call", type=Path, required=True, help="source WAV; the first two seconds are used")
    parser.add_argument("--materials", type=Path, default=MATERIALS)
    parser.add_argument("--array", default="four_mic")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--playbacks", type=int, default=10)
    parser.add_argument("--places-per-group", type=int, default=16, help="reduce for a smoke run")
    parser.add_argument("--geometry-only", action="store_true", help="write placement and coverage reports without rendering")
    try:
        return build_corpus(parser.parse_args())
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
