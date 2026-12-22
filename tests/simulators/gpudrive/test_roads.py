from collections import defaultdict
import copy
import math
from types import SimpleNamespace
import warnings

import numpy as np
import pytest

try:
    import madrona_gpudrive
except ModuleNotFoundError:
    pytest.skip("GPUDrive package not installed", allow_module_level=True)

import shapely
import torch

from scenic.core.regions import PolygonalRegion, PolylineRegion, nowhere
from scenic.domains.driving.roads import Network, PedestrianCrossing
from scenic.simulators.gpudrive.roads import (
    MAX_SEGMENT_LENGTH,
    nearestRoads,
    roadsFromNetwork,
    roadShapes,
)
from scenic.simulators.gpudrive.worlds import (
    MAX_AGENTS,
    MAX_ROAD_POINTS,
    MAX_ROAD_SEGMENTS,
    MAX_ROADS,
    AgentSpec,
    AgentType,
    GPUDriveWorlds,
    RoadSpec,
    RoadType,
    SceneSpec,
)

LENGTH, WIDTH = 4.5, 2.0
TYPES = {
    RoadType.ROAD_EDGE: madrona_gpudrive.EntityType.RoadEdge,
    RoadType.ROAD_LINE: madrona_gpudrive.EntityType.RoadLine,
    RoadType.LANE: madrona_gpudrive.EntityType.RoadLane,
    RoadType.CROSSWALK: madrona_gpudrive.EntityType.CrossWalk,
}


@pytest.fixture(scope="module", params=("Town01", "Town05", "Town10HD"))
def network(request, getAssetPath):
    return Network.fromFile(getAssetPath(f"maps/CARLA/{request.param}.xodr"))


@pytest.fixture(scope="module")
def town01(getAssetPath):
    return Network.fromFile(getAssetPath("maps/CARLA/Town01.xodr"))


def simpleNetwork(drivable, lanes=()):
    """The parts of a `Network` that get converted."""
    return SimpleNamespace(
        drivableRegion=PolygonalRegion(polygon=drivable),
        shoulderRegion=nowhere,
        roads=(),
        lanes=lanes,
        crossings=(),
    )


def load(roads, agents=1):
    worlds = GPUDriveWorlds()
    cars = [
        AgentSpec(i, AgentType.VEHICLE, (0, 0), 0, (0, 0), LENGTH, WIDTH, 1.5)
        for i in range(agents)
    ]
    worlds.load([SceneSpec(cars, roads)])
    return worlds


def readRoads(worlds, type):
    """Read the roads of one type from GPUDrive, as a list of shapes."""
    entries = worlds._sim.map_observation_tensor().to_torch()[0].double()
    entries = entries[entries[:, 6] == int(TYPES[type])]
    entries[:, :2] += worlds._centers[0]
    roads = defaultdict(list)
    for x, y, length, width, _, yaw, _, id, _ in entries.tolist():
        if type is RoadType.CROSSWALK:
            roads[id] = box(x, y, yaw, 2 * length, 2 * width)
        else:
            dx, dy = length * math.cos(yaw), length * math.sin(yaw)
            if not roads[id]:
                roads[id].append((x - dx, y - dy))
            # Segments must follow on each other.
            assert math.dist(roads[id][-1], (x - dx, y - dy)) < 1e-3
            roads[id].append((x + dx, y + dy))
    if type is RoadType.CROSSWALK:
        return list(roads.values())
    return [shapely.LineString(points) for points in roads.values()]


def box(x, y, yaw, length=LENGTH, width=WIDTH):
    c, s = math.cos(yaw), math.sin(yaw)
    corners = [(1, 1), (1, -1), (-1, -1), (-1, 1)]
    corners = [(a * length / 2, b * width / 2) for a, b in corners]
    return shapely.Polygon([(x + c * a - s * b, y + s * a + c * b) for a, b in corners])


def posesAlong(polyline, spacing=3):
    """Positions and directions along a `PolylineRegion`, including both ends."""
    line = polyline.lineString
    count = math.ceil(line.length / spacing)
    for i in range(count + 1):
        distance = line.length * i / count
        a = line.interpolate(max(distance - 0.05, 0))
        b = line.interpolate(min(distance + 0.05, line.length))
        point = line.interpolate(distance)
        yield point.x, point.y, math.atan2(b.y - a.y, b.x - a.x)


def hitRoads(worlds, poses):
    """Put a car in each of the poses, and get whether it is flagged."""
    hits = []
    for start in range(0, len(poses), MAX_AGENTS):
        batch = torch.tensor(poses[start : start + MAX_AGENTS]).double()
        rows = torch.zeros(1, MAX_AGENTS, 3, dtype=torch.double)
        rows[0, : len(batch)] = batch
        mask = torch.ones(1, MAX_AGENTS, dtype=torch.bool)
        worlds.override(mask, rows[..., :2], rows[..., 2], torch.zeros(1, MAX_AGENTS, 2))
        worlds.step()
        hits += worlds.state().hit_road[0, : len(batch)].tolist()
    return torch.tensor(hits)


def test_roads_in_gpudrive(network):
    roads = roadsFromNetwork(network)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        selected = nearestRoads(roads, roadShapes(roads), [(0, 0)])
        assert len(selected) == len(roads)  # these maps fit whole
    worlds = load(roads)
    segments = sum(len(road.points) - 1 for road in roads)
    assert worlds._sim.shape_tensor().to_torch()[0, 1] == segments

    def assertSame(shapes, polylines):
        assert len(shapes) == len(polylines)
        for shape, polyline in zip(shapes, polylines):
            assert shape.hausdorff_distance(polyline.lineString) < 0.06

    assertSame(
        readRoads(worlds, RoadType.LANE), [lane.centerline for lane in network.lanes]
    )
    lanes = [lane for road in network.roads for lane in road.lanes]
    assertSame(readRoads(worlds, RoadType.ROAD_LINE), [lane.leftEdge for lane in lanes])
    for road in roads:
        lengths = [math.dist(a, b) for a, b in zip(road.points, road.points[1:])]
        assert max(lengths) < MAX_SEGMENT_LENGTH + 1e-6

    # The area enclosed by the road edges is the drivable one, up to narrow gaps.
    edges = readRoads(worlds, RoadType.ROAD_EDGE)
    assert all(math.dist(edge.coords[0], edge.coords[-1]) < 1e-3 for edge in edges)
    areas = [shapely.Polygon(edge.coords[:-1]) for edge in edges]
    areas.sort(key=lambda polygon: polygon.area)
    enclosed = areas.pop().difference(shapely.union_all(areas))
    drivable = network.drivableRegion.union(network.shoulderRegion).polygons
    assert enclosed.buffer(0.06).covers(drivable)
    assert drivable.buffer(0.6).covers(enclosed)
    assert enclosed.difference(drivable.buffer(0.06)).area < 10


def test_hits(network):
    worlds = load(roadsFromNetwork(network), MAX_AGENTS)

    # Cars in the middle of any lane aren't flagged.
    poses = [pose for lane in network.lanes for pose in posesAlong(lane.centerline)]
    assert len(poses) > 2000
    hits = hitRoads(worlds, poses)
    assert not hits.any(), [pose for pose, hit in zip(poses, hits) if hit][:5]

    # Put cars at the sides of all lanes, along and across them. GPUDrive's cars have
    # 70% of their size, so only those well inside or outside have a certain result.
    drivable = network.drivableRegion.union(network.shoulderRegion).polygons
    near = drivable.buffer(1.2)
    shapely.prepare(near)
    inside, across = [], []
    for lane in network.lanes:
        for side in (lane.leftEdge, lane.rightEdge):
            for x, y, yaw in posesAlong(side, 5):
                for pose in ((x, y, yaw), (x, y, yaw + math.pi / 2)):
                    if box(*pose).difference(drivable).area < 0.2:
                        inside.append(pose)
                    elif not near.covers(box(*pose, 0.7 * LENGTH, 0.7 * WIDTH)):
                        across.append(pose)
    assert len(inside) > 100 and len(across) > 100
    hits = hitRoads(worlds, inside)
    assert not hits.any(), [pose for pose, hit in zip(inside, hits) if hit][:5]
    hits = hitRoads(worlds, across)
    assert hits.all(), [pose for pose, hit in zip(across, hits) if not hit][:5]


def test_crosswalks(town01):
    # Scenic doesn't read crossings from maps yet, so make one, which isn't a rectangle.
    corners = [(100, 50), (112, 55), (111, 58), (99, 53.5)]
    middle = PolylineRegion([(99.5, 51.75), (111.5, 56.5)])
    crossing = PedestrianCrossing(
        id="crossing",
        polygon=shapely.Polygon(corners),
        centerline=middle,
        leftEdge=PolylineRegion([corners[3], corners[2]]),
        rightEdge=PolylineRegion([corners[0], corners[1]]),
        parent=town01.roads[0],
        startSidewalk=None,
        endSidewalk=None,
    )
    network = copy.copy(town01)
    network.crossings = (crossing,)
    roads = roadsFromNetwork(network)
    crosswalks = readRoads(load(roads), RoadType.CROSSWALK)
    assert len(crosswalks) == 1
    polygon = shapely.Polygon(corners)
    assert crosswalks[0].buffer(0.01).covers(polygon)
    assert crosswalks[0].area < 1.2 * polygon.area


def test_narrow_gaps():
    def edges(*polygons):
        roads = roadsFromNetwork(simpleNetwork(shapely.MultiPolygon(polygons)))
        assert all(road.type is RoadType.ROAD_EDGE for road in roads)
        return len(roads)

    left = shapely.box(0, 0, 10, 20)
    assert edges(left, shapely.box(10.9, 0, 20, 20)) == 1
    assert edges(left, shapely.box(11.1, 0, 20, 20)) == 2


def test_long_polylines():
    count = 2 * MAX_ROAD_POINTS + 100
    points = [(i, i % 2) for i in range(count)]
    lane = SimpleNamespace(centerline=PolylineRegion(points))
    network = simpleNetwork(shapely.box(0, 0, count, 1), [lane])
    roads = [road for road in roadsFromNetwork(network) if road.type is RoadType.LANE]
    assert [len(road.points) for road in roads] == [MAX_ROAD_POINTS] * 2 + [102]
    read = shapely.line_merge(
        shapely.union_all(readRoads(load(roads), RoadType.LANE), grid_size=0.1)
    )
    assert read.equals(shapely.LineString(points))


def test_long_segments():
    length = MAX_SEGMENT_LENGTH * (MAX_ROAD_POINTS + 100)
    lane = SimpleNamespace(centerline=PolylineRegion([(0, 0), (length, 0)]))
    network = simpleNetwork(shapely.box(0, 0, length, 1), [lane])
    roads = [road for road in roadsFromNetwork(network) if road.type is RoadType.LANE]
    assert [len(road.points) for road in roads] == [MAX_ROAD_POINTS, 102]
    points = np.array(roads[0].points + roads[1].points[1:])
    assert np.diff(points, axis=0) == pytest.approx(
        np.tile((MAX_SEGMENT_LENGTH, 0), (len(points) - 1, 1))
    )


def line(y, points=2):
    return RoadSpec(RoadType.LANE, [(10 * i, y) for i in range(points)])


@pytest.mark.parametrize(
    "roads, count, reach",
    (
        ([line(y) for y in range(1200)], MAX_ROADS, MAX_ROADS),
        ([line(20 * y, 1001) for y in range(15)], MAX_ROAD_SEGMENTS // 1000, 200),
    ),
)
def test_too_many_roads(roads, count, reach):
    with pytest.warns(UserWarning, match=rf"{count} of {len(roads)} .* {reach}\.0 m"):
        shuffled = roads[::-1]
        selected = nearestRoads(shuffled, roadShapes(shuffled), [(0, 0), (5, -300)])
    assert selected == roads[:count]
    assert len(readRoads(load(selected), RoadType.LANE)) == count


def test_nearest_to_any_object():
    roads = [line(y) for y in range(1200)]
    with pytest.warns(UserWarning):
        selected = nearestRoads(roads, roadShapes(roads), [(0, 0), (0, 1199)])
    ys = {road.points[0][1] for road in selected}
    assert ys == {*range(MAX_ROADS // 2), *range(1200 - MAX_ROADS // 2, 1200)}
