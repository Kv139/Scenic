"""Static spatial caching for co-simulation bubble updates."""

import math
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from shapely.geometry import MultiPolygon, box

from scenic.core.regions import PolylineRegion
from scenic.domains.driving.roads import Network, NetworkElement, Road


def make_road(uid, bounds=(0, 0, 1, 1)):
    x0, y0, x1, y1 = bounds
    return Road(
        uid=uid,
        id=uid,
        polygon=box(*bounds),
        centerline=PolylineRegion(points=[((x0 + x1) / 2, y0), ((x0 + x1) / 2, y1)]),
        leftEdge=PolylineRegion(points=[(x0, y0), (x0, y1)]),
        rightEdge=PolylineRegion(points=[(x1, y0), (x1, y1)]),
        lanes=(),
        forwardLanes=None,
        backwardLanes=None,
        sections=(),
        signals=(),
    )


def make_network(roads, connecting=(), extra=()):
    # Deliberately place other network element types before the road R-tree indices.
    return Network(
        elements={element.uid: element for element in (*extra, *roads, *connecting)},
        roads=tuple(roads),
        connectingRoads=tuple(connecting),
        laneGroups=(),
        lanes=(),
        intersections=(),
        crossings=(),
        sidewalks=(),
        shoulders=(),
    )


def test_mixed_tree_exact_distance_false_positive_connector_and_order():
    anchor = make_road("anchor")
    boundary = make_road("boundary", (3, 0, 4, 1))
    diagonal = make_road("diagonal", (2.9, 2.9, 4, 4))
    connector = make_road("connector", (-1, 0, 0, 1))
    outsider = make_road("not-in-allRoads")
    lane = NetworkElement(uid="lane", polygon=box(0, 0, 1, 1))
    network = make_network((boundary, diagonal, anchor), (connector,), (lane, outsider))
    real_tree = network._rtree
    # R-tree hits may arrive in any order, with numpy indices and duplicates.
    network._rtree = SimpleNamespace(
        query=lambda region: np.concatenate(
            (real_tree.query(region)[::-1], real_tree.query(region))
        )
    )
    entry = network.getBubbleMap(anchor, 2)
    assert entry == (boundary, anchor, connector)
    assert isinstance(entry, tuple)
    assert network.getBubbleMap(anchor, 0) == (anchor, connector)


def test_distance_is_to_whole_anchor_polygon_not_its_center():
    anchor = make_road("long", (0, 0, 1000, 1))
    neighbor = make_road("near-end", (1001, 0, 1002, 1))
    network = make_network((anchor, neighbor))
    assert network.getBubbleMap(anchor, 1) == (anchor, neighbor)


@pytest.mark.parametrize("distance", [-1, math.inf, -math.inf, math.nan])
def test_invalid_distances(distance):
    road = make_road("anchor")
    network = make_network((road,))
    with pytest.raises(ValueError, match="finite and nonnegative"):
        network.getBubbleMap(road, distance)


def test_warm_lookup_does_not_scan_network_or_query_tree():
    road = make_road("anchor")
    network = make_network((road,))
    tree = Mock(wraps=network._rtree)
    network._rtree = tree
    entry = network.getBubbleMap(road, 10)
    network.allRoads = None  # A scan would now fail.
    for _ in range(10):
        assert network.getBubbleMap(road, 10) is entry
    assert tree.query.call_count == 1
    assert network.getBubbleMap(road, 20) is not entry
    assert tree.query.call_count == 2


def test_cache_is_per_network_and_lru_bounded():
    road = make_road("anchor")
    network = make_network((road,))
    other_road = make_road("anchor")
    other = make_network((other_road,))
    assert network.bubbleMaps is not other.bubbleMaps
    first = network.getBubbleMap(road, 0)
    assert other.getBubbleMap(other_road, 0) is not first
    with pytest.raises(ValueError, match="this network"):
        other.getBubbleMap(road, 0)
    for radius in range(1, network._bubbleMapLimit):
        network.getBubbleMap(road, radius)
    assert network.getBubbleMap(road, 0) is first
    network.getBubbleMap(road, network._bubbleMapLimit)
    assert len(network.bubbleMaps) == network._bubbleMapLimit
    assert (road.uid, 0) in network.bubbleMaps
    assert (road.uid, 1) not in network.bubbleMaps


def test_empty_anchor_and_empty_query_return_no_roads():
    road = make_road("anchor")
    network = make_network((road,))
    network._rtree = SimpleNamespace(query=lambda region: ())
    assert network.getBubbleMap(road, 0) == ()
    road._polygons = MultiPolygon()
    assert network.getBubbleMap(road, 1) == ()


def test_populated_runtime_cache_is_not_serialized(tmp_path):
    road = make_road("anchor")
    network = make_network((road,))
    network.getBubbleMap(road, 2)
    # An unpicklable sentinel makes leaking any populated entries observable.
    network.bubbleMaps["runtime-only"] = lambda: None
    state = network.__getstate__()
    assert "bubbleMaps" not in state
    assert "_bubbleRoadOrder" not in state
    assert "_bubbleRoadsByUid" not in state
    path = tmp_path / "populated.snet"
    network.dumpPickle(path, b"x" * 64, b"y" * 8)
    loaded = Network.fromPickle(path)
    assert loaded.bubbleMaps == {}
    assert loaded._bubbleRoadOrder is None
    assert loaded.getBubbleMap(loaded.roads[0], 2) == loaded.roads
    assert "runtime-only" in network.bubbleMaps


@pytest.mark.parametrize("stale_cache", [False, True])
def test_old_snet_initializes_or_resets_derived_cache(tmp_path, monkeypatch, stale_cache):
    road = make_road("anchor")
    network = make_network((road,))
    state = network.__getstate__()
    if stale_cache:
        state.update(bubbleMaps={"old": object()}, _bubbleRoadOrder={"old": 0})
    path = tmp_path / "legacy.snet"
    with monkeypatch.context() as patch:
        patch.setattr(Network, "__getstate__", lambda self: state)
        network.dumpPickle(path, b"x" * 64, b"y" * 8)
    loaded = Network.fromPickle(path)
    assert loaded.bubbleMaps == {}
    assert loaded._bubbleRoadOrder is None
    assert loaded._bubbleRoadsByUid is None
    assert loaded.getBubbleMap(loaded.roads[0], 0) == loaded.roads
