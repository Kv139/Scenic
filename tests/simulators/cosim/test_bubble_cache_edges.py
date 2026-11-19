"""Bounded derived geometry caches and the scoped bubble-helper interface."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from shapely.geometry import box

from scenic.core.regions import CircularRegion, PolygonalRegion, PolylineRegion
from scenic.core.simulators import SimulationCreationError
from scenic.core.vectors import Vector
from scenic.domains.driving.roads import Network, Road
from scenic.simulators.cosim import bubble_utils


def make_simulation():
    roads = []
    for road_id, x in (("anchor", 0), ("neighbor", 14)):
        roads.append(
            Road(
                uid=f"road:{road_id}",
                id=road_id,
                polygon=box(x, 0, x + 10, 4),
                centerline=PolylineRegion(points=[(x, 2), (x + 10, 2)]),
                leftEdge=PolylineRegion(points=[(x, 4), (x + 10, 4)]),
                rightEdge=PolylineRegion(points=[(x, 0), (x + 10, 0)]),
                lanes=(),
                forwardLanes=None,
                backwardLanes=None,
                sections=(),
                signals=(),
            )
        )
    first_lane = SimpleNamespace(road=roads[0], _predecessor=None, _successor=None)
    second_lane = SimpleNamespace(road=roads[1], _predecessor=first_lane, _successor=None)
    first_lane._successor = second_lane
    roads[0].lanes = (first_lane,)
    roads[1].lanes = (second_lane,)
    network = Network(
        elements={road.uid: road for road in roads},
        roads=tuple(roads),
        connectingRoads=(),
        laneGroups=(),
        lanes=(),
        intersections=(),
        crossings=(),
        sidewalks=(),
        shoulders=(),
    )
    return SimpleNamespace(
        workspace=SimpleNamespace(network=network),
        ego=SimpleNamespace(position=Vector(1, 2, 0)),
        bubble_size=1,
        map=SimpleNamespace(
            get_waypoint=lambda location, **kwargs: SimpleNamespace(road_id="anchor")
        ),
    )


def test_warm_selection_and_geometry_never_rescan_network_or_tree():
    simulation = make_simulation()
    network = simulation.workspace.network
    roads = bubble_utils.get_bubble_roads(simulation)
    geometry = bubble_utils.bubble_geometry(simulation, roads)

    class NoIteration:
        def __iter__(self):
            pytest.fail("warm selection rescanned the network")

    network.allRoads = network.intersections = NoIteration()
    network._rtree = SimpleNamespace(query=lambda *args: pytest.fail("warm R-tree query"))
    with patch.object(
        bubble_utils.BubbleTopology,
        "from_network",
        side_effect=AssertionError("warm topology rebuild"),
    ), patch.object(
        PolygonalRegion, "unionAll", side_effect=AssertionError("warm union construction")
    ):
        for x in range(1, 10):
            simulation.ego.position = Vector(x, 2, 0)
            assert bubble_utils.get_bubble_roads(simulation) is roads
            assert bubble_utils.bubble_geometry(simulation, roads) is geometry


def test_bounded_caches_refresh_evicted_entries(monkeypatch):
    monkeypatch.setattr(bubble_utils, "_BUBBLE_CACHE_SIZE", 2)
    monkeypatch.setattr(Network, "_bubbleMapLimit", 2)
    simulation = make_simulation()
    geometries = []
    with patch.object(
        PolygonalRegion, "unionAll", wraps=PolygonalRegion.unionAll
    ) as union:
        for radius in (1, 2, 3):
            simulation.bubble_size = radius
            roads = bubble_utils.get_bubble_roads(simulation)
            geometries.append(bubble_utils.bubble_geometry(simulation, roads))
        assert len(simulation.workspace.network.bubbleMaps) == 2
        assert len(simulation._bubble_components) == 2
        assert len(simulation._bubble_geometries) == 2
        assert union.call_count == 3
        assert bubble_utils.bubble_geometry(simulation, roads) is geometries[-1]
        assert union.call_count == 3

        simulation.bubble_size = 1
        roads = bubble_utils.get_bubble_roads(simulation)
        assert bubble_utils.bubble_geometry(simulation, roads) is not geometries[0]
        assert union.call_count == 4
        assert len(simulation.workspace.network.bubbleMaps) == 2
        assert len(simulation._bubble_components) == 2
        assert len(simulation._bubble_geometries) == 2


def test_optional_region_uses_its_radius_and_ignores_its_center():
    simulation = make_simulation()
    remote = CircularRegion(center=(100000, 100000), radius=4)
    assert [road.id for road in bubble_utils.get_bubble_roads(simulation, remote)] == [
        "anchor",
        "neighbor",
    ]
    smaller = CircularRegion(center=(-100000, -100000), radius=3)
    assert [road.id for road in bubble_utils.get_bubble_roads(simulation, smaller)] == [
        "anchor"
    ]
    assert simulation.bubble_size == 1
    assert [road.id for road in bubble_utils.get_bubble_roads(simulation)] == ["anchor"]


def test_optional_radius_changes_geometry_key_even_for_identical_roads():
    simulation = make_simulation()
    first_roads = bubble_utils.get_bubble_roads(
        simulation, CircularRegion(center=(0, 0), radius=2)
    )
    first_geometry = bubble_utils.bubble_geometry(simulation, first_roads)
    second_roads = bubble_utils.get_bubble_roads(
        simulation, CircularRegion(center=(0, 0), radius=3)
    )
    assert second_roads == first_roads
    assert bubble_utils.bubble_geometry(simulation, second_roads) is not first_geometry
    assert simulation.bubble_size == 1


def test_absent_scenic_anchor_fails_before_cache_query():
    simulation = make_simulation()
    simulation.map.get_waypoint = lambda *args, **kwargs: SimpleNamespace(
        road_id="absent"
    )
    with patch.object(
        Network, "getBubbleMap", side_effect=AssertionError("unexpected cache query")
    ):
        with pytest.raises(
            SimulationCreationError, match="absent from the Scenic network"
        ):
            bubble_utils.get_bubble_roads(simulation)
