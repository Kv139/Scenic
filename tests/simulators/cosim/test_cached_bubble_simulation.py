"""Road geometry stays cached while ownership transitions remain live."""

from types import SimpleNamespace
from unittest.mock import patch

import carla
import pytest
from shapely.geometry import MultiPolygon, box

from scenic.core.regions import PolygonalRegion, PolylineRegion, Region
from scenic.core.vectors import Vector
from scenic.domains.driving.roads import Intersection, Network, Road
from scenic.simulators.cosim import bubble_utils, runtime_utils
from scenic.simulators.cosim.simulator import CosimSimulator
from scenic.simulators.metsr.network_utils import NetworkMetadata
from tests.simulators.cosim.helpers import make_simulation


def make_road(road_id, x, y=0):
    return Road(
        uid=f"road:{road_id}",
        id=road_id,
        polygon=box(x, y, x + 10, y + 4),
        centerline=PolylineRegion(points=[(x, y + 2), (x + 10, y + 2)]),
        leftEdge=PolylineRegion(points=[(x, y + 4), (x + 10, y + 4)]),
        rightEdge=PolylineRegion(points=[(x, y), (x + 10, y)]),
        lanes=(),
        forwardLanes=None,
        backwardLanes=None,
        sections=(),
        signals=(),
    )


def make_network(y=0):
    roads = (make_road("first", 0, y), make_road("second", 20, y))
    return Network(
        elements={road.uid: road for road in roads},
        roads=roads,
        connectingRoads=(),
        laneGroups=(),
        lanes=(),
        intersections=(),
        crossings=(),
        sidewalks=(),
        shoulders=(),
    )


def configured_simulation():
    simulation = make_simulation()
    network = make_network()
    location = carla.Location(1, -2, 0)
    simulation.workspace = SimpleNamespace(network=network)
    simulation.ego = SimpleNamespace(
        position=Vector(1, 2, 0),
        carlaActor=SimpleNamespace(get_location=lambda: location),
    )
    simulation.map = SimpleNamespace(
        get_waypoint=lambda location, **kwargs: SimpleNamespace(
            road_id="first" if location.x < 20 else "second"
        )
    )
    simulation.bubble_topology = bubble_utils.BubbleTopology.from_network(network)
    simulation.bubble_size = 1
    simulation.metsr_state.metadata = NetworkMetadata(
        lane_mapping={"first_-1": ["A_0"], "second_-1": ["B_0"]}
    )
    simulation.metsr_state.valid_roads = ["A", "B"]
    return simulation, location


def test_motion_reuses_geometry_and_road_transition_refreshes_it():
    simulation, location = configured_simulation()
    with patch.object(
        PolygonalRegion, "unionAll", wraps=PolygonalRegion.unionAll
    ) as union:
        simulation._refresh_bubble()
        original = simulation.ego.bubble
        assert isinstance(original, Region)
        sources = original._bubble_element_uids
        assert sources == ("road:first",)
        assert union.call_count == 1
        for x in range(1, 10):
            location.x = x
            simulation._refresh_bubble()
            assert simulation.ego.bubble is original
            assert simulation.ego.bubble._bubble_element_uids is sources
        assert union.call_count == 1

        location.x = 21
        simulation._refresh_bubble()
        assert simulation.ego.bubble is not original
        assert union.call_count == 2
        assert simulation.ego.bubble.containsPoint(Vector(25, 2))
        assert simulation.ego.bubble._bubble_element_uids == ("road:second",)


def test_map_and_radius_changes_invalidate_geometry():
    simulation, _ = configured_simulation()
    simulation._refresh_bubble()
    original = simulation.ego.bubble
    simulation.bubble_size = 2
    simulation._refresh_bubble()
    resized = simulation.ego.bubble
    assert resized is not original

    simulation.workspace.network = make_network(y=30)
    simulation._refresh_bubble()
    assert simulation.ego.bubble is not resized
    assert simulation.ego.bubble.containsPoint(Vector(5, 32))
    assert not simulation.ego.bubble.containsPoint(Vector(5, 2))


def test_mapping_expanded_roads_participate_in_geometry_key():
    simulation, _ = configured_simulation()
    network = simulation.workspace.network
    intersections = tuple(
        Intersection(
            uid=f"intersection:{name}", id=name, polygon=box(30, 0, 32, 4),
            roads=(network.roads[1],), incomingLanes=(), outgoingLanes=(),
            maneuvers=(), signals=(), crossings=(),
        )
        for name in ("attached", "empty")
    )
    intersections[1]._polygons = MultiPolygon()
    network.intersections = intersections
    simulation.bubble_topology = bubble_utils.BubbleTopology.from_network(network)
    simulation._refresh_bubble()
    original = simulation.ego.bubble
    assert not original.containsPoint(Vector(25, 2))
    assert original._bubble_element_uids == ("road:first",)

    simulation.metsr_state.metadata = NetworkMetadata(
        lane_mapping={"first_-1": ["shared_0"], "second_-1": ["shared_1"]}
    )
    selection = simulation._refresh_bubble()
    assert [road.id for road in selection.roads] == ["first", "second"]
    assert simulation.ego.bubble is not original
    assert simulation.ego.bubble.containsPoint(Vector(25, 2))
    expanded = simulation.ego.bubble
    sources = expanded._bubble_element_uids
    assert sources == ("road:first", "road:second", "intersection:attached")
    assert expanded.containsPoint(Vector(31, 2))
    simulation._refresh_bubble()
    assert simulation.ego.bubble is expanded
    assert simulation.ego.bubble._bubble_element_uids is sources


def test_cached_geometry_does_not_cache_live_ownership_changes():
    simulation, _ = configured_simulation()
    first = simulation._refresh_bubble()
    geometry = simulation.ego.bubble
    assert first.entering == ("A",)

    simulation.metsr_state.controlled_roads = {"A": True, "old": True}
    second = simulation._refresh_bubble()
    assert second.entering == ()
    assert second.leaving == ("old",)
    assert simulation.ego.bubble is geometry
    assert simulation.metsr_state.active_bubble_roads == {"A"}


def test_scoped_hook_can_omit_unmapped_connectors_before_live_classification():
    simulation, _ = configured_simulation()
    first, second = simulation.workspace.network.roads
    connector = make_road("omitted", 10)
    incoming = SimpleNamespace(road=first, _predecessor=None, _successor=None)
    outgoing = SimpleNamespace(road=connector, _predecessor=incoming, _successor=None)
    incoming._successor = outgoing
    first.lanes = (incoming,)
    connector.lanes = (outgoing,)
    network = Network(
        elements={road.uid: road for road in (first, second, connector)},
        roads=(first, second),
        connectingRoads=(connector,),
        laneGroups=(),
        lanes=(),
        intersections=(),
        crossings=(),
        sidewalks=(),
        shoulders=(),
    )
    simulation.workspace.network = network
    original_get = bubble_utils.get_bubble_roads
    candidates = []

    def scoped_selection(simulation, bubble_region=None):
        roads = original_get(simulation, bubble_region)
        candidates.append(tuple(road.id for road in roads))
        return tuple(
            road
            for road in roads
            if str(road.id) in simulation.metsr_state.metadata.roads_by_scenic
        )

    with patch.object(bubble_utils, "get_bubble_roads", scoped_selection):
        selection = simulation._refresh_bubble()
        assert selection.entering == ("A",)
        assert selection.roads == (first,)
        geometry = simulation.ego.bubble
        assert not geometry.containsPoint(Vector(15, 2))
        simulation._refresh_bubble()
        assert simulation.ego.bubble is geometry
    assert candidates == [("first", "omitted"), ("first", "omitted")]


def test_step_keeps_acquisition_promotion_publication_release_order_with_cache():
    simulation, location = configured_simulation()
    simulation.render = False
    simulation.timestep = 0.1
    events = []

    def acquire(roads):
        events.append(("acquire", tuple(roads)))
        simulation.metsr_state.controlled_roads.update(dict.fromkeys(roads, True))

    def release(roads, *, allow_defer):
        assert allow_defer
        events.append(("release", tuple(roads)))
        for road in roads:
            simulation.metsr_state.controlled_roads.pop(road)

    simulation.freeze_roads = acquire
    simulation.release_roads = release
    simulation._synchronize_boundary_vehicles = lambda: events.append("boundary")
    simulation._service_metsr_entering_queues = lambda: events.append("queues")
    simulation._collect_tracked_vehicle_data = lambda **kwargs: {}
    simulation.update_bubble_objects = lambda **kwargs: events.append("promote")
    simulation._refresh_carla_destination_paths = lambda data: events.append("paths")
    simulation.tick_carla = lambda: events.append("carla")
    simulation.synchronize_clients = lambda **kwargs: events.append("publish")
    simulation._remove_completed_carla_objects = lambda: events.append("complete")
    simulation.tick_metsr = lambda: events.append("metsr")

    with patch.object(runtime_utils, "record_step_statistics"), patch.object(
        PolygonalRegion, "unionAll", wraps=PolygonalRegion.unionAll
    ) as union:
        simulation.step()
        geometry = simulation.ego.bubble
        location.x = 9
        simulation.step()
        assert simulation.ego.bubble is geometry
        assert union.call_count == 1
        assert events == [
            ("acquire", ("A",)),
            "boundary",
            "queues",
            "promote",
            "paths",
            "carla",
            "publish",
            "complete",
            "metsr",
            ("acquire", ()),
            "boundary",
            "queues",
            "promote",
            "paths",
            "carla",
            "publish",
            "complete",
            "metsr",
        ]

        events.clear()
        location.x = 21
        simulation.step()
        assert union.call_count == 2
        assert events == [
            ("acquire", ("B",)),
            "boundary",
            "queues",
            "promote",
            "paths",
            "carla",
            "publish",
            "complete",
            ("release", ("A",)),
            "metsr",
        ]


def test_spawn_ego_initializes_the_same_cached_geometry_as_refresh():
    simulation, _ = configured_simulation()
    simulation.freeze_roads = lambda roads: None
    simulation.metsr_client.tick = lambda: None
    simulation.createObjectInMetsr = lambda obj: None
    simulation.createObjectInCarla = lambda obj: True
    simulation._commit_promotion = lambda obj: None
    simulation.spawn_ego(simulation.ego)
    original = simulation.ego.bubble
    with patch.object(PolygonalRegion, "unionAll") as union:
        simulation._refresh_bubble()
        union.assert_not_called()
    assert simulation.ego.bubble is original


@pytest.mark.parametrize("radius", [0, -1, float("nan"), float("inf"), -float("inf")])
def test_simulator_keeps_positive_finite_radius_requirement(radius):
    with pytest.raises(ValueError, match="finite and positive"):
        CosimSimulator(None, None, None, bubble_size=radius)
    simulation, _ = configured_simulation()
    simulation.bubble_size = radius
    with pytest.raises(ValueError, match="finite and positive"):
        simulation._refresh_bubble()
