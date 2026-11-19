"""Canonical spatial lookups preserve Scenic's generic distribution behavior."""

import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from shapely.geometry import Point as ShapelyPoint, box

from scenic.core import distributions
from scenic.core.distributions import Options, RejectionException, Samplable
from scenic.core.lazy_eval import DelayedArgument, LazilyEvaluable
from scenic.core.vectors import Vector, VectorField
from scenic.domains.driving.roads import (
    Lane,
    LaneGroup,
    Network,
    NetworkElement,
    Road,
    RoadSection,
)
from tests.domains.driving.test_road_bubbles import make_network, make_road


def zero_heading(point):
    return 0


def make_element(uid):
    element = NetworkElement(
        uid=uid,
        polygon=box(0, 0, 2, 2),
        orientation=VectorField(uid, zero_heading),
    )
    element.sections = ()
    element.maneuvers = ()
    return element


@pytest.fixture
def lookup_network():
    roads = (
        make_road("road-first", (0, 0, 2, 2)),
        make_road("road-second", (0, 0, 2, 2)),
    )
    lanes = (make_element("lane-first"), make_element("lane-second"))
    intersections = (make_element("junction"),)
    sidewalks = (make_element("sidewalk"),)
    shoulders = (make_element("shoulder"),)
    # Element order and R-tree hit order are intentionally different from API priority.
    elements = (*lanes[::-1], *roads[::-1], *sidewalks, *shoulders, *intersections)
    return Network(
        elements={elem.uid: elem for elem in elements},
        roads=roads,
        connectingRoads=(),
        lanes=lanes,
        laneGroups=(),
        intersections=intersections,
        sidewalks=sidewalks,
        shoulders=shoulders,
        crossings=(),
    )


@pytest.mark.parametrize(
    "method, collection",
    [
        ("laneAt", "lanes"),
        ("roadAt", "allRoads"),
        ("elementAt", "_topLevelElements"),
        ("intersectionAt", "intersections"),
        ("sidewalkAt", "sidewalks"),
        ("shoulderAt", "shoulders"),
    ],
)
def test_canonical_lookup_matches_source_order_with_mixed_tree(
    lookup_network, method, collection
):
    network = lookup_network
    tree = network._rtree
    network._rtree = SimpleNamespace(
        query=lambda point, **kwargs: tree.query(point, **kwargs)[::-1]
    )
    elements = getattr(network, collection)
    lookup = getattr(network, method)
    for point in ((1, 1), (0, 0), (5, 5)):
        assert lookup(point) is network.findPointIn(point, elements, False)
    assert lookup((1, 1)) is elements[0]


def test_exact_match_precedes_tolerance_and_tolerance_keeps_source_order():
    near = make_road("near", (0, 0, 1, 1))
    exact = make_road("exact", (1.1, 0, 2.1, 1))
    network = make_network((near, exact))
    network.tolerance = 0.5
    assert network.roadAt((1.2, 0.5)) is exact
    # Both are within tolerance, and the first takes priority even if it is farther.
    assert network.roadAt((1.08, 0.5)) is near
    assert network.roadAt((-0.5, 0.5)) is near
    assert network.roadAt((-0.5001, 0.5)) is None


def test_tolerance_preserves_polygonal_buffer_behavior():
    angle = math.pi / 64
    x, y = 0.9995 * math.cos(angle), 0.9995 * math.sin(angle)
    road = make_road("near-buffer-edge", (x, y, x + 0.00001, y + 0.00001))
    network = make_network((road,))
    network.tolerance = 1
    assert road.polygons.distance(ShapelyPoint(0, 0)) < 1
    assert not road.polygons.intersects(ShapelyPoint(0, 0).buffer(1))
    assert network.findPointIn((0, 0), network.allRoads, False) is None
    assert network.roadAt((0, 0)) is None


@pytest.mark.parametrize(
    "reject, message",
    [(True, "requested element does not exist"), ("missing lane", "missing lane")],
)
def test_rejection_messages(lookup_network, reject, message):
    with pytest.raises(RejectionException, match=message):
        lookup_network.laneAt((10, 10), reject=reject)
    assert lookup_network.laneAt((10, 10), reject=False) is None


def test_canonical_collection_is_not_converted_or_scanned_after_warmup(
    lookup_network, monkeypatch
):
    class CountedTuple(tuple):
        iterations = 0

        def __iter__(self):
            self.iterations += 1
            return super().__iter__()

    network = lookup_network
    network.lanes = CountedTuple(network.lanes)
    assert network.laneAt((1, 1)) is network.lanes[0]
    assert network.lanes.iterations == 1
    original = distributions.toDistribution

    def track(value):
        assert value is not network.lanes
        return original(value)

    monkeypatch.setattr(distributions, "toDistribution", track)
    tree = Mock(wraps=network._rtree)
    network._rtree = tree
    for _ in range(20):
        assert network.laneAt((1, 1)) is network.lanes[0]
    assert network.lanes.iterations == 1
    assert tree.query.call_count == 20


def test_collection_replacement_rebuilds_priority_without_growing_cache(lookup_network):
    network = lookup_network
    assert network.laneAt((1, 1)) is network.lanes[0]
    size = len(network._pointLookupPriorities)
    network.lanes = network.lanes[::-1]
    assert network.laneAt((1, 1)) is network.lanes[0]
    assert len(network._pointLookupPriorities) == size


@pytest.mark.parametrize(
    "method",
    ["laneAt", "roadAt", "elementAt", "intersectionAt", "sidewalkAt", "shoulderAt"],
)
def test_canonical_lookup_accepts_distribution_and_lazy_points(lookup_network, method):
    lookup = getattr(lookup_network, method)
    point = Options((Vector(1, 1), Vector(10, 10)))
    result = lookup(point)
    for _ in range(10):
        values = Samplable.sampleAll((point, result))
        assert values[result] is lookup(values[point])
    lazy = lookup(DelayedArgument(("point",), lambda context: context.point))
    assert lazy.evaluateIn(LazilyEvaluable.makeContext(point=Vector(1, 1))) is lookup(
        (1, 1)
    )
    random_context = LazilyEvaluable.makeContext(point=point)
    values = Samplable.sampleAll((point, lazy.evaluateIn(random_context)))
    assert values[lazy.evaluateIn(random_context)] is lookup(values[point])


def test_generic_lookup_keeps_arbitrary_collection_order_and_identity(lookup_network):
    network = lookup_network
    first, second = network.lanes
    assert network.findPointIn((1, 1), [second, first], False) is second
    proxy = SimpleNamespace(uid=first.uid)
    assert network.findPointIn((1, 1), [proxy, first], False) is proxy
    # Arbitrary mutable collection changes are observed on every call.
    elems = [second, first]
    assert network.findPointIn((1, 1), elems, False) is second
    elems.reverse()
    assert network.findPointIn((1, 1), elems, False) is first
    assert network.findPointIn((1, 1), (), False) is None


def test_generic_lookup_resolves_random_elements_and_whole_collections(lookup_network):
    network = lookup_network
    first, second = network.lanes
    selected = Options((first, second))
    result = network.findPointIn((1, 1), [selected], False)
    for _ in range(10):
        values = Samplable.sampleAll((selected, result))
        assert values[result] is values[selected]
    collection = Options(((second, first), (first, second)))
    result = network.findPointIn((1, 1), collection, False)
    for _ in range(10):
        values = Samplable.sampleAll((collection, result))
        assert values[result] is values[collection][0]


def test_generic_lookup_resolves_lazy_collection_and_point(lookup_network):
    first, second = lookup_network.lanes
    point = DelayedArgument(("point",), lambda context: context.point)
    elements = DelayedArgument(("elements",), lambda context: context.elements)
    result = lookup_network.findPointIn(point, elements, False)
    context = LazilyEvaluable.makeContext(point=Vector(1, 1), elements=[second, first])
    assert result.evaluateIn(context) is second
    selected = Options((first, second))
    context = LazilyEvaluable.makeContext(point=Vector(1, 1), elements=[selected])
    evaluated = result.evaluateIn(context)
    values = Samplable.sampleAll((selected, evaluated))
    assert values[evaluated] is values[selected]


@pytest.mark.parametrize(
    "owner_type, collection, method",
    [
        (Road, "sections", "sectionAt"),
        (Road, "lanes", "laneAt"),
        (Road, "laneGroups", "laneGroupAt"),
        (Road, "crossings", "crossingAt"),
        (LaneGroup, "lanes", "laneAt"),
        (Lane, "sections", "sectionAt"),
        (RoadSection, "lanes", "laneAt"),
    ],
)
def test_element_scoped_static_lookups_keep_order_and_sampling(
    lookup_network, owner_type, collection, method
):
    # These methods only need the owner network and their canonical collection.
    elements = lookup_network.lanes[::-1]
    owner = SimpleNamespace(network=lookup_network, **{collection: elements})
    lookup = getattr(owner_type, method)
    assert lookup(owner, (1, 1)) is elements[0]
    point = Options((Vector(1, 1), Vector(10, 10)))
    result = lookup(owner, point)
    values = Samplable.sampleAll((point, result))
    assert values[result] is lookup(owner, values[point])


def test_nominal_direction_lookups_use_static_priorities(lookup_network, monkeypatch):
    network = lookup_network
    expected = network.intersections[0].nominalDirectionsAt((1, 1))
    monkeypatch.setattr(
        network, "findPointIn", Mock(side_effect=AssertionError("generic path"))
    )
    assert network.nominalDirectionsAt((1, 1)) == expected
    assert network.roadDirection[Vector(1, 1)] == expected[0]


@pytest.mark.parametrize("legacy_state", [False, True])
def test_lookup_metadata_reset_when_loading_snet(tmp_path, monkeypatch, legacy_state):
    road = make_road("road")
    network = make_network((road,))
    assert network.roadAt((0.5, 0.5)) is road
    assert network._pointLookupPriorities
    assert "_pointLookupPriorities" not in network.__getstate__()
    path = tmp_path / "lookup.snet"
    if legacy_state:
        state = network.__getstate__()  # Old cache has no lookup metadata at all.
        with monkeypatch.context() as patch:
            patch.setattr(Network, "__getstate__", lambda self: state)
            network.dumpPickle(path, b"x" * 64, b"y" * 8)
    else:
        network._pointLookupPriorities["unpicklable"] = lambda: None
        network.dumpPickle(path, b"x" * 64, b"y" * 8)
    loaded = Network.fromPickle(path)
    assert loaded._pointLookupPriorities == {}
    assert loaded.roadAt((0.5, 0.5)) is loaded.roads[0]
    assert loaded._pointLookupPriorities
