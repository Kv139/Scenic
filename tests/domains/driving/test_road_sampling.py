"""Independent road draws stay inside Scenic's sampling and replay lifecycle."""

import math
import random
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from shapely.geometry import MultiPolygon, box

import scenic
from scenic.core.distributions import Distribution, Options, RejectionException, Samplable
import scenic.core.regions as region_module
from scenic.core.regions import PolygonalRegion, Region
from scenic.core.serialization import Serializer
from scenic.core.simulators import DummySimulator
from scenic.core.vectors import OrientedVector, VectorField
from scenic.domains.driving.road_sampling import RoadSampler
from scenic.domains.driving.roads import Lane, LaneGroup, Road
import scenic.syntax.veneer as veneer
from tests.domains.driving.test_road_bubbles import make_network, make_road


def regions():
    return (
        PolygonalRegion(polygon=box(0, 0, 1, 1), name="small"),
        PolygonalRegion(polygon=box(2, 0, 5, 1), name="large"),
    )


class SamplingSimulation:
    """Use Scenic's real codecs and Distribution runtime path without a server."""

    def __init__(self, replay=None):
        self.output = Serializer()
        self.input = None if replay is None else Serializer(replay, detectEnd=True)

    def replayCanContinue(self):
        return self.input is not None and not self.input.atEnd()

    def replaySampledValue(self, dist, values):
        return dist.deserializeValue(self.input, values)

    def recordSampledValue(self, dist, values):
        dist.serializeValue(values, self.output)


def test_each_sample_draws_once_and_compilation_draws_nothing(monkeypatch):
    choices = Mock(return_value=[0])
    monkeypatch.setattr(random, "choices", choices)
    small, large = regions()
    sampler = RoadSampler((small, large))
    draws = [sampler.sample() for _ in range(1001)]
    assert all(isinstance(draw, Distribution) for draw in draws)
    assert choices.call_count == 0
    sampled = Samplable.sampleAll(draws)
    assert choices.call_count == 1001
    assert all(call.kwargs["k"] == 1 for call in choices.call_args_list)
    assert all(sampled[draw] is small for draw in draws)


def test_area_weighting_and_overlap_multiplicity():
    small, large = regions()
    sampler = RoadSampler((small, large))
    assert sampler.cumulative_areas == (1, 4)
    draws = [sampler.sample() for _ in range(4000)]
    random.seed(203)
    sampled = Samplable.sampleAll(draws)
    fraction = sum(sampled[draw] is large for draw in draws) / len(draws)
    assert 0.72 < fraction < 0.78
    overlap = PolygonalRegion(polygon=box(0, 0, 3, 1))
    assert RoadSampler((small, overlap)).cumulative_areas == (1, 4)


def test_subset_reuses_cached_areas_regions_and_triangulation(monkeypatch):
    class GuardedRegion(PolygonalRegion):
        forbid_geometry = False

        @property
        def polygons(self):
            if self.forbid_geometry:
                raise AssertionError("subset or cached point sample read polygons")
            return super().polygons

    small = GuardedRegion(
        polygon=box(0, 0, 1, 1), orientation=VectorField("small", lambda point: 0.2)
    )
    large = GuardedRegion(
        polygon=box(2, 0, 5, 1), orientation=VectorField("large", lambda point: 0.7)
    )
    sampler = RoadSampler((small, large))
    sampling_data = (small._samplingData, large._samplingData)
    small.forbid_geometry = large.forbid_geometry = True
    monkeypatch.setattr(
        region_module,
        "triangulatePolygon",
        Mock(side_effect=AssertionError("retriangulated")),
    )
    subset = sampler.subset(index for index in (1, 0, 1))
    assert subset.roads == (large, small, large)
    assert subset.areas == (3, 1, 3)
    assert subset.cumulative_areas == (3, 4, 7)
    assert sampler.areas == (1, 3)
    assert sampler.cumulative_areas == (1, 4)
    assert subset.subset((0,)).roads == (large,)

    points = [Region.uniformPointIn(subset.sample()) for _ in range(20)]
    random.seed(147)
    first = Samplable.sampleAll(points)
    random.seed(147)
    second = Samplable.sampleAll(points)
    for point in points:
        assert first[point] == second[point]
        assert first[point].heading.yaw == pytest.approx(
            0.7 if first[point].x > 1 else 0.2
        )
    assert small._samplingData is sampling_data[0]
    assert large._samplingData is sampling_data[1]


def test_empty_subset_and_invalid_indices():
    sampler = RoadSampler(regions())
    empty = sampler.subset(())
    assert empty.roads == empty.areas == empty.cumulative_areas == ()
    with pytest.raises(RejectionException, match="no eligible road polygon area"):
        empty.sample().sample()
    for indices in ((-1,), (2,)):
        with pytest.raises(IndexError, match="subset index"):
            sampler.subset(indices)
    for indices in ((0.0,), ("0",)):
        with pytest.raises(TypeError):
            sampler.subset(indices)


def test_subset_indices_refer_to_filtered_eligible_roads():
    invalid, eligible = regions()
    invalid._polygons = MultiPolygon()
    sampler = RoadSampler((invalid, eligible))
    assert sampler.subset((0,)).roads == (eligible,)


@pytest.mark.parametrize("area", [0, -1, math.inf, math.nan])
def test_excludes_nonpositive_nonfinite_and_empty_areas(area):
    invalid, valid = regions()
    invalid._polygons = SimpleNamespace(area=area, is_empty=False)
    empty = PolygonalRegion(polygon=box(0, 0, 1, 1))
    empty._polygons = MultiPolygon()
    sampler = RoadSampler((invalid, empty, valid))
    assert sampler.roads == (valid,)
    assert sampler.cumulative_areas == (3,)


def test_empty_population_rejects_during_sampling():
    sampler = RoadSampler(())
    draw = sampler.sample()
    with pytest.raises(RejectionException, match="no eligible road polygon area"):
        draw.sample()


def test_requires_concrete_polygon_regions():
    small, large = regions()
    with pytest.raises(ValueError, match="concrete collection"):
        RoadSampler(Options(((small,), (large,))))
    with pytest.raises(ValueError, match="concrete polygon"):
        RoadSampler((object(),))
    with pytest.raises(ValueError, match="concrete polygon"):
        RoadSampler((Options((small, large)),))


def test_compilation_draws_no_rng_and_reseed_repeats_same_scenario(monkeypatch):
    small, large = regions()
    small.orientation = VectorField("small", lambda point: 0.2)
    large.orientation = VectorField("large", lambda point: 0.7)
    sampler = RoadSampler((small, large))
    choices = Mock(wraps=random.choices)
    monkeypatch.setattr(random, "choices", choices)
    scenario = scenic.scenarioFromString(
        "selected = globalParameters.sampler.sample()\n"
        "param selected_road = selected\n"
        "ego = new Object in selected\n",
        params={"sampler": sampler},
    )
    assert choices.call_count == 0
    random.seed(309)
    first, _ = scenario.generate(maxIterations=1)
    random.seed(309)
    second, _ = scenario.generate(maxIterations=1)
    assert first.egoObject.position == second.egoObject.position
    assert first.params["selected_road"] is second.params["selected_road"]
    assert first.params["sampler"] is sampler
    road = first.params["selected_road"]
    assert first.egoObject.heading == pytest.approx(
        road.orientation[first.egoObject.position].yaw
    )
    data = scenario.sceneToBytes(first)
    restored = scenario.sceneFromBytes(data)
    assert restored.params["selected_road"] is road
    assert restored.egoObject.position == first.egoObject.position


def test_selected_region_orientation_and_cached_triangulation():
    region = regions()[0]
    region.orientation = VectorField("heading", lambda point: 1.2)
    sampler = RoadSampler((region,))
    points = [Region.uniformPointIn(sampler.sample()) for _ in range(2)]
    sampled = Samplable.sampleAll(points)
    for point in points:
        assert isinstance(sampled[point], OrientedVector)
        assert sampled[point].heading.yaw == pytest.approx(1.2)
    data = region._samplingData
    Region.uniformPointIn(sampler.sample()).sample()
    assert region._samplingData is data


def test_runtime_draws_are_fresh_and_reseeding_repeats_them(monkeypatch):
    sampler = RoadSampler(regions())
    choices = Mock(wraps=random.choices)
    monkeypatch.setattr(random, "choices", choices)
    first_sim = SamplingSimulation()
    monkeypatch.setattr(veneer, "currentSimulation", first_sim)
    random.seed(901)
    first = [sampler.sample() for _ in range(1001)]
    assert choices.call_count == 1001
    random.seed(901)
    assert [sampler.sample() for _ in range(1001)] == first
    assert choices.call_count == 2002
    second_sim = SamplingSimulation()
    monkeypatch.setattr(veneer, "currentSimulation", second_sim)
    random.seed(901)
    assert [sampler.sample() for _ in range(1001)] == first


def test_runtime_replay_restores_choices_and_points_then_draws_fresh(monkeypatch):
    sampler = RoadSampler(regions())
    first_sim = SamplingSimulation()
    monkeypatch.setattr(veneer, "currentSimulation", first_sim)
    random.seed(115)
    first = []
    for _ in range(1001):
        region = sampler.sample()
        point = Region.uniformPointIn(region)
        first.append((region, tuple(point)))
    replay = first_sim.output.getBytes()
    second_sim = SamplingSimulation(replay)
    monkeypatch.setattr(veneer, "currentSimulation", second_sim)
    monkeypatch.setattr(random, "choices", Mock(side_effect=AssertionError("replay RNG")))
    second = []
    for _ in range(1001):
        region = sampler.sample()
        point = Region.uniformPointIn(region)
        second.append((region, tuple(point)))
    assert first == second
    # Continue past the replay with a new choice, not a retained future selection.
    choices = Mock(return_value=[0])
    monkeypatch.setattr(random, "choices", choices)
    assert sampler.sample() is sampler.roads[0]
    assert choices.call_count == 1


def test_sampler_globals_and_runtime_choices_work_in_real_scenic_replay(monkeypatch):
    sampler = RoadSampler(regions())
    scenario = scenic.scenarioFromString(
        "sampler = globalParameters.sampler\n"
        "behavior PickRoad():\n"
        "    while True:\n"
        "        take sampler.sample().name\n"
        "ego = new Object with behavior PickRoad\n",
        params={"sampler": sampler},
    )
    scene, _ = scenario.generate(maxIterations=1)
    simulator = DummySimulator()
    original = simulator.simulate(scene, maxSteps=3)
    choices = Mock(return_value=[0])
    monkeypatch.setattr(random, "choices", choices)
    replayed = simulator.replay(scene, original.getReplay(), maxSteps=5)
    original_actions = [tuple(actions.values()) for actions in original.result.actions]
    replayed_actions = [tuple(actions.values()) for actions in replayed.result.actions]
    assert replayed_actions[:3] == original_actions
    assert replayed_actions[3:] == [((sampler.roads[0].name,),)] * 2
    assert choices.call_count == 2


def test_real_road_orientation_and_sampling_do_not_query_global_rtree():
    road = make_road("road", (0, 0, 2, 10))
    lane = Lane(
        uid="lane",
        polygon=road.polygon,
        centerline=road.centerline,
        leftEdge=road.leftEdge,
        rightEdge=road.rightEdge,
        group=None,
        road=road,
        sections=(),
    )
    group = LaneGroup(
        uid="group",
        polygon=road.polygon,
        centerline=road.centerline,
        leftEdge=road.leftEdge,
        rightEdge=road.rightEdge,
        road=road,
        lanes=(lane,),
        curb=road.leftEdge,
    )
    lane.group = group
    road.lanes, road.laneGroups, road.forwardLanes = (lane,), (group,), group
    network = make_network((road,), extra=(lane, group))
    query = Mock(side_effect=AssertionError("vehicle generation queried global R-tree"))
    network._rtree = SimpleNamespace(query=query)
    sampler = RoadSampler((road,))
    point = Region.uniformPointIn(sampler.sample()).sample()
    assert road.containsPoint(point)
    assert point.heading.yaw == pytest.approx(0)
    assert query.call_count == 0


def test_scoped_lookup_preserves_exact_tolerance_and_order_without_rtree():
    near = make_road("near", (0, 0, 1, 1))
    exact = make_road("exact", (1.1, 0, 2.1, 1))
    network = make_network((near, exact))
    network.tolerance = 0.5
    network._rtree = SimpleNamespace(
        query=Mock(side_effect=AssertionError("global tree"))
    )
    owner = SimpleNamespace(network=network, lanes=(near, exact))
    assert Road.laneAt(owner, (1.2, 0.5)) is exact
    assert Road.laneAt(owner, (1.08, 0.5)) is near
    assert Road.laneAt(owner, (-0.5, 0.5)) is near
    assert Road.laneAt(owner, (-0.5001, 0.5)) is None
    owner.lanes = (exact, near)
    assert Road.laneAt(owner, (1.08, 0.5)) is exact
    with pytest.raises(RejectionException, match="missing local lane"):
        Road.laneAt(owner, (9, 9), reject="missing local lane")
    # Preserve the original polygonal-buffer approximation, not Euclidean distance.
    angle = math.pi / 64
    x, y = 0.9995 * math.cos(angle), 0.9995 * math.sin(angle)
    edge = make_road("edge", (x, y, x + 0.00001, y + 0.00001))
    network.tolerance = 1
    owner.lanes = (edge,)
    assert Road.laneAt(owner, (0, 0)) is None
