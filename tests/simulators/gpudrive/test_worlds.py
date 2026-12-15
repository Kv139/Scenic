import math
import tempfile

import pytest

try:
    import madrona_gpudrive
except ModuleNotFoundError:
    pytest.skip("GPUDrive package not installed", allow_module_level=True)

import torch

from scenic.simulators.gpudrive import worlds as worlds_module
from scenic.simulators.gpudrive.worlds import (
    MAX_AGENTS,
    MAX_ROAD_POINTS,
    MAX_ROAD_SEGMENTS,
    MAX_ROADS,
    TIMESTEP,
    AgentSpec,
    GPUDriveWorlds,
    RoadSpec,
    SceneSpec,
)


def car(id, x, y, yaw=0.0, speed=0.0, type="vehicle", length=4.5, width=2.0):
    velocity = (speed * math.cos(yaw), speed * math.sin(yaw))
    return AgentSpec(id, type, (x, y), yaw, velocity, length, width, 1.5)


def edge(y, points=2):
    return RoadSpec("road_edge", [(1000 * i / (points - 1), y) for i in range(points)])


def twoScenes():
    """Two scenes that differ in their roads and in the number of agents."""
    first = SceneSpec(
        [
            car(7, 210.5, -95.25, yaw=0.3, speed=5),
            car(3, 180, -60, yaw=-2.5, speed=1),
            car(12, 150, -120, yaw=1.5, type="pedestrian", length=0.75, width=0.75),
        ],
        [edge(-300), RoadSpec("lane", [(0, 0), (50, 5), (100, 0)])],
    )
    second = SceneSpec([car(3, -20, 40, speed=10), car(1, -20, 60)], [edge(300)])
    return [first, second]


def load(scenes):
    worlds = GPUDriveWorlds()
    worlds.load(scenes)
    return worlds


def zeros(*shape):
    return torch.zeros(2, 3, *shape)


def select(*entries):
    mask = torch.zeros(2, 3, dtype=torch.bool)
    for entry in entries:
        mask[entry] = True
    return mask


def assertMatches(state, scenes):
    """Check that a state is the one that the scenes ask for."""
    size = max(len(scene.agents) for scene in scenes)
    assert state.valid.shape == (len(scenes), size)
    for w, scene in enumerate(scenes):
        count = len(scene.agents)
        assert state.valid[w].tolist() == [True] * count + [False] * (size - count)
        for values in state:
            assert not values[w, count:].any()
        for i, agent in enumerate(scene.agents):
            assert state.position[w, i].tolist() == pytest.approx(
                agent.position, abs=1e-3
            )
            assert state.yaw[w, i].item() == pytest.approx(agent.yaw, abs=1e-3)
            assert state.velocity[w, i].tolist() == pytest.approx(
                agent.velocity, abs=1e-3
            )
            assert state.speed[w, i].item() == pytest.approx(
                math.hypot(*agent.velocity), abs=1e-3
            )


def test_initial_state():
    scenes = twoScenes()
    assertMatches(load(scenes).state(), scenes)


def test_agents_reordered_by_gpudrive(monkeypatch):
    # GPUDrive puts the agent at this index first.
    original = worlds_module._toGPUDrive

    def lastAgentFirst(scene):
        contents = original(scene)
        contents["metadata"]["sdc_track_index"] = len(scene.agents) - 1
        return contents

    monkeypatch.setattr(worlds_module, "_toGPUDrive", lastAgentFirst)
    scenes = twoScenes()
    worlds = load(scenes)
    assert worlds._absolute[0, :3, 13].tolist() == [12, 7, 3]
    assertMatches(worlds.state(), scenes)

    acceleration = zeros()
    acceleration[0, 0] = 2
    acceleration[1, 1] = 3
    worlds.control(acceleration, zeros())
    worlds.step()
    expected = [[5.2, 1, 0], [10, 0.3, 0]]
    assert torch.allclose(worlds.state().speed, torch.tensor(expected).double())


def test_long_run():
    scenes = twoScenes()
    worlds = load(scenes)
    for _ in range(300):
        worlds.step()
    state = worlds.state()
    for w, scene in enumerate(scenes):
        for i, agent in enumerate(scene.agents):
            expected = [
                p + 300 * TIMESTEP * v for p, v in zip(agent.position, agent.velocity)
            ]
            assert state.position[w, i].tolist() == pytest.approx(expected, abs=0.05)


def test_steering():
    worlds = load(twoScenes())
    steering = zeros()
    steering[0, 0] = 0.1
    steering[1, 0] = -0.1
    worlds.control(zeros(), steering)
    worlds.step()
    state = worlds.state()
    # The turning rate of a car whose reference point is halfway between its axles.
    turn = TIMESTEP * math.cos(math.atan(0.5 * math.tan(0.1))) * math.tan(0.1) / 4.5
    for entry, yaw, speed in (((0, 0), 0.3 + 5 * turn, 5), ((1, 0), -10 * turn, 10)):
        assert state.yaw[entry].item() == pytest.approx(yaw, abs=1e-5)
        assert state.velocity[entry].tolist() == pytest.approx(
            [speed * math.cos(yaw), speed * math.sin(yaw)], abs=1e-4
        )


def test_braking_stops_at_zero():
    worlds = load(twoScenes())
    worlds.control(zeros() - 4, zeros())
    speeds = []
    for _ in range(40):
        worlds.step()
        speeds.append(worlds.state().speed)
    speeds = torch.stack(speeds)
    assert speeds[:3, 0, 1].tolist() == pytest.approx([0.6, 0.2, 0], abs=1e-5)
    assert (speeds[1:] <= speeds[:-1]).all()
    # Rounding in GPUDrive can leave up to 1e-5 m/s, which the next steps remove.
    assert (speeds[7:, 0, 1] == 0).all()
    assert (speeds[-1] == 0).all()
    start = torch.tensor([180, -60]).double()
    distance = (worlds.state().position[0, 1] - start).norm().item()
    assert distance == pytest.approx(0.08 + 0.04 + 0.01, abs=1e-3)


def test_override():
    scenes = twoScenes()
    worlds = load(scenes)
    for _ in range(100):  # longer than an episode of GPUDrive
        worlds.step()

    position, yaw, velocity = zeros(2), zeros(), zeros(2)
    position[0, 2] = torch.tensor([160.0, -110.0])  # the pedestrian, walking sideways
    yaw[0, 2] = 0.5
    velocity[0, 2] = torch.tensor([-1.0, 2.0])
    position[1, 0] = torch.tensor([-400.0, 30.0])
    yaw[1, 0] = 2
    velocity[1, 0] = 3 * torch.tensor([math.cos(2), math.sin(2)])
    mask = select((0, 2), (1, 0))
    for _ in range(2):
        before = worlds.state()
        worlds.override(mask, position, yaw, velocity)
        for old, new in zip(before, worlds.state()):  # nothing changes until the step
            assert torch.equal(old, new)
        worlds.step()
        state = worlds.state()
        assert torch.allclose(state.position[mask], position[mask].double(), atol=1e-3)
        assert torch.allclose(state.yaw[mask], yaw[mask].double(), atol=1e-3)
        assert torch.allclose(state.velocity[mask], velocity[mask].double(), atol=1e-3)
        assert state.speed[mask].tolist() == pytest.approx([math.sqrt(5), 3], abs=1e-3)
        driven = before.position + TIMESTEP * before.velocity
        others = ~mask & state.valid
        assert torch.allclose(state.position[others], driven[others], atol=1e-3)

    # The car drives on from where it was put, and can be controlled again.
    acceleration = zeros()
    acceleration[1, 0] = 2
    worlds.control(acceleration, zeros())
    worlds.step()
    state = worlds.state()
    distance = 3 * TIMESTEP + 0.5 * 2 * TIMESTEP**2
    assert state.position[1, 0].tolist() == pytest.approx(
        [-400 + distance * math.cos(2), 30 + distance * math.sin(2)], abs=1e-3
    )
    assert state.speed[1, 0].item() == pytest.approx(3.2, abs=1e-3)


def test_padding_stays_zero():
    worlds = load(twoScenes())
    worlds.control(zeros() + 1, zeros() + 0.1)
    worlds.override(~select(), zeros(2) + 5, zeros() + 1, zeros(2) + 1)
    worlds.step()
    for values in worlds.state():
        assert not values[1, 2].any()


@pytest.mark.parametrize("world", (0, 1))
def test_worlds_are_independent(world):
    untouched, commanded = load(twoScenes()), load(twoScenes())
    acceleration, steering = zeros(), zeros()
    acceleration[world] = 1
    steering[world] = 0.1
    commanded.control(acceleration, steering)
    for i in range(20):
        if i == 10:
            mask = select((world, 1))
            commanded.override(mask, zeros(2) + 5, zeros(), zeros(2))
        untouched.step()
        commanded.step()
    for a, b in zip(untouched.state(), commanded.state()):
        assert torch.equal(a[1 - world], b[1 - world])
    assert not torch.allclose(
        untouched.state().position[world], commanded.state().position[world]
    )


def test_loading_new_scenes():
    worlds = load(twoScenes())
    many = SceneSpec([car(i, 10 * i, i, speed=i / 4) for i in range(MAX_AGENTS)])
    one = SceneSpec([car(5, 500, 500, speed=2)], [edge(490), edge(510)])
    for scenes in (
        twoScenes(),  # same shape
        [one, many],  # same number of worlds, other numbers of agents
        twoScenes(),
        [many, one, *twoScenes()],  # more worlds
        [one],
    ):
        shape = worlds.state().valid.shape
        worlds.control(torch.ones(shape), torch.full(shape, 0.1))
        worlds.step()
        worlds.override(
            torch.ones(shape),
            torch.zeros(*shape, 2),
            torch.zeros(shape),
            torch.zeros(*shape, 2),
        )
        worlds.load(scenes)
        assertMatches(worlds.state(), scenes)
        before = worlds.state()
        worlds.step()  # earlier commands no longer apply
        state = worlds.state()
        expected = before.position + TIMESTEP * before.velocity
        assert torch.allclose(state.position, expected, atol=1e-3)


def test_collisions():
    cars = [car(1, 0, 0), car(2, 20, 0), car(3, 40, 0, type="pedestrian")]
    worlds = load([SceneSpec(cars, [edge(50)]), SceneSpec(cars, [edge(60)])])

    def hits(x, y):
        """Put car 1 of world 0 somewhere, and get the flags of all agents."""
        position = zeros(2)
        position[0, 0] = torch.tensor([x, y])
        worlds.override(select((0, 0)), position, zeros(), zeros(2))
        worlds.step()
        state = worlds.state()
        flags = torch.stack((state.hit_road, state.hit_vehicle, state.hit_other))
        assert not flags[:, 1].any()
        return flags[:, 0].int().tolist()

    none = [0, 0, 0]
    assert hits(0, 0) == [none, none, none]
    assert hits(19, 0) == [none, [1, 1, 0], none]
    assert hits(40, 0) == [none, [0, 0, 1], [1, 0, 0]]
    assert hits(100, 50) == [[1, 0, 0], none, none]
    assert hits(0, 0) == [none, none, none]


def test_largest_scenes():
    agents = [car(i, 10 * i, 0) for i in range(MAX_AGENTS)]
    lines = [edge(10 + i) for i in range(MAX_ROADS - 1)]
    crosswalk = RoadSpec("crosswalk", [(0, 0), (4, 0), (4, 2), (0, 2)])
    full = [edge(10 + i, MAX_ROAD_POINTS) for i in range(5)]
    rest = edge(20, MAX_ROAD_SEGMENTS - 5 * (MAX_ROAD_POINTS - 1) + 1)
    worlds = load([SceneSpec(agents, [*lines, crosswalk]), SceneSpec(agents, full)])
    shape = worlds._sim.shape_tensor().to_torch()
    assert shape.tolist() == [
        [MAX_AGENTS, MAX_ROADS],
        [MAX_AGENTS, 5 * (MAX_ROAD_POINTS - 1)],
    ]
    worlds.load([SceneSpec(agents, [*full, rest])] * 2)
    shape = worlds._sim.shape_tensor().to_torch()
    assert shape.tolist() == [[MAX_AGENTS, MAX_ROAD_SEGMENTS]] * 2


ONE_CAR = [car(1, 0, 0)]


@pytest.mark.parametrize(
    "scene, message",
    (
        (SceneSpec([]), "no agents"),
        (SceneSpec([car(i, 9 * i, 0) for i in range(MAX_AGENTS + 1)]), "65 agents"),
        (SceneSpec([car(1, 0, 0), car(1, 9, 0)]), "same id"),
        (SceneSpec([car(-1, 0, 0)]), "agent id -1"),
        (SceneSpec([car(2**24 + 1, 0, 0)]), "agent id 16777217"),
        (SceneSpec([car(1, 0, 0, type="bus")]), "agent type 'bus'"),
        (SceneSpec([car(1, math.nan, 0)]), "JSON"),
        (SceneSpec(ONE_CAR, [edge(9)] * (MAX_ROADS + 1)), "957 roads"),
        (SceneSpec(ONE_CAR, [edge(9, MAX_ROAD_POINTS + 1)]), "1747 points in road 0"),
        (SceneSpec(ONE_CAR, [edge(9, 1001)] * 11), "11000 road segments"),
        (SceneSpec(ONE_CAR, [RoadSpec("lane", [(0, 0)])]), "fewer than 2 points"),
        (SceneSpec(ONE_CAR, [RoadSpec("crosswalk", [(0, 0)] * 5)]), "needs 4 points"),
        (SceneSpec(ONE_CAR, [RoadSpec("river", [(0, 0)] * 2)]), "road type 'river'"),
    ),
)
def test_invalid_scenes(scene, message):
    worlds = load(twoScenes())
    before = worlds.state()
    with pytest.raises(ValueError, match=message):
        worlds.load([twoScenes()[0], scene])
    for a, b in zip(before, worlds.state()):  # the earlier scenes are still there
        assert torch.equal(a, b)


def test_no_scenes():
    with pytest.raises(ValueError, match="at least one scene"):
        GPUDriveWorlds().load([])


def test_wrong_shapes():
    worlds = load(twoScenes())
    with pytest.raises(ValueError, match="shape"):
        worlds.control(torch.zeros(3), zeros())
    with pytest.raises(ValueError, match="shape"):
        worlds.override(select(), zeros(), zeros(), zeros(2))


def test_scene_files_are_removed(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    worlds = load(twoScenes())
    worlds.load(twoScenes())
    assert not list(tmp_path.iterdir())
