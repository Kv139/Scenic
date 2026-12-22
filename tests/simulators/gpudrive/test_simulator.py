import json
import math
from pathlib import Path
import random
import runpy
import subprocess
import sys

import numpy as np
import pytest

try:
    import madrona_gpudrive
except ModuleNotFoundError:
    pytest.skip("GPUDrive package not installed", allow_module_level=True)

import shapely

from scenic.core.errors import InvalidScenarioError
from scenic.core.simulators import SimulationCreationError
from scenic.domains.driving.roads import Network
from scenic.gym.envs.scenic_gym import ScenicGymEnv
from scenic.simulators.gpudrive import GPUDriveSimulator, worlds as worlds_module
from scenic.simulators.gpudrive.roads import nearestRoads
from scenic.simulators.gpudrive.simulator import GPUDriveSimulation
from scenic.simulators.gpudrive.worlds import GPUDriveWorlds, SceneSpec
from scenic.simulators.newtonian import NewtonianSimulator
from scenic.simulators.newtonian.simulator import MAX_ACCELERATION, MAX_BRAKING
from tests.utils import compileScenic, sampleScene

# On a straight road in Town01 which leads north.
CAR = "new Car at (392, -200), facing 0"
PEDESTRIAN = "new Pedestrian at (392, -170), facing 0, with regionContainedIn None"
# Turns left past west, where GPUDrive's yaw jumps from pi to -pi.
PAST_HALF_TURN = """new Car at (392, -200), facing 85 deg, with regionContainedIn None,
    with speed 5, with behavior Keep(SetSteerAction(-0.5))"""

BEHAVIORS = """
behavior Do(*actions):
    for action in actions:
        take action

behavior Keep(*actions):
    while True:
        take actions
"""


@pytest.fixture(scope="module")
def town01(getAssetPath):
    return getAssetPath("maps/CARLA/Town01.xodr")


@pytest.fixture(scope="module")
def simulator(town01):
    return GPUDriveSimulator(Network.fromFile(town01))


@pytest.fixture
def compileScenario(town01):
    def compileScenario(code, map=town01, model="gpudrive.model"):
        header = f"""
param map = r'{map}'
param render = False
model scenic.simulators.{model}
"""
        return compileScenic(
            header + BEHAVIORS + code, removeIndentation=False, mode2D=True
        )

    return compileScenario


@pytest.fixture
def sample(compileScenario):
    def sample(*args):
        return sampleScene(compileScenario(*args), maxIterations=100)

    return sample


@pytest.fixture
def simulate(simulator, sample):
    def simulate(code, steps=10):
        return simulator.simulate(sample(code), maxSteps=steps)

    return simulate


def record(simulation, name):
    return [value for _, value in simulation.result.records[name]]


def test_state_is_read_from_gpudrive(simulator, sample):
    scene = sample(
        f"""
ego = {CAR}, with behavior Keep(SetThrottleAction(1), SetSteerAction(0.1))
new Car at (300, 2), facing -90 deg, with speed 5
{PEDESTRIAN}, with behavior Keep(SetWalkingSpeedAction(1))
"""
    )
    starts = [obj.position for obj in scene.objects]
    with simulator.simulateStepped(scene, maxSteps=30) as simulation:
        types = simulator.worlds._sim.info_tensor().to_torch()[0, :3, 4].tolist()
        vehicle = int(madrona_gpudrive.EntityType.Vehicle)
        assert types == [vehicle, vehicle, int(madrona_gpudrive.EntityType.Pedestrian)]
        while not simulation.result:
            state = simulator.worlds.state()
            assert len(simulation.objects) == 3
            for i, obj in enumerate(simulation.objects):
                assert obj.position[:2] == pytest.approx(state.position[0, i].tolist())
                assert obj.velocity[:2] == pytest.approx(state.velocity[0, i].tolist())
                assert obj.speed == pytest.approx(state.speed[0, i].item())
                turn = obj.heading + math.pi / 2 - state.yaw[0, i].item()
                assert math.remainder(turn, math.tau) == pytest.approx(0, abs=1e-5)
                assert obj.elevation == 0
            ends = [obj.position for obj in simulation.objects]
            simulation.advance()

    # x to the right and y ahead of each object
    moved = [end - start for start, end in zip(starts, ends)]
    assert moved[0].x > 1 and moved[0].y > 10
    assert tuple(moved[1]) == pytest.approx((15, 0, 0), abs=0.01)
    assert tuple(moved[2]) == pytest.approx((0, 3, 0), abs=0.01)


def test_throttle_and_brakes(simulate):
    simulation = simulate(
        f"""
ego = {CAR}, with behavior Do(
    SetThrottleAction(1),
    SetThrottleAction(0.5),
    SetBrakeAction(0.5),
    SetBrakeAction(0),
    (SetThrottleAction(0), SetHandBrakeAction(True)),
)
record ego.speed as Speed
"""
    )
    speeds = record(simulation, "Speed")
    changes = [(b - a) / 0.1 for a, b in zip(speeds, speeds[1:])]
    # The brakes win over the throttle, and all controls stay until changed.
    half = MAX_ACCELERATION / 2
    expected = [MAX_ACCELERATION, half, -MAX_BRAKING / 2, half, -MAX_BRAKING]
    assert changes[:5] == pytest.approx(expected, abs=1e-4)
    assert speeds[6:] == pytest.approx([0] * 5, abs=1e-5)


@pytest.mark.parametrize("steer", (-1, -0.3, 0.1, 0.8))
def test_steering_as_in_newtonian(simulate, steer):
    simulation = simulate(
        f"""
ego = {CAR}, with speed 3, with behavior Keep(SetSteerAction({steer}))
record ego.angularVelocity.z as Rate
record ego.angularSpeed as Speed
"""
    )
    rate = -3 * math.sin(steer * math.pi / 2) / 4.5  # to the left
    assert record(simulation, "Rate") == pytest.approx([0] + [rate] * 10, abs=1e-4)
    assert record(simulation, "Speed") == pytest.approx([0] + [abs(rate)] * 10, abs=1e-4)


def test_angular_speed_past_half_turn(simulate):
    """GPUDrive's yaw jumps from pi to -pi in the west."""
    simulation = simulate(
        f"""
ego = {PAST_HALF_TURN}
record ego.heading as Heading
record ego.angularVelocity.z as Rate
"""
    )
    headings = record(simulation, "Heading")
    assert headings[0] < math.pi / 2 < headings[-1]
    rate = 5 * math.sin(math.pi / 4) / 4.5
    assert record(simulation, "Rate")[1:] == pytest.approx([rate] * 10, abs=1e-4)


def test_orientation_past_half_turn(simulator, sample):
    """The simulation provides the orientation, and Scenic's angles follow from it."""
    assert GPUDriveSimulation.providesOrientation
    scene = sample(f"ego = {PAST_HALF_TURN}")
    yaws = []
    with simulator.simulateStepped(scene, maxSteps=10) as simulation:
        while not simulation.result:
            ego = simulation.objects[0]
            yaws.append(simulator.worlds.state().yaw[0, 0].item())
            turn = ego.heading + math.pi / 2 - yaws[-1]
            assert math.remainder(turn, math.tau) == pytest.approx(0, abs=1e-5)
            angles = ego.parentOrientation.globalToLocalAngles(ego.heading, 0, 0)
            assert (ego.yaw, ego.pitch, ego.roll) == pytest.approx(angles, abs=1e-9)
            simulation.advance()
    assert yaws[0] > 0 > yaws[-1]


def test_lane_following_as_in_newtonian(getAssetPath, sample):
    """Run 3 of 8 that were compared; turns at an intersection."""
    map = getAssetPath("maps/CARLA/Town05.xodr")
    network = Network.fromFile(map)
    centerlines = shapely.union_all(
        [lane.centerline.lineString for lane in network.lanes]
    )
    offsets = {}
    for model, simulator in (
        ("gpudrive.model", GPUDriveSimulator(network)),
        ("newtonian.driving_model", NewtonianSimulator()),
    ):
        scene = sample(
            """
ego = new Car at (-54.07616589573845, -112.73138807984951), facing 3.1001436119721966,
    with behavior FollowLaneBehavior(target_speed=8)
""",
            map,
            model,
        )
        random.seed(3)  # for the choice of turn
        trajectory = simulator.simulate(scene, maxSteps=300).result.trajectory
        points = shapely.points([state[0][:2] for state in trajectory])
        offsets[model] = shapely.distance(points, centerlines).mean()
    gpudrive, newtonian = offsets.values()
    assert gpudrive == pytest.approx(newtonian, abs=0.05)


def test_set_position_and_speed(simulate):
    """The time step follows the change, and the car then drives on from there."""
    simulation = simulate(
        f"""
ego = {CAR}, with speed 2, with behavior Do(
    SetPositionAction(Vector(392, -100)),
    SetSpeedAction(5),
    OffsetAction(Vector(0, 10)),
    SetVelocityAction(0, 3),
    SetThrottleAction(1),
)
record ego.position.y as Y
record ego.speed as Speed
record ego.velocity.y as Velocity
""",
        steps=6,
    )
    speeds = [2, 2, 5, 5, 3, 3.56, 4.12]
    y = [-200, -99.8, -99.3, -88.8, -88.5, -88.172, -87.788]
    assert record(simulation, "Speed") == pytest.approx(speeds, abs=1e-3)
    assert record(simulation, "Velocity") == pytest.approx(speeds, abs=1e-3)
    assert record(simulation, "Y") == pytest.approx(y, abs=1e-3)


def test_pedestrian(simulate):
    simulation = simulate(
        f"""
ego = {PEDESTRIAN}, with velocity (1, 0), with behavior Do(
    (),
    SetWalkingSpeedAction(2),
    SetWalkingDirectionAction(90 deg),
    (),
    SetWalkingSpeedAction(0),
    SetWalkingDirectionAction(0),
    SetWalkingSpeedAction(1),
    (SetWalkingSpeedAction(3), SetWalkingDirectionAction(180 deg)),
    SetPositionAction(Vector(0, 0)),
    SetVelocityAction(0, 1),
)
record ego.position as Position
record ego.heading as Heading
"""
    )
    positions = record(simulation, "Position")
    assert tuple(positions[9]) == pytest.approx((0, -0.3, 0), abs=1e-3)
    moves = [(b - a) * 10 for a, b in zip(positions, positions[1:])]
    del moves[8]
    expected = [(1, 0), (0, 2), (-2, 0), (-2, 0), (0, 0), (0, 0), (0, 1), (0, -3), (0, 1)]
    assert [x for move in moves for x in move[:2]] == pytest.approx(
        [x for move in expected for x in move], abs=1e-3
    )
    headings = [0, 0, 0, 90, 90, 90, 0, 0, 180, 180, 180]
    assert [
        math.cos(heading - math.radians(expected))
        for heading, expected in zip(record(simulation, "Heading"), headings)
    ] == pytest.approx([1] * 11)


def test_terminate_when(simulate):
    simulation = simulate(
        f"""
ego = {CAR}, with speed 10
terminate when ego.position.y > -195.5
""",
        steps=100,
    )
    assert simulation.currentTime == 5
    assert simulation.result.trajectory[-1][0].y == pytest.approx(-195, abs=1e-3)


@pytest.mark.parametrize(
    "code, flag, steps",
    (
        (
            "{CAR}, with speed 10\nnew Car at (392, -190), facing 0",
            "hitVehicle",
            range(7, 11),
        ),
        (
            "{CAR}, with speed 10\nnew Pedestrian at (392, -190), {FREE}",
            "hitOther",
            range(9, 11),
        ),
        (
            "new Car at (392, -200), facing 90 deg, with speed 10, {FREE}",
            "hitRoad",
            range(1, 4),
        ),
        (
            "new Pedestrian at (392, -190), {FREE}\n{CAR}, with speed 10",
            "hitVehicle",
            range(9, 11),
        ),
    ),
    ids=("car-car", "car-pedestrian", "car-road", "pedestrian-car"),
)
def test_require_no_collisions(simulate, code, flag, steps):
    """The steps follow from the distances and the size of GPUDrive's boxes."""
    code = "ego = " + code.format(CAR=CAR, FREE="with regionContainedIn None")
    flags = ("hitRoad", "hitVehicle", "hitOther")
    simulation = simulate(
        code + "".join(f"\nrecord ego.{name} as {name}" for name in flags)
    )
    for name in flags:
        expected = [name == flag and step in steps for step in range(11)]
        assert record(simulation, name) == expected
        rejected = simulate(code + f"\nrequire always not ego.{name}") is None
        assert rejected == (name == flag)


def test_flags_end_with_the_collision(simulate):
    simulation = simulate(
        f"""
ego = {CAR}, with speed 20
new Pedestrian at (392, -190), with regionContainedIn None
record ego.hitOther as Hit
record ego.speed as Speed
"""
    )
    hits = record(simulation, "Hit")
    # GPUDrive's boxes touch within 1.95 m. The car moves 2 m per step.
    assert hits == [step == 5 for step in range(11)]
    assert record(simulation, "Speed") == pytest.approx([20] * 11)  # not stopped


def test_several_simulations(simulator, sample):
    """One simulator runs the same scene again, and others, in the same GPUDrive."""
    code = f"ego = {CAR}, with behavior Do(SetThrottleAction(1), SetSpeedAction(3))"
    scene = sample(code)
    other = sample(
        f"ego = {PEDESTRIAN}, with speed 1\nnew Car at (300, 2), facing -90 deg"
    )
    trajectory = simulator.simulate(scene, maxSteps=10).result.trajectory
    gpudrive = simulator.worlds._sim
    positions = simulator.simulate(other, maxSteps=10).result.trajectory[-1]
    assert positions[0].y == pytest.approx(-169, abs=1e-3)
    assert tuple(positions[1]) == pytest.approx((300, 2, 0))
    assert simulator.simulate(scene, maxSteps=10).result.trajectory == trajectory
    assert simulator.worlds._sim is gpudrive


def test_roads_prepared_once(simulator, compileScenario, monkeypatch):
    """Scene files are as if each scene's roads were selected and converted anew."""
    files = []
    write = Path.write_text
    monkeypatch.setattr(
        Path, "write_text", lambda path, text: files.append(text) or write(path, text)
    )
    scenario = compileScenario("ego = new Car\nnew Car")
    for _ in range(5):
        scene = sampleScene(scenario, maxIterations=100)
        with simulator.simulateStepped(scene, maxSteps=1) as simulation:
            agents = simulation.agentSpecs
        positions = shapely.MultiPoint([agent.position for agent in agents])
        # Town01 has no crosswalks, so every road is a line.
        roads = sorted(
            simulator.roads,
            key=lambda road: shapely.LineString(road.points).distance(positions),
        )
        contents = worlds_module._toGPUDrive(SceneSpec(agents, roads))
        assert files == [json.dumps(contents, allow_nan=False)]
        files.clear()


@pytest.mark.parametrize(
    "code, message",
    (
        ("x = 1", "no agents"),
        (
            f"ego = {CAR}\nnew Object at (0, 0), with requireVisible False",
            "objects of type Object",
        ),
        ("ego = new NPCCar at (392, -200), facing 0", "objects of type NPCCar"),
        (
            "class Dog(DrivingObject, Walks):\n    pass\nego = new Dog at (392, -200)",
            "objects of type Dog",
        ),
        (f"ego = {CAR}, with speed -1", "backwards"),
        (
            "\n".join(
                f"new Car at (392, {-300 + 5 * i}), with regionContainedIn None"
                for i in range(65)
            ),
            "65 agents; GPUDrive allows 64",
        ),
    ),
    ids=("empty", "type", "NPCCar", "user class", "backwards", "too many"),
)
def test_unsupported_scenes(simulate, code, message):
    with pytest.raises(SimulationCreationError, match=message):
        simulate(code)
    assert simulate(f"ego = {CAR}")  # the next simulation isn't affected


def test_timestep(simulator, sample):
    scene = sample(f"ego = {CAR}")
    assert simulator.simulate(scene, maxSteps=1, timestep=0.1).timestep == 0.1
    assert simulator.simulate(scene, maxSteps=1).timestep == 0.1
    with pytest.raises(SimulationCreationError, match="timestep of 0.1 s, not 0.05"):
        simulator.simulate(scene, maxSteps=1, timestep=0.05)


@pytest.mark.parametrize("action", ("SetReverseAction(True)", "SetSpeedAction(-1)"))
def test_driving_backwards(simulate, action):
    with pytest.raises(InvalidScenarioError, match="backwards"):
        simulate(f"ego = {CAR}, with behavior Do({action})")
    assert simulate(f"ego = {CAR}, with behavior Do(SetReverseAction(False))")


def test_observations(simulator, sample):
    """Each object gets its own, from after the last time step."""
    scene = sample(
        f"""
ego = {CAR}, with speed 5, with goal (395, -150)
new Car at (392, -180), facing 0, with speed 8, with length 6, with goal new Point at (392, 0)
{PEDESTRIAN}, with speed 1, with length 0.5, with width 0.5
"""
    )
    with simulator.simulateStepped(scene, maxSteps=5) as simulation:
        while True:
            t = simulation.currentTime / 10
            ego, car, pedestrian = map(simulation.get_obs, simulation.objects)
            assert np.array_equal(simulation.get_obs(), ego)
            simulation.get_obs()[:] = 0  # changes only the caller's copy
            assert np.array_equal(simulation.get_obs(), ego)
            assert ego.shape == (2984,) and ego.dtype == np.float32
            # Speed, length, width, the goal ahead and to the left, and collisions.
            for observation, expected in (
                (ego, [0.05, 4.5, 2, 50 - 5 * t, -3, 0]),
                (car, [0.08, 6, 2, 180 - 8 * t, 0, 0]),
                (pedestrian, [0.01, 0.5, 0.5, 0, 0, 0]),
            ):
                scaled = observation[:6] * [1, 30 / 0.7, 15 / 0.7, 1000, 1000, 1]
                assert scaled == pytest.approx(expected, abs=1e-3)
            # The first other object that the ego observes: speed, and distance ahead
            assert ego[6:8] * [1, 1000] == pytest.approx([0.08, 20 + 3 * t], abs=1e-3)
            if simulation.result:
                break
            simulation.advance()
    assert simulation.currentTime == 5


def test_observing_a_long_straight(simulator, sample, town01):
    """The ego sees the road edge right next to it, which is straight for over 200 m."""
    with simulator.simulateStepped(
        sample("ego = new Car at (392, -100), facing 0"), maxSteps=1
    ) as simulation:
        pieces = simulation.get_obs()[6 + 63 * 6 :].reshape(200, 13)
        x, y, length, _, _, yaw = pieces[pieces[:, 7] == 1, :6].T  # only road edges
    center = np.stack((x, y), axis=1) * 1000
    half = np.stack((np.cos(yaw * 2 * np.pi), np.sin(yaw * 2 * np.pi)), axis=1)
    half *= length[:, None] * 100
    edges = shapely.linestrings(np.stack((center - half, center + half), axis=1))
    network = Network.fromFile(town01)
    drivable = network.drivableRegion.union(network.shoulderRegion).polygons
    expected = drivable.boundary.distance(shapely.Point(392, -100))
    seen = shapely.distance(edges, shapely.Point(0, 0)).min()
    assert seen == pytest.approx(expected, abs=0.1)


def test_actions(simulator, sample):
    """They move the ego as in GPUDriveWorlds, and nothing else."""
    code = f"""
ego = {CAR}, with speed 3,
    with behavior Keep(SetThrottleAction(1), SetPositionAction(Vector(0, 0)))
new Car at (300, 2), facing -90 deg, with speed 5, with behavior Keep(SetSteerAction(0.1))
"""
    scene = sample(code)
    expected = simulator.simulate(scene, maxSteps=20).result.trajectory
    with simulator.simulateStepped(scene, maxSteps=20) as simulation:
        worlds = GPUDriveWorlds()
        positions = [agent.position for agent in simulation.agentSpecs]
        roads = nearestRoads(simulator.roads, simulator.shapes, positions)
        worlds.load([SceneSpec(simulation.agentSpecs, roads)])
        for i in range(20):
            # Left first, then braking to a stop
            action = np.array([1.5, 0.2] if i < 10 else [-9, 0])
            simulation.actions = action
            simulation.advance()
            worlds.control([[action[0], 0]], [[action[1], 0]])
            worlds.step()
            state = worlds.state()
            ego, other = simulation.objects
            assert tuple(ego.position[:2]) == tuple(state.position[0, 0].tolist())
            assert ego.speed == state.speed[0, 0].item()
            assert other.position == expected[i + 1][1]
            if i == 9:
                assert ego.position.x < 391.5 and ego.speed == pytest.approx(4.5)
        assert ego.speed == pytest.approx(0, abs=1e-5)


def test_no_action(simulator, sample):
    """The behavior is in charge again."""
    scene = sample(f"ego = {CAR}, with behavior Keep(SetThrottleAction(1))")
    speeds = []
    with simulator.simulateStepped(scene, maxSteps=3) as simulation:
        for simulation.actions in ((0, 0), None, (0, 0)):
            simulation.advance()
            speeds.append(simulation.objects[0].speed)
    gain = MAX_ACCELERATION / 10
    assert speeds == pytest.approx([0, gain, gain], abs=1e-5)


@pytest.mark.parametrize(
    "code, action, error, message",
    (
        (CAR, 1, ValueError, "acceleration and a front wheel angle, not 1"),
        (CAR, (1, 0, 0), ValueError, "acceleration and a front wheel angle"),
        (CAR, (math.nan, 0), ValueError, "acceleration and a front wheel angle"),
        (PEDESTRIAN, (1, 0), InvalidScenarioError, "only vehicles"),
    ),
)
def test_invalid_actions(simulator, sample, code, action, error, message):
    with simulator.simulateStepped(sample(f"ego = {code}"), maxSteps=3) as simulation:
        simulation.actions = action
        with pytest.raises(error, match=message):
            simulation.advance()


def test_no_ego(simulator, sample):
    with simulator.simulateStepped(sample(CAR), maxSteps=3) as simulation:
        assert simulation.get_obs(simulation.objects[0]).any()
        with pytest.raises(InvalidScenarioError, match="no ego"):
            simulation.get_obs()
        simulation.actions = (0, 0)
        with pytest.raises(InvalidScenarioError, match="no ego"):
            simulation.advance()


@pytest.mark.parametrize(
    "goal",
    (
        "Uniform((1, 3), (2, 3))",
        "Uniform(new Point at (1, 3), new Point at (2, 3))",
        "(Range(1, 2), 3)",
        "Range(1, 2) @ 3",
    ),
)
def test_random_goal(sample, goal):
    goal = sample(f"ego = {CAR}, with goal {goal}").egoObject.goal
    assert 1 <= goal.x <= 2 and goal.y == 3


def test_invalid_goal(sample):
    with pytest.raises(TypeError, match='"goal" is not a vector'):
        sample(f"ego = {CAR}, with goal 5")


@pytest.fixture
def runEpisodes(simulator, compileScenario):
    def runEpisodes(code, count=1, **kwargs):
        """For each episode: observations, rewards, infos, and whether it was terminated."""
        env = ScenicGymEnv(
            compileScenario(code),
            simulator,
            get_obs=GPUDriveSimulation.get_obs,
            get_info=GPUDriveSimulation.get_info,
            get_reward=GPUDriveSimulation.get_reward,
            **kwargs,
        )
        for _ in range(count):
            observation, info = env.reset()
            steps = [(observation, 0, info)]
            terminated = truncated = False
            while not (terminated or truncated):
                observation, reward, terminated, truncated, info = env.step(None)
                steps.append((observation, reward, info))
            yield *zip(*steps), terminated

    return runEpisodes


@pytest.mark.parametrize(
    "code, rewards, flags",
    (
        (
            "new Car at (392, -190), facing 0\nterminate when ego.hitVehicle",
            [0] * 7 + [-0.5],
            {"hitVehicle": 7},
        ),
        (
            "new Pedestrian at (392, -190), with regionContainedIn None",
            [0] * 9 + [-0.5],
            {"hitOther": 9},
        ),
        (
            "ego.goal = Vector(392, -195.5)\nterminate when ego.goalReached",
            [0, 0, 0, 1],
            {"goalReached": 3},
        ),
        ("ego.goal = Vector(392, -195.5)", [0, 0, 0, 1] + [0] * 6, {"goalReached": 3}),
        (
            "ego.goal = Vector(392, -189.5)\nnew Pedestrian at (392, -190), "
            "with regionContainedIn None",
            [0] * 9 + [0.5],
            {"hitOther": 9, "goalReached": 9},
        ),
    ),
    ids=("collision", "time limit", "goal", "past the goal", "collision and goal"),
)
def test_rewards(runEpisodes, code, rewards, flags):
    """The last call to the environment's `step` ends the episode, and no time passes."""
    code = f"ego = {CAR}, with speed 10\n{code}"
    ((observations, actual, infos, terminated),) = runEpisodes(code, max_steps=10)
    assert terminated == ("terminate" in code)  # or truncated at the time limit
    assert list(actual) == rewards + [0]
    names = ("hitRoad", "hitVehicle", "hitOther", "goalReached")
    for step, info in enumerate(infos):
        assert info == {name: step >= flags.get(name, math.inf) for name in names}
    assert np.array_equal(observations[-1], observations[-2])
    assert not np.array_equal(observations[-2], observations[-3])
    collided = [observation[5] for observation in observations[-3:]]
    assert collided == [0] + [len(flags.keys() - {"goalReached"})] * 2


def test_reward_weights(simulator, sample):
    scene = sample(
        """
ego = new Car at (392, -200), facing 90 deg, with speed 1, with goal (392, -200),
    with regionContainedIn None
new Car at (392, -200), facing 0, with allowCollisions True
new Pedestrian at (392, -200), with allowCollisions True, with regionContainedIn None
new Car at (390, -160), facing 90 deg, with regionContainedIn None
"""
    )
    with simulator.simulateStepped(scene, maxSteps=3) as simulation:
        assert simulation.get_reward() == 0
        simulation.advance()
        assert simulation.get_reward() == 1 - 2 * 0.5
        weights = dict(collision_weight=10, goal_achieved_weight=3, off_road_weight=100)
        rewards = [simulation.get_reward(obj, **weights) for obj in simulation.objects]
        assert rewards == [23, 20, 10, 100]


def test_rejected_episodes(runEpisodes):
    code = f"""
ego = {CAR}, with speed Uniform(5, 15)
new Car at (392, -190), facing 0
require always not ego.hitVehicle
"""
    endings = []
    for observations, rewards, infos, terminated in runEpisodes(code, 20, max_steps=8):
        fast = observations[0][0] == pytest.approx(0.15)
        assert not terminated  # rejected, or at the time limit
        assert sum(rewards) == (-0.5 if fast else 0)
        assert ("rejected" in infos[-1]) == infos[-1]["hitVehicle"] == fast
        assert not any("rejected" in info for info in infos[:-1])
        assert len(rewards) == (7 if fast else 9)
        endings.append(fast)
    assert set(endings) == {True, False}


def test_policy_example(capsys):
    example = Path(__file__).parents[3] / "examples/gpudrive/policy.py"
    runpy.run_path(str(example))["main"](episodes=2)
    assert capsys.readouterr().out.count("total reward") == 2


def test_object_added_during_simulation(simulate):
    with pytest.raises(SimulationCreationError, match="add objects"):
        simulate(
            f"""
scenario Main():
    setup:
        ego = {CAR}
    compose:
        wait
        do Late()

scenario Late():
    setup:
        new Car at (392, -150), facing 0
"""
        )


def test_without_gpudrive(town01):
    """Scenarios still compile."""
    code = f"""
import sys
sys.modules["madrona_gpudrive"] = None
import pytest, scenic, scenic.simulators.gpudrive
from scenic.core.simulators import SimulatorInterfaceWarning
code = '''
param map = r"{town01}"
model scenic.simulators.gpudrive.model
ego = {CAR}
'''
with pytest.warns(SimulatorInterfaceWarning, match="GPUDrive is not installed"):
    scenario = scenic.scenarioFromString(code, mode2D=True)
scenario.generate()
with pytest.raises(RuntimeError, match="GPUDrive is required"):
    scenario.getSimulator()
"""
    subprocess.run([sys.executable, "-c", code], check=True)
