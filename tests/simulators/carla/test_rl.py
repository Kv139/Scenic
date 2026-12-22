import math
import time

import numpy as np
import pytest

try:
    import carla
except ModuleNotFoundError:
    pytest.skip("carla package not installed", allow_module_level=True)

from test_actions import getCarlaSimulator

from scenic.gym.envs.scenic_gym import ScenicGymEnv
from scenic.simulators.carla import CarlaSimulator
from tests.utils import compileScenic

# On a straight road in Town01 which leads north. The autopilot car starts behind.
SCENE = """
param map = r'{mapPath}'
param carla_map = '{town}'
model scenic.simulators.carla.model
{cars}
new Car at (392, -230), facing 0, with name 'autopilot',
    with blueprint 'vehicle.toyota.prius', with behavior AutopilotBehavior()
"""
THROTTLE = np.array([1, 0, 0], dtype=np.float32)


@pytest.fixture(scope="module")
def simulator(getCarlaSimulator):
    # No camera (render=False), so a server started with -nullrhi can run these tests
    simulator, town, mapPath = getCarlaSimulator("Town01", render=False, timestep=0.05)
    yield simulator, town, mapPath
    simulator.destroy()


def distances(simulator, cars, actions, steps=40):
    """How far each car moves in a ScenicGymEnv given the same actions at every step."""
    sim, town, mapPath = simulator
    scenario = compileScenic(
        SCENE.format(mapPath=mapPath, town=town, cars=cars), mode2D=True
    )
    env = ScenicGymEnv(
        scenario,
        sim,
        get_obs=lambda simulation: {str(obj): obj.position for obj in simulation.objects},
        get_info=lambda simulation: {},
        get_reward=lambda simulation: 0,
    )
    start, _ = env.reset()
    try:
        for _ in range(steps):
            end, _, terminated, truncated, _ = env.step(actions)
            assert not (terminated or truncated)
    finally:
        env.loop.close()  # destroys the cars
    return {
        name: math.hypot(end[name].x - start[name].x, end[name].y - start[name].y)
        for name in start
    }


def test_rl_skip_reload(simulator):
    sim, town, mapPath = simulator
    before = sim.world.get_map().name
    start = time.time()
    other = CarlaSimulator(map_path=mapPath, carla_map=town, render=False, timestep=0.05)
    print(
        f"second CarlaSimulator: {time.time() - start:.2f} s; "
        f"map {before} before, {other.world.get_map().name} after"
    )
    assert other.world.id == sim.world.id


def test_rl_one_car(simulator):
    moved = distances(
        simulator,
        "new RLCar at (392, -200), facing 0, with blueprint 'vehicle.toyota.prius', with name 'rl'",
        THROTTLE,
    )
    print(f"moved (m): {moved}")
    assert moved["rl"] > 5
    assert moved["autopilot"] > 1


def test_rl_two_cars(simulator):
    cars = """
new RLCar at (392, -190), facing 0, with blueprint 'vehicle.toyota.prius', with name 'front'
new RLCar at (392, -200), facing 0, with blueprint 'vehicle.toyota.prius', with name 'rear'
"""
    moved = distances(simulator, cars, {"front": THROTTLE})
    print(f"moved (m): {moved}")
    assert moved["front"] > 5
    assert moved["rear"] < 0.5
    assert moved["autopilot"] > 1


def test_rl_two_cars_one_array(simulator):
    cars = """
new RLCar at (392, -190), facing 0, with blueprint 'vehicle.toyota.prius', with name 'front'
new RLCar at (392, -200), facing 0, with blueprint 'vehicle.toyota.prius', with name 'rear'
"""
    with pytest.raises(RuntimeError, match="dict keyed by their names"):
        distances(simulator, cars, THROTTLE, steps=1)


def test_rl_unnamed_car_dict(simulator):
    with pytest.raises(RuntimeError, match="each RL car needs a name"):
        distances(
            simulator,
            "new RLCar at (392, -200), facing 0, with blueprint 'vehicle.toyota.prius'",
            {"rl": THROTTLE},
            steps=1,
        )
