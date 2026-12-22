import pytest

pytest.importorskip("gym")
pytest.importorskip("gymnasium")

from scenic.core.dynamics import PreconditionViolation
from scenic.gym.envs import scenic_gym
from scenic.gym.envs.scenic_gym import ScenicGymEnv
from scenic.simulators.newtonian import NewtonianSimulator
from tests.utils import compileScenic


def makeEnv(code, get_info=lambda simulation: None):
    code = f"model scenic.simulators.newtonian.model\n{code}"
    return ScenicGymEnv(
        compileScenic(code, removeIndentation=False),
        NewtonianSimulator(),
        get_obs=lambda simulation: simulation.objects[0].position.y,
        get_info=get_info,
        get_reward=lambda simulation: simulation.currentTime,
        max_steps=10,
    )


def finishEpisode(env):
    """Returns the number of calls to `step`, and the result of the last one."""
    steps = 0
    while True:
        result = env.step(None)
        steps += 1
        if result[2] or result[3]:
            return steps, result


def episode(env, seed=None):
    """Returns the results of `reset` and of each call to `step`."""
    results = [env.reset(seed=seed)]
    while len(results) == 1 or not (results[-1][2] or results[-1][3]):
        results.append(env.step(None))
    return results


@pytest.mark.parametrize("info", (None, {"key": 1}))
def test_rejected_simulation(info):
    """It truncates the episode, and the environment can be used again."""
    env = makeEnv(
        """
ego = new Object with velocity (0, Uniform(1, 2), 0)
require always ego.position.y < 1.15
""",
        get_info=lambda simulation: info,
    )
    endings = set()
    for episode in range(20):
        assert env.reset() == (0, info)
        steps, (position, reward, terminated, truncated, lastInfo) = finishEpisode(env)
        endings.add(steps)
        if steps == 7:
            # Rejected after 6 time steps, with the objects still where they were
            assert (terminated, truncated) == (False, True)
            assert (position, reward) == (pytest.approx(1.2), 6)
            assert lastInfo == {**(info or {}), "rejected": "requirement on line 4"}
        else:
            # At the time limit
            assert (terminated, truncated) == (False, True) and lastInfo == info
    assert endings == {7, 10}


@pytest.mark.parametrize("steps", (3, 9))
def test_scenario_ends_by_itself(steps):
    """It terminates the episode, also on the last step (9), where the time limit would end it."""
    env = makeEnv(f"ego = new Object\nterminate after {steps} steps")
    env.reset()
    calls, result = finishEpisode(env)
    assert calls == steps + 1
    assert result[2:4] == (True, False)


def test_simulation_after_a_rejected_one():
    """The rejected one is over, even if the environment isn't reset."""
    env = makeEnv(
        "ego = new Object with velocity (0, 2, 0)\nrequire always ego.position.y < 1"
    )
    env.reset()
    assert not finishEpisode(env)[1][2]
    scene = compileScenic("ego = new Object").generate()[0]
    assert env.simulator.simulate(scene, maxSteps=1)


def test_rejected_at_the_start():
    """Another scene is used."""
    env = makeEnv(
        """
behavior Wait():
    precondition: self.width > 1
    while True:
        wait
ego = new Object with width Uniform(1, 2), with behavior Wait()
""",
        get_info=lambda simulation: {"width": simulation.objects[0].width},
    )
    for episode in range(20):
        assert env.reset()[1] == {"width": 2}
        finishEpisode(env)


def test_always_rejected_at_the_start(monkeypatch):
    """Resetting gives up after too many rejections in a row."""
    monkeypatch.setattr(scenic_gym, "MAX_REJECTIONS", 3)
    env = makeEnv(
        """
import itertools
starts = itertools.count(1)
behavior Wait():
    precondition: next(starts) in (3, 6)
    while True:
        wait
ego = new Object with behavior Wait()
"""
    )
    for episode in range(2):
        env.reset()
        finishEpisode(env)
    with pytest.raises(PreconditionViolation):
        env.reset()


def test_reset_with_seed():
    """The same seed gives the same episode; no seed continues the random sequence."""
    code = "ego = new Object at (0, Range(0, 1)), with velocity (0, Range(1, 2), 0)"
    env = makeEnv(code)
    first = episode(env, seed=1)
    assert episode(env, seed=1) == first
    assert episode(makeEnv(code), seed=1) == first
    assert episode(env)[0] != first[0]
    assert episode(env, seed=2)[0] != first[0]


def test_reset_with_seed_after_any_episode():
    """Seeding doesn't depend on how the last episode ended."""
    env = makeEnv(
        """
ego = new Object at (0, Range(0, 1)), with velocity (0, 1, 0)
require always ego.position.y < 1.5
"""
    )
    seeds = range(10)
    forward = {seed: episode(env, seed) for seed in seeds}
    backward = {seed: episode(env, seed) for seed in reversed(seeds)}
    assert forward == backward
    rejected = ["rejected" in (results[-1][4] or {}) for results in forward.values()]
    assert any(rejected) and not all(rejected)
