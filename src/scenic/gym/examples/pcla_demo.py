"""Run pcla_demo.scenic as a gym environment: a PCLA agent, an RL car and autopilot cars in CARLA.

See README.md for what it needs and how to run it.
"""

import os

from gymnasium import spaces
import numpy as np

import scenic
from scenic.gym import ScenicGymEnv

EPISODES = 3
MAX_STEPS = 2400  # 120 s at the scene's 20 Hz


def get_obs(simulation):
    """Each car's position and speed, keyed by its name."""
    return {
        car.name: np.array([car.position.x, car.position.y, car.speed])
        for car in simulation.objects
    }


def get_reward(simulation):
    """The RL car's progress: how far it moved in this step."""
    rlCar = next(car for car in simulation.objects if car.name == "rl")
    return rlCar.speed * simulation.timestep


def get_info(simulation):
    """Why the episode ended, once it has."""
    return {"ended": simulation.result and simulation.result.terminationReason}


def policy(observation):
    """Placeholder for your RL policy: gentle throttle, straight ahead."""
    return np.array([0.4, 0.0, 0.0], dtype=np.float32)  # [throttle, steer, brake]


def main():
    scenario = scenic.scenarioFromFile(
        os.path.join(os.path.dirname(__file__), "pcla_demo.scenic"), mode2D=True
    )
    env = ScenicGymEnv(
        scenario,
        scenario.getSimulator(),  # a CarlaSimulator, from the scene's parameters
        get_obs,
        get_info,
        get_reward,
        max_steps=MAX_STEPS,
        # The RL car's [throttle, steer, brake]. With several RL cars, use a
        # spaces.Dict of these keyed by the cars' names, and pass dicts to env.step.
        action_space=spaces.Box(
            np.array([0, -1, 0]), np.array([1, 1, 1]), dtype=np.float32
        ),
    )
    try:
        for episode in range(1, EPISODES + 1):
            # reset samples a new scene from pcla_demo.scenic and creates its cars.
            # The PCLA agent's weights load once, on the first episode's first step.
            observation, info = env.reset()
            start = last = observation
            egoDistance, steps, done = 0.0, 0, False
            while not done:
                observation, reward, terminated, truncated, info = env.step(
                    policy(observation)
                )
                steps += 1
                done = terminated or truncated
                # After clean-up, the last step's obs and reward use the cars' start state
                if not done:
                    egoDistance += np.linalg.norm(
                        observation["ego"][:2] - last["ego"][:2]
                    )
                    last = observation
            moved = {
                name: round(float(np.linalg.norm(obs[:2] - start[name][:2])), 1)
                for name, obs in last.items()
            }
            print(
                f"episode {episode}: {steps} steps, the ego drove {egoDistance:.1f} m, "
                f"ended: {info['ended']}; distance from start (m): {moved}"
            )
    finally:
        if env.loop is not None:
            env.loop.close()  # ends an interrupted episode, destroying its cars
        env.close()  # puts CARLA back in asynchronous mode


if __name__ == "__main__":
    main()
