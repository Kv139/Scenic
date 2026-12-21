"""Drive the ego vehicle of a Scenic scenario with a policy, through ScenicGymEnv.

To run this file:
    python examples/gpudrive/policy.py
"""

from pathlib import Path

from gymnasium.spaces import Box
import numpy as np

import scenic
from scenic.gym.envs.scenic_gym import ScenicGymEnv
from scenic.simulators.gpudrive.simulator import GPUDriveSimulation


def policy(observation):
    """Drive towards the goal at up to 8 m/s. A trained policy would go here."""
    speed = observation[0] * 100
    goal = observation[3:5] * 1000  # meters ahead and to the left
    return np.array([8 - speed, np.arctan2(goal[1], goal[0])]).clip([-4, -0.6], [4, 0.6])


def main(episodes=3):
    scenario = scenic.scenarioFromFile(
        Path(__file__).with_name("driveToGoal.scenic"), mode2D=True
    )
    env = ScenicGymEnv(
        scenario,
        scenario.getSimulator(),
        get_obs=GPUDriveSimulation.get_obs,
        get_info=GPUDriveSimulation.get_info,
        get_reward=GPUDriveSimulation.get_reward,
        observation_space=Box(-np.inf, np.inf, shape=(2984,), dtype=np.float32),
        # Acceleration in m/s^2, and angle of the front wheels in radians
        action_space=Box(np.float32([-4, -0.6]), np.float32([4, 0.6])),
        max_steps=200,
    )
    for episode in range(episodes):
        observation, info = env.reset()
        total = steps = 0
        ended = False
        while not ended:
            action = policy(observation)
            observation, reward, terminated, truncated, info = env.step(action)
            total += reward
            steps += 1
            ended = terminated or truncated
        print(f"Episode {episode}: {steps} steps, total reward {total}, {info}")
    env.close()


if __name__ == "__main__":
    main()
