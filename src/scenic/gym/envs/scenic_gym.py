from scenic.core.distributions import RejectionException
from scenic.core.dynamics import GuardViolation, RejectSimulationException
from scenic.core.simulators import Simulator, Simulation, TerminationType
from scenic.core.scenarios import Scenario
from scenic.core.utils import setSeed
import gymnasium as gym
from gymnasium import spaces
from typing import Callable

# How many scenes in a row may be rejected at their start before `reset` gives up
MAX_REJECTIONS = 1000

#TODO make ResetException
class ResetException(Exception):
    def __init__(self):
        super().__init__("Resetting")

class ScenicGymEnv(gym.Env):
    """
    verifai_sampler now not an argument added in here, but one specified int he Scenic program
    """
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4} # TODO placeholder, add simulator-specific entries
    
    def __init__(self, 
                 scenario : Scenario,
                 simulator : Simulator,
                 get_obs : callable,
                 get_info : callable,
                 get_reward : callable,
                 render_mode=None, 
                 max_steps = 1000,
                 observation_space : spaces.Dict = spaces.Dict(),
                 action_space : spaces.Dict = spaces.Dict(),
                 record_scenic_sim_results : bool = True,
                 feedback_fn : callable = lambda x: x,
                 batch_size=0): # empty string means just pure scenic???

        assert render_mode is None or render_mode in self.metadata["render_modes"]

        self.observation_space = observation_space
        self.action_space = action_space
        self.render_mode = render_mode
        self.max_steps = max_steps - 1 # FIXME, what was this about again?
        self.simulator = simulator
        self.scenario = scenario
        self.simulation_results = []

        self.feedback_result = None
        self.loop = None
        self.record_scenic_sim_results = record_scenic_sim_results
        self.feedback_fn = feedback_fn

        self.get_obs = get_obs
        self.get_info = get_info
        self.get_reward = get_reward

        assert batch_size >= 0
        self.batch_size = batch_size

    def _make_run_loop(self):
        rejections = 0
        while True:
            try:
                if self.batch_size == 0:
                    scene, _ = self.scenario.generate(feedback=self.feedback_result)
                else:
                    scene, _ = self.scenario.generateBatch(self.batch_size)

                with self.simulator.simulateStepped(scene, maxSteps=self.max_steps) as simulation:
                    rejections = 0
                    # this first block before the while loop is for the first reset call
                    done = lambda: not (simulation.result is None)
                    observation = self.get_obs(simulation)
                    info = self.get_info(simulation)
                    actions = yield observation, info
                    simulation.actions = actions # TODO add action dict to simulation interfaces

                    while not done():
                        # Probably good that we advance first before any action is set.
                        # this is consistent with how reset works
                        try:
                            simulation.advance()
                        except (RejectSimulationException, RejectionException, GuardViolation) as e:
                            # the scenario didn't end by itself, so this is a truncation
                            self.feedback_result = None
                            observation = self.get_obs(simulation)
                            info = dict(self.get_info(simulation) or {}, rejected=str(e))
                            reward = self.get_reward(simulation)
                            simulation.cleanup()
                            yield observation, reward, False, True, info
                            break
                        observation = self.get_obs(simulation)
                        info = self.get_info(simulation)
                        reward = self.get_reward(simulation)

                        if done():
                            self.feedback_result = self.feedback_fn(simulation.result)
                            if self.record_scenic_sim_results:
                                self.simulation_results.append(simulation.result)
                            # simulation.destroy() # FIXME...might redundant?
                            # a time limit is a truncation; the scenario ending by itself is a termination
                            timeLimit = simulation.result.terminationType is TerminationType.timeLimit
                            actions = yield observation, reward, not timeLimit, timeLimit, info
                            break # a little unclean right here

                        actions = yield observation, reward, done(), done(), info
                        simulation.actions = actions # TODO add action dict to simulation interfaces
   
            except ResetException:
                continue
            except (RejectSimulationException, GuardViolation):
                # rejected before the first step, so try another scene
                rejections += 1
                if rejections == MAX_REJECTIONS:
                    raise

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            setSeed(seed) # before the next scene is sampled
        if self.loop is None:
            self.loop = self._make_run_loop()
            observation, info = next(self.loop) # not doing self.scene.send(action) just yet
        else:
            observation, info = self.loop.throw(ResetException())


        return observation, info
        
    def step(self, action):
        assert not (self.loop is None), "self.loop is None, have you called reset()?"

        observation, reward, terminated, truncated, info = self.loop.send(action)
        return observation, reward, terminated, truncated, info

    def render(self): # TODO figure out if this function has to be implemented here or if super() has default implementation
        """
        likely just going to be something like simulation.render() or something
        """
        # FIXME for one project only...also a bit hacky...
        # self.env.render()
        pass

    def close(self):
        self.simulator.destroy()

