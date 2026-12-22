"""Simulator interface for GPUDrive."""

from scenic.core.geometry import normalizeAngle
from scenic.core.simulators import InvalidScenarioError, SimulationCreationError
from scenic.core.vectors import Orientation, Vector
from scenic.domains.driving.simulators import DrivingSimulation, DrivingSimulator
from scenic.simulators.gpudrive.roads import nearestRoads, roadsFromNetwork, roadShapes
from scenic.simulators.gpudrive.utils import (
    gpudriveAgentType,
    gpudriveToScenicHeading,
    isBackward,
    policyControls,
    scenicToGPUDriveYaw,
    vehicleControls,
)
from scenic.simulators.gpudrive.worlds import (
    TIMESTEP,
    AgentSpec,
    AgentType,
    GPUDriveWorlds,
    SceneSpec,
    State,
)
from scenic.simulators.newtonian.simulator import NewtonianSimulation


class GPUDriveSimulator(DrivingSimulator):
    """Implementation of `Simulator` for GPUDrive.

    Reuse it for as many simulations as possible: GPUDrive doesn't free all of its
    memory.

    Args:
        network (Network): road network to simulate.
    """

    def __init__(self, network):
        super().__init__()
        self.roads = roadsFromNetwork(network)
        self.shapes = roadShapes(self.roads)
        self.worlds = GPUDriveWorlds()

    def createSimulation(self, scene, *, timestep, **kwargs):
        if timestep not in (None, TIMESTEP):
            raise SimulationCreationError(
                f"GPUDrive only supports a timestep of {TIMESTEP} s, not {timestep}"
            )
        return GPUDriveSimulation(scene, self.worlds, self.roads, self.shapes, **kwargs)


class GPUDriveSimulation(DrivingSimulation):
    """Implementation of `Simulation` for GPUDrive.

    Cars respond to controls as in the Newtonian simulator, so they use its controllers.

    Attributes:
        actions: Acceleration (m/s²) and front wheel angle (radians, left is positive) of
            the ego, a vehicle, for the next time steps. They replace what its behavior
            does. If `None`, the behavior is in charge.
    """

    providesOrientation = True

    def __init__(self, scene, worlds, roads, shapes, **kwargs):
        self.worlds = worlds
        self.roads = roads
        self.shapes = shapes
        self.agentSpecs = []
        self.state = None
        self.actions = None
        self.stepped = False
        try:
            super().__init__(scene, timestep=TIMESTEP, **kwargs)
        except SimulationCreationError:
            # Scenic only does this for rejections. Without it, no other simulation
            # could run afterwards.
            self.cleanup()
            raise

    def setup(self):
        super().setup()
        positions = [agent.position for agent in self.agentSpecs]
        scene = SceneSpec(
            self.agentSpecs, nearestRoads(self.roads, self.shapes, positions)
        )
        try:
            self.worlds.load([scene])
        except ValueError as e:
            raise SimulationCreationError(str(e)) from e
        self.readState()

    def createObjectInSimulator(self, obj):
        if self.state:
            raise SimulationCreationError(
                f"GPUDrive can't add objects during a simulation: {obj}"
            )
        agentType = gpudriveAgentType(obj)
        if not agentType:
            raise SimulationCreationError(
                f"GPUDrive doesn't support objects of type {type(obj).__name__}: {obj}"
            )
        if agentType is AgentType.VEHICLE and isBackward(obj):
            raise SimulationCreationError(f"GPUDrive can't drive backwards: {obj}")
        self.agentSpecs.append(
            AgentSpec(
                id=len(self.agentSpecs),
                type=agentType,
                position=(obj.position.x, obj.position.y),
                yaw=scenicToGPUDriveYaw(obj.heading),
                velocity=(obj.velocity.x, obj.velocity.y),
                length=obj.length,
                width=obj.width,
                height=obj.height,
                goal=obj.goal and (obj.goal.x, obj.goal.y),
            )
        )

    def advance(self):
        # get_reward gives 0 if this call only ends the simulation, without a step.
        self.stepped = False
        return super().advance()

    def step(self):
        controls = []
        targets = []
        for obj, agent in zip(self.objects, self.agentSpecs):
            isVehicle = agent.type is AgentType.VEHICLE
            controls.append(vehicleControls(obj) if isVehicle else (0, 0))
            if isVehicle and isBackward(obj):
                raise InvalidScenarioError(f"GPUDrive can't drive backwards: {obj}")
            # GPUDrive would move pedestrians like cars, so they are always overridden.
            mask = obj._overridden or not isVehicle
            position = obj.position + obj.velocity * TIMESTEP
            yaw = scenicToGPUDriveYaw(obj.heading)
            targets.append((mask, position[:2], yaw, obj.velocity[:2]))
            obj._overridden = False

        if self.actions is not None:
            ego = self.indexOf(None)
            if self.agentSpecs[ego].type is not AgentType.VEHICLE:
                raise InvalidScenarioError("only vehicles can be driven by actions")
            controls[ego] = policyControls(self.actions)
            targets[ego] = (False, *targets[ego][1:])

        # The first dimension is the world, of which there is only one.
        self.worlds.control(*([values] for values in zip(*controls)))
        self.worlds.override(*([values] for values in zip(*targets)))
        self.worlds.step()
        self.readState()
        self.stepped = True

    def readState(self):
        """Read the state of all objects at once, for `getProperties`."""
        state = State(*(values[0].tolist() for values in self.worlds.state()))
        # There is no earlier state at the start, where nothing has turned yet.
        self.lastState = self.state or state
        self.state = state
        self.observations = self.worlds.observations()[0].numpy()

    def indexOf(self, obj):
        """The index of an object, or of the ego if it is `None`."""
        if obj is None:
            obj = self.scene.egoObject
            if obj is None:
                raise InvalidScenarioError("the scenario has no ego")
        return self.objects.index(obj)

    # These also work after the simulation has ended, when the objects have been reset.

    def get_obs(self, obj=None):
        """What an object (by default the ego) observes, as in GPUDrive's environment."""
        return self.observations[self.indexOf(obj)].copy()

    def get_reward(
        self,
        obj=None,
        *,
        collision_weight=-0.5,
        goal_achieved_weight=1.0,
        off_road_weight=-0.5,
    ):
        """The reward of an object (by default the ego) for the last call to `advance`.

        This is GPUDrive's weighted combination, but a goal only counts when it is first
        reached. It is 0 if the call ended the simulation, as no time has passed then.
        """
        i = self.indexOf(obj)
        if not self.stepped:
            return 0.0
        state = self.state
        return (
            collision_weight * (state.hit_vehicle[i] + state.hit_other[i])
            + goal_achieved_weight
            * (state.reached_goal[i] and not self.lastState.reached_goal[i])
            + off_road_weight * state.hit_road[i]
        )

    def get_info(self, obj=None):
        """What an object (by default the ego) hit, and whether it has reached its goal."""
        i = self.indexOf(obj)
        return dict(
            hitRoad=self.state.hit_road[i],
            hitVehicle=self.state.hit_vehicle[i],
            hitOther=self.state.hit_other[i],
            goalReached=self.state.reached_goal[i],
        )

    def getProperties(self, obj, properties):
        i = self.objects.index(obj)
        x, y = self.state.position[i]
        heading = gpudriveToScenicHeading(self.state.yaw[i])
        turn = normalizeAngle(self.state.yaw[i] - self.lastState.yaw[i])
        return dict(
            position=Vector(x, y, obj.position.z),
            elevation=obj.position.z,
            orientation=Orientation._fromHeading(heading),
            velocity=Vector(*self.state.velocity[i]),
            speed=self.state.speed[i],
            angularVelocity=Vector(0, 0, turn / TIMESTEP),
            angularSpeed=abs(turn) / TIMESTEP,
            **self.get_info(obj),
        )

    getLaneFollowingControllers = NewtonianSimulation.getLaneFollowingControllers
    getTurningControllers = NewtonianSimulation.getTurningControllers
    getLaneChangingControllers = NewtonianSimulation.getLaneChangingControllers
