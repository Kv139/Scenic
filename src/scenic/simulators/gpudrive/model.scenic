"""Scenic world model for traffic scenarios in GPUDrive.

The model implements the basic :obj:`~scenic.domains.driving.model.Car` and `Pedestrian`
classes from the :obj:`scenic.domains.driving` domain, and supports its actions and
behaviors. A path to a map file for the scenario should be provided as the ``map`` global
parameter; see the driving domain's documentation for details.

Limits of GPUDrive:

    * Time steps are 0.1 seconds.
    * There can be at most 64 objects, and none can be added during a simulation.
    * Cars can't reverse.
"""

from scenic.domains.driving.model import *

from scenic.core.distributions import needsSampling
from scenic.core.errors import InvalidScenarioError
from scenic.core.type_support import toVector

try:
    from scenic.simulators.gpudrive.simulator import GPUDriveSimulator
except ModuleNotFoundError:
    # for convenience when testing without the GPUDrive package
    from scenic.core.simulators import SimulatorInterfaceWarning
    import warnings
    warnings.warn('GPUDrive is not installed; will not be able to run dynamic simulations',
                  SimulatorInterfaceWarning)

    def GPUDriveSimulator(*args, **kwargs):
        """Dummy simulator to allow compilation without GPUDrive.

        :meta private:
        """
        raise RuntimeError('GPUDrive is required to run simulations from this scenario')

simulator GPUDriveSimulator(network)

class GPUDriveActor(DrivingObject):
    """Abstract class for GPUDrive objects.

    The ``hit`` properties say what the object hit in the last time step. Collisions have
    no other effect. GPUDrive checks them with boxes of 70% of the objects' size.

    Properties:
        hitRoad (bool; dynamic): Whether a vehicle is across the outer edge of the road
            and its shoulder. Leaving the lane doesn't count, nor does being entirely off
            the road. Always false for pedestrians.
        hitVehicle (bool; dynamic): Whether the object hit a vehicle.
        hitOther (bool; dynamic): Whether the object hit a pedestrian.
        goal (`Vector`): Where the object should go, for reinforcement learning. Optional;
            behaviors ignore it.
        goalReached (bool; dynamic): Whether the object's center has come within 2 m of
            its goal, in the last time step or before.
    """
    hitRoad[dynamic]: False
    hitVehicle[dynamic]: False
    hitOther[dynamic]: False
    goal: None
    goalReached[dynamic]: False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # A random goal is converted once it is sampled, which creates the object again.
        if self.goal is not None and not needsSampling(self.goal):
            self.goal = toVector(self.goal, '"goal" is not a vector')
        self._overridden = False

    # Scenic's actions call these methods, e.g. SetPositionAction. As GPUDrive moves cars by
    # itself, `_overridden` tells the simulator to place the object there in the next step.

    def setPosition(self, pos, elevation):
        self.position = toVector(pos)
        self._overridden = True

    def setVelocity(self, vel):
        self.velocity = toVector(vel)
        self._overridden = True

class Vehicle(Vehicle, GPUDriveActor, Steers):
    """A vehicle.

    Throttle, brakes and steering have no effect in time steps where the position,
    velocity or speed is set.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._throttle = 0
        self._steering = 0
        self._brake = 0
        self._handbrake = False

    def setThrottle(self, throttle):
        self._throttle = throttle

    def setSteering(self, steering):
        self._steering = steering

    def setBraking(self, braking):
        self._brake = braking

    def setHandbrake(self, handbrake):
        self._handbrake = handbrake

    def setReverse(self, reverse):
        if reverse:
            raise InvalidScenarioError(f"GPUDrive can't drive backwards: {self}")

class Car(Vehicle):
    @property
    def isCar(self):
        return True

class Pedestrian(Pedestrian, GPUDriveActor, Walks):
    """A pedestrian, who walks in the direction it faces unless its velocity is set.

    Setting the walking direction also turns the pedestrian.
    """

    def setWalkingDirection(self, heading):
        self.heading = heading
        self.setWalkingSpeed(self.velocity.norm())

    def setWalkingSpeed(self, speed):
        self.setVelocity(Vector(0, speed).rotatedBy(self.heading))
