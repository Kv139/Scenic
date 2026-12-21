"""Conversions between Scenic and GPUDrive, and other helpers for the simulator."""

import math

import numpy

from scenic.domains.driving.actions import Steers, Walks
from scenic.simulators.gpudrive.worlds import AgentType
from scenic.simulators.newtonian.simulator import MAX_ACCELERATION, MAX_BRAKING


def gpudriveAgentType(obj):
    """The `AgentType` of a Scenic object, or `None` if GPUDrive doesn't support it."""
    if not hasattr(obj, "_overridden"):  # not of this interface's classes, e.g. NPCCar
        return None
    if isinstance(obj, Steers):
        return AgentType.VEHICLE
    if isinstance(obj, Walks):
        return AgentType.PEDESTRIAN
    return None


def scenicToGPUDriveYaw(heading):
    """Convert a heading from 0 = north to 0 = east."""
    return heading + math.pi / 2


def gpudriveToScenicHeading(yaw):
    return yaw - math.pi / 2


def isBackward(obj):
    return obj.velocity.rotatedBy(-obj.heading).y < -1e-6  # allowing for rounding


def vehicleControls(obj):
    """Acceleration and front wheel angle for a vehicle's throttle, brakes and steering."""
    brake = max(obj._brake, obj._handbrake)
    if brake > 0:
        acceleration = -brake * MAX_BRAKING
    else:
        acceleration = obj._throttle * MAX_ACCELERATION

    # The Newtonian simulator turns by `curvature` / length per meter. GPUDrive turns by
    # cos(atan(tan(angle) / 2)) * tan(angle) / length; solve that for the angle.
    curvature = -math.sin(obj._steering * math.pi / 2)
    angle = math.atan(curvature / math.sqrt(1 - curvature**2 / 4))
    return acceleration, angle


def policyControls(actions):
    """Check the actions of a policy: an acceleration and a front wheel angle."""
    controls = numpy.asarray(actions, dtype=float)
    if controls.shape != (2,) or not numpy.isfinite(controls).all():
        raise ValueError(
            f"actions must be an acceleration and a front wheel angle, not {actions}"
        )
    return controls.tolist()
