""" Scenario Description
The ego vehicle should drive to a point further down its lane, behind a slower car.
It has no behavior: policy.py drives it.
"""

param map = localPath('../../assets/maps/CARLA/Town05.xodr')
model scenic.simulators.gpudrive.model

start = new OrientedPoint on Uniform(*network.lanes).centerline
ego = new Car at start,
    with goal new OrientedPoint following roadDirection from start for Range(30, 50)

new Car following roadDirection from start for Range(12, 20),
    with behavior FollowLaneBehavior(target_speed=6)

require (distance to intersection) > 60

# With a requirement instead, a collision would count as a truncated episode, not as its end.
terminate when ego.goalReached or ego.hitRoad or ego.hitVehicle or ego.hitOther
