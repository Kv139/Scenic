""" Scenario Description
A pedestrian crosses the road. The ego vehicle and the car behind it brake, then drive on.

To run this file:
    scenic examples/gpudrive/pedestrianCrossing.scenic --2d --simulate --count 1 --show-records
"""

param map = localPath('../../assets/maps/CARLA/Town01.xodr')
model scenic.simulators.gpudrive.model

behavior DriveAndYield():
    try:
        do FollowLaneBehavior(target_speed=8)
    interrupt when withinDistanceToAnyPedestrians(self, 12):
        take SetThrottleAction(0), SetBrakeAction(1)

behavior CrossRoad(speed):
    while (distance from self to ego) > 20:
        wait
    take SetWalkingSpeedAction(speed)   # keeps walking in the direction it faces

ego = new Car with behavior DriveAndYield()
new Car following roadDirection from ego for -12,
    with behavior DriveAvoidingCollisions(target_speed=8, avoidance_threshold=10)

spot = new OrientedPoint following roadDirection from ego for Range(30, 40)
new Pedestrian right of spot by 3.5,
    facing 90 deg relative to spot,
    with behavior CrossRoad(Range(1, 2))

require (distance from ego to intersection) > 60

# GPUDrive only reports collisions, so a requirement has to reject them.
require always not (ego.hitRoad or ego.hitVehicle or ego.hitOther)
# The ego's center stays on the lanes (of either direction) and off the shoulder.
require always ego.position in road

record ego.speed as EgoSpeed
terminate after 20 seconds
