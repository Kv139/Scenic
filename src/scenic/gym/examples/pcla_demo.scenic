"""Three kinds of driver in one CARLA scene; run it with pcla_demo.py (see README.md).

- the ego is driven by a PCLA agent (PCLABehavior);
- an RLCar is driven by the actions passed to ScenicGymEnv.step;
- the other cars use CARLA's autopilot (AutopilotBehavior).

The episode ends when the ego reaches its destination or hits another car.
"""

param map = localPath('../../../../assets/maps/CARLA/Town05.xodr')
param carla_map = 'Town05'
param timestep = 0.05   # 20 Hz: the rate PCLA's agents were trained at
param render = 0        # no camera, so CARLA can run without rendering
model scenic.simulators.carla.model

# A name from PCLA's agents.json: <agent>_<variant>[_seed]. CaRL uses no camera, so it runs
# on a CARLA server without rendering; most other agents need cameras and more GPU memory.
PCLA_AGENT = 'carl_carl_0'
ROUTE_LENGTH = 150           # meters, along the road
AUTOPILOT_CARS = 3

# 1. PCLA agent: drives the ego from a random lane to a point further along the road.
# Instead of destination=..., route=[point, ...] makes it pass through given points.
start = new OrientedPoint on Uniform(*network.lanes).centerline
destination = new OrientedPoint following roadDirection from start for ROUTE_LENGTH
require destination in road
ego = new Car at start, with name 'ego', with blueprint 'vehicle.tesla.model3',
    with behavior PCLABehavior(PCLA_AGENT, destination=destination)

# 2. RL car: takes the action given to env.step. For several RL cars, give each
# its own name; env.step then takes a dict {name: action}.
rlCar = new RLCar on visible road, with name 'rl'

# 3. Autopilot cars, near the ego.
others = [rlCar]
for i in range(AUTOPILOT_CARS):
    others.append(new Car on visible road, with name f'autopilot{i}',
        with behavior AutopilotBehavior())

require (distance from rlCar to ego) > 10
terminate when (distance from ego to destination) < 5 as 'reached destination'
terminate when any(ego.intersects(car) for car in others) as 'ego collided'
