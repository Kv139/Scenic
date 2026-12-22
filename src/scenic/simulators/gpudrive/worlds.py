"""Running scenes in GPUDrive, one per world and any number of worlds at once.

This layer is independent of Scenic, and follows GPUDrive's conventions: SI units,
yaw 0 along +x, angles in radians and positive to the left.
"""

from collections.abc import Sequence
from dataclasses import dataclass
import enum
from functools import cached_property
import json
from pathlib import Path
import tempfile
from typing import NamedTuple, Optional

from gpudrive.datatypes.observation import LocalEgoState, PartnerObs
from gpudrive.datatypes.roadgraph import LocalRoadGraphPoints
import madrona_gpudrive
import torch

TIMESTEP = 0.1  # fixed by GPUDrive

# GPUDrive silently drops or misreads whatever exceeds these limits (the first two are
# MAX_ROADS and MAX_GEOMETRY in its src/init.hpp, which it doesn't export).
MAX_ROADS = 956
MAX_ROAD_POINTS = 1746
MAX_ROAD_SEGMENTS = madrona_gpudrive.kMaxRoadEntityCount
MAX_AGENTS = madrona_gpudrive.kMaxAgentCount

MAX_ID = 2**24  # GPUDrive reports ids as 32-bit floats

PATH_LENGTH = madrona_gpudrive.episodeLen

# As in GPUDrive's own environment, in meters
OBSERVATION_RADIUS = 50
GOAL_RADIUS = 2


@enum.unique
class AgentType(enum.Enum):
    """Types of agents. The values are GPUDrive's names for them in scene files."""

    VEHICLE = "vehicle"
    PEDESTRIAN = "pedestrian"
    CYCLIST = "cyclist"


@enum.unique
class RoadType(enum.Enum):
    """Types of roads. The values are GPUDrive's names for them in scene files."""

    ROAD_EDGE = "road_edge"
    ROAD_LINE = "road_line"
    LANE = "lane"
    CROSSWALK = "crosswalk"


@dataclass
class AgentSpec:
    id: int
    type: AgentType
    position: tuple[float, float]
    yaw: float
    velocity: tuple[float, float]
    length: float
    width: float
    height: float
    goal: Optional[tuple[float, float]] = None


@dataclass
class RoadSpec:
    """A polyline, or a crosswalk given by its 4 corners.

    Don't change it once loaded: its part of the scene files is kept.
    """

    type: RoadType
    points: Sequence[tuple[float, float]]

    @cached_property
    def _json(self):
        """Its part of a GPUDrive scene file, without the id."""
        return json.dumps(_roadToGPUDrive(self), allow_nan=False)


@dataclass
class SceneSpec:
    agents: Sequence[AgentSpec]
    roads: Sequence[RoadSpec] = ()


class State(NamedTuple):
    """State of all agents, as tensors of shape [world, agent, ...].

    Agents are in the order of their `SceneSpec`. Worlds with fewer agents than the
    largest one are padded with zeros, where `valid` is false.
    """

    valid: torch.Tensor
    position: torch.Tensor
    yaw: torch.Tensor  # between -pi and pi
    speed: torch.Tensor
    velocity: torch.Tensor
    hit_road: torch.Tensor  # road edges only, and only by vehicles
    hit_vehicle: torch.Tensor
    hit_other: torch.Tensor  # pedestrians and cyclists
    reached_goal: torch.Tensor  # in this step or an earlier one


class GPUDriveWorlds:
    """A GPUDrive simulator, which can be reused for any number of scenes.

    Arguments and results have shape [world, agent, ...], as in `State`.
    """

    def __init__(self):
        self._sim = None

    def load(self, scenes):
        """Start a list of `SceneSpec`, one per world, replacing the current ones."""
        if not scenes:
            raise ValueError("GPUDrive needs at least one scene")
        for world, scene in enumerate(scenes):
            _check(scene, f"scene {world}")

        with tempfile.TemporaryDirectory() as folder:
            files = []
            for world, scene in enumerate(scenes):
                file = Path(folder, f"{world}.json")
                file.write_text(_sceneFile(scene))
                files.append(str(file))
            if self._sim is not None and len(files) == len(self._valid):
                self._sim.set_maps(files)
            else:
                self._sim = _makeSimulator(files)

        # These tensors are views of the simulator's memory: never return them, since
        # they must not outlive it.
        self._absolute = self._sim.absolute_self_observation_tensor().to_torch()
        self._speeds = self._sim.self_observation_tensor().to_torch()[..., 0]
        self._info = self._sim.info_tensor().to_torch()
        self._actions = self._sim.action_tensor().to_torch()
        self._controlled = self._sim.controlled_state_tensor().to_torch()
        self._stepsRemaining = self._sim.steps_remaining_tensor().to_torch()
        self._paths = self._sim.expert_trajectory_tensor().to_torch()

        # GPUDrive's positions are relative to a center that it chooses for each world.
        centers = self._sim.world_means_tensor().to_torch()
        # 64-bit: adding them in 32 bits would round by up to 0.0005 m at 10 km.
        self._centers = centers[:, None, :2].double()

        # Find the agents by id, as GPUDrive may reorder them. Its unused rows have id
        # -1; padding entries all refer to one of those.
        counts = torch.tensor([len(scene.agents) for scene in scenes])
        size = int(counts.max())
        rows = []
        for scene, ids in zip(scenes, self._absolute[..., 13].int().tolist()):
            rowOf = {id: row for row, id in enumerate(ids)}
            padding = [rowOf.get(-1)] * (size - len(scene.agents))
            rows.append([rowOf[agent.id] for agent in scene.agents] + padding)
        self._rows = torch.tensor(rows)
        self._worlds = torch.arange(len(scenes))[:, None]
        self._valid = torch.arange(size) < counts[:, None]

        self._velocity = torch.zeros(len(scenes), size, 2, dtype=torch.double)
        self._goals = torch.full_like(self._velocity, torch.nan)  # NaN without a goal
        for world, scene in enumerate(scenes):
            for i, agent in enumerate(scene.agents):
                self._velocity[world, i] = torch.tensor(agent.velocity)
                if agent.goal is not None:
                    self._goals[world, i] = torch.tensor(agent.goal)
        self._reachedGoal = torch.zeros_like(self._valid)
        self._control = torch.zeros(len(scenes), size, 2, dtype=torch.double)
        self._overridden = torch.zeros_like(self._valid)
        self._target = torch.zeros(len(scenes), size, 5, dtype=torch.double)

    def control(self, acceleration, steering):
        """Set the acceleration and front wheel angle of all agents, until changed.

        All agents move like cars, whatever their type, and only forwards.
        """
        self._control = torch.stack(
            (self._perAgent(acceleration), self._perAgent(steering)), dim=-1
        )

    def override(self, mask, position, yaw, velocity):
        """Put the agents selected by `mask` in the given state in the next step.

        Afterwards they drive on from there, along their yaw.
        """
        mask = self._perAgent(mask, dtype=torch.bool) & self._valid
        target = torch.cat(
            (
                self._perAgent(position, 2),
                self._perAgent(velocity, 2),
                self._perAgent(yaw)[..., None],
            ),
            dim=-1,
        )
        self._target = torch.where(mask[..., None], target, self._target)
        self._overridden = self._overridden | mask

    def step(self):
        """Advance all worlds by ``TIMESTEP``."""
        # GPUDrive forgets the sign of the speed, so braking past 0 would speed up.
        speed = self._speeds[self._worlds, self._rows].double()
        acceleration = torch.maximum(self._control[..., 0], -speed / TIMESTEP)
        self._actions[self._worlds, self._rows, 0] = acceleration.float()
        self._actions[self._worlds, self._rows, 1] = self._control[..., 1].float()

        # Agents that aren't controlled follow their path. Holding the number of steps
        # remaining keeps them at its start, and keeps the episode from ending.
        self._controlled[self._worlds, self._rows, 0] = (~self._overridden).int()
        self._stepsRemaining[:] = PATH_LENGTH
        target = self._target.clone()
        target[..., :2] -= self._centers
        # Where the first step of a path has x, y, x velocity, y velocity and yaw
        n = PATH_LENGTH
        start = torch.tensor([0, 1, 2 * n, 2 * n + 1, 4 * n])
        self._paths[self._worlds[..., None], self._rows[..., None], start] = (
            target.float()
        )

        self._sim.step()

        # GPUDrive reports no velocity, only the speed.
        speed = self._speeds[self._worlds, self._rows].double()
        yaw = self._absolute[self._worlds, self._rows, 7].double()
        self._velocity = torch.where(
            self._overridden[..., None],
            self._target[..., 2:4],
            speed[..., None] * torch.stack((yaw.cos(), yaw.sin()), dim=-1),
        )
        self._overridden = torch.zeros_like(self._valid)
        distances = (self.state().position - self._goals).norm(dim=-1)
        self._reachedGoal = self._reachedGoal | (distances < GOAL_RADIUS)

    def state(self):
        """Read the current `State`."""
        agents = self._absolute[self._worlds, self._rows].double()
        hits = self._info[self._worlds, self._rows].bool()
        return State(
            valid=self._valid.clone(),
            position=(agents[..., :2] + self._centers) * self._valid[..., None],
            yaw=agents[..., 7],
            speed=self._speeds[self._worlds, self._rows].double(),
            velocity=self._velocity.clone(),
            hit_road=hits[..., 0],
            hit_vehicle=hits[..., 1],
            hit_other=hits[..., 2],
            reached_goal=self._reachedGoal.clone(),
        )

    def observations(self):
        """What each agent observes, as a vector with the format of GPUDriveTorchEnv.

        Agents without a goal see it at their own position.
        """
        rows = (self._worlds.expand_as(self._rows).flatten(), self._rows.flatten())
        # These make copies.
        ego = LocalEgoState.from_tensor(
            self._sim.self_observation_tensor(), device="cpu", mask=rows
        )
        partners = PartnerObs.from_tensor(
            self._sim.partner_observations_tensor(), device="cpu", mask=rows
        )
        roads = LocalRoadGraphPoints.from_tensor(
            self._sim.agent_roadmap_tensor(), device="cpu", mask=rows
        )
        hasGoal = ~self._goals[..., 0].isnan().flatten()
        ego.rel_goal_x *= hasGoal
        ego.rel_goal_y *= hasGoal
        roads.one_hot_encode_road_point_types()
        for part in (ego, partners, roads):
            part.normalize()
        values = torch.cat(
            (
                torch.stack(
                    (
                        ego.speed,
                        ego.vehicle_length,
                        ego.vehicle_width,
                        ego.rel_goal_x,
                        ego.rel_goal_y,
                        ego.is_collided,
                    ),
                    dim=-1,
                ),
                partners.data.flatten(start_dim=1),
                torch.cat((roads.data, roads.type), dim=-1).flatten(start_dim=1),
            ),
            dim=-1,
        )
        return values.view(*self._valid.shape, -1) * self._valid[..., None]

    def _perAgent(self, values, *shape, dtype=torch.double):
        values = torch.as_tensor(values, dtype=dtype)
        expected = (*self._valid.shape, *shape)
        if values.shape != expected:
            raise ValueError(f"expected shape {expected}, got {tuple(values.shape)}")
        return values


def _check(scene, name):
    """Reject what GPUDrive would drop silently or crash on."""

    def limit(count, maximum, what):
        if count > maximum:
            raise ValueError(f"{name} has {count} {what}; GPUDrive allows {maximum}")

    if not scene.agents:
        raise ValueError(f"{name} has no agents; GPUDrive needs at least one")
    limit(len(scene.agents), MAX_AGENTS, "agents")
    ids = [agent.id for agent in scene.agents]
    if len(set(ids)) < len(ids):
        raise ValueError(f"{name} has several agents with the same id")
    for agent in scene.agents:
        if not 0 <= agent.id <= MAX_ID:
            raise ValueError(f"{name}: agent id {agent.id} is not in 0 to {MAX_ID}")

    limit(len(scene.roads), MAX_ROADS, "roads")
    segments = 0
    for i, road in enumerate(scene.roads):
        if road.type is RoadType.CROSSWALK:
            if len(road.points) != 4:
                raise ValueError(f"{name}: road {i}, a crosswalk, needs 4 points")
            segments += 1
        else:
            if len(road.points) < 2:
                raise ValueError(f"{name}: road {i} has fewer than 2 points")
            limit(len(road.points), MAX_ROAD_POINTS, f"points in road {i}")
            segments += len(road.points) - 1
    limit(segments, MAX_ROAD_SEGMENTS, "road segments")


def _toGPUDrive(scene):
    """Convert a `SceneSpec` to the contents of a GPUDrive scene file."""
    return {
        "name": "",
        "scenario_id": "",
        "objects": [
            {
                "id": agent.id,
                "type": agent.type.value,
                "length": float(agent.length),
                "width": float(agent.width),
                "height": float(agent.height),
                "position": [_vector(agent.position)] * PATH_LENGTH,
                "heading": [float(agent.yaw)] * PATH_LENGTH,
                "velocity": [_vector(agent.velocity)] * PATH_LENGTH,
                "valid": [True] * PATH_LENGTH,
                "goalPosition": _vector(agent.goal or agent.position),
            }
            for agent in scene.agents
        ],
        "roads": [
            {"id": i, **_roadToGPUDrive(road)} for i, road in enumerate(scene.roads)
        ],
        "metadata": {
            "sdc_track_index": 0,
            "tracks_to_predict": [],
            "objects_of_interest": [],
        },
    }


def _sceneFile(scene):
    """``json.dumps(_toGPUDrive(scene))``, from each road's kept part."""
    roads = ", ".join(
        f'{{"id": {i}, {road._json[1:]}' for i, road in enumerate(scene.roads)
    )
    parts = [
        f'"{key}": '
        + (f"[{roads}]" if key == "roads" else json.dumps(value, allow_nan=False))
        for key, value in _toGPUDrive(SceneSpec(scene.agents)).items()
    ]
    return "{" + ", ".join(parts) + "}"


def _roadToGPUDrive(road):
    """Convert a `RoadSpec` to its part of a GPUDrive scene file, without the id."""
    return {
        "type": road.type.value,
        "geometry": [_vector(p) for p in road.points],
    }


def _vector(v):
    x, y = v
    return {"x": float(x), "y": float(y)}


def _makeSimulator(files):
    rewards = madrona_gpudrive.RewardParams()
    rewards.rewardType = madrona_gpudrive.RewardType.DistanceBased
    rewards.distanceToGoalThreshold = 0.0  # GPUDrive removes agents at their goal
    rewards.distanceToExpertThreshold = 0.0

    params = madrona_gpudrive.Parameters()
    params.rewardParams = rewards
    params.dynamicsModel = madrona_gpudrive.DynamicsModel.Classic
    params.collisionBehaviour = madrona_gpudrive.CollisionBehaviour.Ignore
    params.isStaticAgentControlled = True  # also move agents that start at their goal
    params.maxNumControlledAgents = MAX_AGENTS
    params.polylineReductionThreshold = 0.0  # keep all road points
    params.observationRadius = OBSERVATION_RADIUS
    params.roadObservationAlgorithm = (
        madrona_gpudrive.FindRoadObservationsWith.AllEntitiesWithRadiusFiltering
    )
    return madrona_gpudrive.SimManager(
        exec_mode=madrona_gpudrive.madrona.ExecMode.CPU,
        gpu_id=0,
        scenes=files,
        params=params,
    )
