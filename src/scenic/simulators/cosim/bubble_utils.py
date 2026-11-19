"""Scenic road topology and selection of the CARLA co-simulation bubble."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import carla

from scenic.core.regions import CircularRegion, PolygonalRegion
from scenic.core.simulators import SimulationCreationError
from scenic.domains.driving.roads import Intersection, Network, Road
from scenic.simulators.carla import coordinate_utils


@dataclass(frozen=True)
class BubbleTopology:
    """Static Scenic road indexes reused across bubble selections."""

    network: Network
    roads: tuple[Road, ...]
    intersections: tuple[Intersection, ...]
    roads_by_id: Mapping[str, Road]
    adjacency: Mapping[str, frozenset[str]]
    intersection_indices_by_road: Mapping[str, tuple[int, ...]]

    @classmethod
    def from_network(cls, network):
        roads = tuple(network.allRoads)
        roads_by_id = {str(road.id): road for road in roads}
        adjacency = {road_id: set() for road_id in roads_by_id}
        for road in roads:
            road_id = str(road.id)
            for lane in road.lanes:
                for neighbor in (lane._predecessor, lane._successor):
                    neighbor_road = getattr(neighbor, "road", None)
                    if neighbor_road is None:
                        continue
                    neighbor_id = str(neighbor_road.id)
                    if neighbor_id in adjacency:
                        adjacency[road_id].add(neighbor_id)
                        adjacency[neighbor_id].add(road_id)
        intersections = tuple(network.intersections)
        intersection_indices = {road_id: [] for road_id in roads_by_id}
        for index, intersection in enumerate(intersections):
            attached = list(intersection.roads)
            attached.extend(
                maneuver.connectingLane.road
                for maneuver in intersection.maneuvers
                if maneuver.connectingLane is not None
            )
            for road_id in {str(road.id) for road in attached}:
                if road_id in intersection_indices:
                    intersection_indices[road_id].append(index)
        return cls(
            network=network,
            roads=roads,
            intersections=intersections,
            roads_by_id=MappingProxyType(roads_by_id),
            adjacency=MappingProxyType(
                {
                    road_id: frozenset(neighbors)
                    for road_id, neighbors in adjacency.items()
                }
            ),
            intersection_indices_by_road=MappingProxyType(
                {key: tuple(indices) for key, indices in intersection_indices.items()}
            ),
        )


def connected_bubble_roads(topology, bubble_region, anchor_road_id=None):
    """Select the ego's local component, retaining ramps and incoming traffic.

    XY overlap alone includes disconnected overpasses. Undirected lane links
    retain roads which can interact with the ego without an elevation cutoff.
    """
    candidates = [road for road in topology.roads if road.intersects(bubble_region)]
    return _connected_candidates(topology, candidates, anchor_road_id)


def _connected_candidates(topology, candidates, anchor_road_id):
    """Restrict preselected roads without rescanning the network geometry."""
    if anchor_road_id is None:
        return candidates
    candidate_ids = {str(road.id) for road in candidates}
    selected = set()
    pending = [str(anchor_road_id)]
    while pending:
        road_id = pending.pop()
        if road_id in selected or road_id not in candidate_ids:
            continue
        selected.add(road_id)
        pending.extend(topology.adjacency[road_id] - selected)
    return [road for road in candidates if str(road.id) in selected]


def intersections_for_roads(topology, roads):
    """Include every intersection attached to the selected road component."""
    indices = {
        index
        for road in roads
        for index in topology.intersection_indices_by_road.get(str(road.id), ())
    }
    return [topology.intersections[index] for index in sorted(indices)]


_BUBBLE_CACHE_SIZE = 128


def _simulation_topology(simulation):
    network = simulation.workspace.network
    topology = getattr(simulation, "bubble_topology", None)
    if topology is None or topology.network is not network:
        topology = simulation.bubble_topology = BubbleTopology.from_network(network)
    if getattr(simulation, "_bubble_cache_topology", None) is not topology:
        simulation._bubble_cache_topology = topology
        simulation._bubble_components = {}
        simulation._bubble_geometries = {}
        simulation._bubble_anchor_uid = None
        simulation._bubble_selection_radius = None
    return topology


def _cache_value(cache, key, value):
    """Bound derived geometry/component caches, retaining recently used entries."""
    cache[key] = value
    if len(cache) > _BUBBLE_CACHE_SIZE:
        del cache[next(iter(cache))]


def get_bubble_roads(simulation, bubble_region: CircularRegion | None = None):
    """Select whole nearby roads connected to the ego's CARLA road layer.

    Distance is measured between road polygons, so the bubble is fixed while the
    ego moves along a road, including long roads. The optional region argument
    retains the scoped-hook API: its radius is used, but its center is not.
    """
    actor = getattr(simulation.ego, "carlaActor", None)
    location = (
        actor.get_location()
        if actor is not None
        else coordinate_utils.scenicToCarlaLocation(simulation.ego.position)
    )
    waypoint = simulation.map.get_waypoint(
        location, project_to_road=True, lane_type=carla.LaneType.Driving
    )
    if waypoint is None:
        raise SimulationCreationError(
            "Cannot determine the ego's CARLA road for bubble selection"
        )
    topology = _simulation_topology(simulation)
    anchor = topology.roads_by_id.get(str(waypoint.road_id))
    if anchor is None:
        raise SimulationCreationError(
            "The ego's CARLA road is absent from the Scenic network: "
            f"road={waypoint.road_id}, location={location}"
        )
    radius = simulation.bubble_size if bubble_region is None else bubble_region.radius
    entry = topology.network.getBubbleMap(anchor, radius)
    key = (anchor.uid, radius)
    cached = simulation._bubble_components.pop(key, None)
    if cached is None or cached[0] is not entry:
        roads = tuple(_connected_candidates(topology, entry, str(anchor.id)))
        cached = (entry, roads)
    _cache_value(simulation._bubble_components, key, cached)
    roads = cached[1]
    simulation._bubble_anchor_uid = anchor.uid
    simulation._bubble_selection_radius = radius
    if not roads:
        raise SimulationCreationError(
            "The ego's CARLA road is absent from the Scenic bubble: "
            f"road={waypoint.road_id}, location={location}"
        )
    return roads


def bubble_geometry(simulation, roads):
    """Return a reusable Region for the effective, mapping-expanded selection.

    Native ownership is deliberately not cached here. Mapping repair can add
    whole Scenic roads, and those roads are part of the geometry cache key.
    """
    topology = _simulation_topology(simulation)
    roads = tuple(roads)
    key = (
        simulation._bubble_anchor_uid,
        simulation.bubble_size,
        simulation._bubble_selection_radius,
        tuple(road.uid for road in roads),
    )
    cache = simulation._bubble_geometries
    region = cache.pop(key, None)
    if region is None:
        intersections = intersections_for_roads(topology, roads)
        regions = tuple(
            region
            for region in (*roads, *intersections)
            if not region.polygons.is_empty
        )
        region = PolygonalRegion.unionAll(regions)
        # Spawn plans can identify the exact union sources without polygon work.
        region._bubble_element_uids = tuple(element.uid for element in regions)
    _cache_value(cache, key, region)
    return region
