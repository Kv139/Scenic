"""Converting Scenic road networks to roads for GPUDrive."""

import warnings

import shapely

from scenic.simulators.gpudrive.worlds import (
    MAX_ROAD_POINTS,
    MAX_ROAD_SEGMENTS,
    MAX_ROADS,
    OBSERVATION_RADIUS,
    RoadSpec,
    RoadType,
)

TOLERANCE = 0.05  # for simplifying lines, in meters

# Gaps in the drivable area up to this wide aren't given edges. Networks have such gaps
# between lanes and shoulders, and across lanes where roads meet.
MAX_GAP = 1

# Longest segment, in meters. Objects only observe segments whose middle is within 50 m, so
# they could miss longer ones right next to them.
MAX_SEGMENT_LENGTH = OBSERVATION_RADIUS


def roadsFromNetwork(network):
    """Convert a `Network` to a list of `RoadSpec`.

    Road edges enclose everything that vehicles may drive on, including shoulders.
    """
    drivable = network.drivableRegion.union(network.shoulderRegion).polygons
    drivable = drivable.buffer(MAX_GAP / 2).buffer(-MAX_GAP / 2)
    dividers = [lane.leftEdge.lineString for road in network.roads for lane in road.lanes]
    centerlines = [lane.centerline.lineString for lane in network.lanes]

    roads = _polylines(RoadType.ROAD_EDGE, [drivable.boundary])
    roads += _polylines(RoadType.ROAD_LINE, dividers)
    roads += _polylines(RoadType.LANE, centerlines)
    for crossing in network.crossings:
        # GPUDrive only supports rectangles.
        corners = crossing.polygons.minimum_rotated_rectangle.exterior.coords[:4]
        roads.append(RoadSpec(RoadType.CROSSWALK, corners))
    return roads


def roadShapes(roads):
    """The geometries of a list of `RoadSpec`, for `nearestRoads`."""
    return [
        (
            shapely.Polygon(road.points)
            if road.type is RoadType.CROSSWALK
            else shapely.LineString(road.points)
        )
        for road in roads
    ]


def nearestRoads(roads, shapes, positions):
    """Select the roads nearest to any of the positions, as many as GPUDrive allows.

    The shapes are those of the roads, from `roadShapes`. Warns if that isn't all of
    them.
    """
    distances = shapely.distance(shapes, shapely.MultiPoint(positions))
    selected = []
    segments = 0
    for i in distances.argsort(kind="stable"):
        segments += 1 if roads[i].type is RoadType.CROSSWALK else len(roads[i].points) - 1
        if len(selected) == MAX_ROADS or segments > MAX_ROAD_SEGMENTS:
            warnings.warn(
                f"map is too large for GPUDrive: using {len(selected)} of {len(roads)} "
                f"roads, which is all those within {distances[i]:.1f} m of the objects"
            )
            break
        selected.append(roads[i])
    return selected


def _polylines(type, geometries):
    """Simplify lines and split long segments, and lines with too many points."""
    roads = []
    lines = shapely.simplify(geometries, TOLERANCE)
    for line in shapely.get_parts(shapely.segmentize(lines, MAX_SEGMENT_LENGTH)):
        points = shapely.get_coordinates(line).tolist()
        for start in range(0, len(points) - 1, MAX_ROAD_POINTS - 1):
            roads.append(RoadSpec(type, points[start : start + MAX_ROAD_POINTS]))
    return roads
