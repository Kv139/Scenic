"""Area-weighted draws from caller-selected roads, independent of spatial lookup."""

import itertools
import math
import operator
import random

from scenic.core.distributions import (
    Distribution,
    MultiplexerDistribution,
    RejectionException,
)
from scenic.core.lazy_eval import isLazy
from scenic.core.regions import PolygonalRegion


class RoadSampler:
    """Sample eligible road regions independently, weighted by polygon area.

    Reuse one sampler for each fixed eligible collection. Inputs can be whole roads
    or clipped polygon regions prepared by the caller; no spatial index is queried.
    Empty polygons and nonpositive/nonfinite areas are excluded. Overlapping input
    regions carry multiplicity, so this mixture is not uniform over their union.

    ``sample()`` returns a Scenic distribution during scenario construction and a
    selected region during simulation. Use ``Region.uniformPointIn(sampler.sample())``
    to draw a point with the selected region's orientation and cached triangulation.
    Construction does not draw randomness. Every sampled call makes one fresh
    weighted choice using Scenic's seeded random stream. Eligibility and weights
    are cached; sampled choices are never retained between calls.
    """

    def __init__(self, roads):
        if isLazy(roads):
            raise ValueError("RoadSampler requires a concrete collection of regions")
        eligible, areas = [], []
        for road in roads:
            if not isinstance(road, PolygonalRegion) or isLazy(road):
                raise ValueError("RoadSampler requires concrete polygon regions")
            polygon = road.polygons
            area = polygon.area
            if not polygon.is_empty and math.isfinite(area) and area > 0:
                eligible.append(road)
                areas.append(area)
        self.roads = tuple(eligible)
        self.areas = tuple(areas)
        self.cumulative_areas = tuple(itertools.accumulate(self.areas))
        self._indices = range(len(self.roads))

    def subset(self, indices):
        """Select nonnegative positions in ``roads`` using already-cached areas.

        Indices refer to this sampler's filtered eligible tuple. Their supplied
        order is preserved, including repeated indices and their multiplicity.
        No polygons or triangulations are accessed or reconstructed.
        """
        indices = tuple(operator.index(index) for index in indices)
        if any(index < 0 or index >= len(self.roads) for index in indices):
            raise IndexError("road subset index out of range")
        subset = object.__new__(RoadSampler)
        subset.roads = tuple(self.roads[index] for index in indices)
        subset.areas = tuple(self.areas[index] for index in indices)
        subset.cumulative_areas = tuple(itertools.accumulate(subset.areas))
        subset._indices = range(len(subset.roads))
        return subset

    def sample(self):
        """Draw one road, deferring the random choice during scenario construction."""
        return _RoadDistribution(self)


class _RoadIndexDistribution(Distribution):
    """One weighted index, using Scenic's standard integer serialization/replay."""

    def __init__(self, sampler):
        super().__init__(valueType=int)
        self.sampler = sampler

    def sampleGiven(self, value):
        sampler = self.sampler
        if not sampler.roads:
            raise RejectionException("no eligible road polygon area")
        if not math.isfinite(sampler.cumulative_areas[-1]):
            raise RejectionException("total road polygon area is not finite")
        return random.choices(
            sampler._indices,
            cum_weights=sampler.cumulative_areas,
            k=1,
        )[0]


class _RoadDistribution(MultiplexerDistribution):
    """Map a sampled index to a fixed region, as in Scenic's Options distribution."""

    def __init__(self, sampler):
        # Multiplexer identity lets Scenic inspect orientation without sampling.
        # The options are already concrete: avoid re-converting the full road
        # collection for every draw as the generic multiplexer constructor does.
        self.index = _RoadIndexDistribution(sampler)
        self.options = sampler.roads
        Distribution.__init__(self, self.index, valueType=PolygonalRegion)

    def evaluateInner(self, context):
        return self  # All inputs are concrete; only the selected index is random.
