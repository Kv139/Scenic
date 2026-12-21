# How maps reach GPUDrive

GPUDrive knows nothing of Scenic's maps: it simulates whatever roads a scene file lists.
This interface supplies that list. GPUDrive then works out what each car hits and observes, and we pass on what it reports, unchanged.

The map is parsed by Scenic, not here: the driving domain loads the `map` parameter with `Network.fromFile`, which reads OpenDRIVE with Scenic's own parser, as for any driving simulator.
This interface only converts that `Network` to four kinds of road: road edges, road lines, lanes and crosswalks. GPUDrive also reads speed bumps and stop signs, but a `Network` has no speed bumps, and its signals have no position.
The sections below say what becomes what, and what the conversion changes.

1. Scenic loads the map as a `Network`.
2. `roadsFromNetwork` in [`roads.py`](roads.py) converts the network to lines, once per `GPUDriveSimulator`.
3. `nearestRoads` sorts these lines for each scene, those nearest to the objects' starting positions first. [`worlds.py`](worlds.py) writes them to GPUDrive's scene file, with the objects.
4. GPUDrive cuts each line into its straight *pieces*. Cars hit and observe these pieces.

## What becomes what

| In GPUDrive | From Scenic's network | Effect |
| --- | --- | --- |
| Road edge | Outline of everything drivable: lanes, intersections **and shoulders** | The only kind a vehicle can hit (`hitRoad`). Driving on a shoulder isn't a hit |
| Road line | Left edge of each lane, except in intersections | Only observed |
| Lane | Centerline of each lane, also in intersections | Only observed |
| Crosswalk | Smallest rectangle around each crossing | Only observed |

No road line marks where a lane meets its shoulder. Sidewalks, curbs and signals aren't passed on.

Scenic doesn't read crossings from OpenDRIVE maps yet, so for now there are no crosswalks.

## What we change

- **Gaps up to 1 m wide get no road edge.** Maps have such gaps between lanes and shoulders and where roads meet, and cars would "hit" them in the middle of the road.
- **Lines are simplified by at most 5 cm.** Maps have more points than their shape needs, and GPUDrive limits the number of pieces.
- **Pieces are at most 50 m long.** GPUDrive shows a car only the pieces whose middle is within 50 m, so a car could miss a longer one right next to it.

## Large maps

GPUDrive takes at most 956 lines and 10,000 pieces, and silently drops or misreads the rest. If a map has more, we keep the lines nearest to the objects' starting positions and warn how far they reach. All maps in `assets/maps` that Scenic can load fit whole.
A line with over 1,746 points is divided into several.

## What a car observes

- Pieces whose middle is within 50 m, and at most 200 of them.
- If more are in range, the *first* 200 in the scene file, **not the nearest** to the car. In dense towns this can leave out even the road edge next to a car, especially far from where the objects started.

For the numbers in an observation, see "Reinforcement Learning" in the GPUDrive section of [`docs/simulators.rst`](../../../../docs/simulators.rst).
