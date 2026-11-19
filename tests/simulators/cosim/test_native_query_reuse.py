"""Reuse full native poses only within one unchanged pre-physics phase."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scenic.simulators.cosim import runtime_utils
from scenic.simulators.metsr import bridge_utils
from scenic.simulators.metsr.bridge_utils import METSRControlError
from scenic.simulators.metsr.routing_utils import BubbleRoadSelection
from tests.simulators.cosim.helpers import Vehicle, make_simulation, metsr_response


def pose(vehicle_id, x, *, private=True):
    return {
        "vehicleId": vehicle_id,
        "vehicleClass": 3 if private else 1,
        "x": x,
        "y": 0.0,
        "z": 0.0,
        "bearing": 90.0,
        "speed": 2.0,
        "segmentId": "exit",
    }


def test_all_known_private_poses_avoid_the_query_entirely():
    first, second = object(), object()
    states = {(True, "4"): pose(4, 10), (True, "5"): pose(5, 20)}
    client = SimpleNamespace(query_vehicle=Mock())
    result = bridge_utils.collect_metsr_vehicle_data(
        client, {first: 4, second: 5}, known_states=states
    )
    assert result == {first: states[True, "4"], second: states[True, "5"]}
    client.query_vehicle.assert_not_called()


def test_cached_observations_preserve_duplicate_identity_rejection():
    client = SimpleNamespace(query_vehicle=Mock())
    with pytest.raises(ValueError, match="Duplicate identities"):
        bridge_utils.collect_metsr_vehicle_data(
            client,
            {object(): 4, object(): "4"},
            known_states={(True, "4"): pose(4, 10)},
        )
    client.query_vehicle.assert_not_called()


def test_only_missing_private_ids_are_queried_and_public_ids_do_not_alias():
    first, second, third = object(), object(), object()
    states = {(True, "4"): pose(4, 10), (False, "5"): pose(5, 1000, private=False)}
    client = SimpleNamespace(
        query_vehicle=Mock(
            return_value=metsr_response("vehicle", [pose(6, 30), pose(5, 20)])
        )
    )
    result = bridge_utils.collect_metsr_vehicle_data(
        client, {first: 4, second: 5, third: 6}, known_states=states
    )
    client.query_vehicle.assert_called_once_with([5, 6], True, True)
    assert [result[obj]["x"] for obj in (first, second, third)] == [10, 20, 30]
    assert set(states) == {(True, "4"), (False, "5")}


@pytest.mark.parametrize("records", [[], [pose(99, 1)], [pose(5, 1), pose(5, 2)]])
def test_cached_subset_never_hides_missing_or_invalid_remaining_responses(records):
    first, second = object(), object()
    states = {(True, "4"): pose(4, 10)}
    client = SimpleNamespace(
        query_vehicle=Mock(return_value=metsr_response("vehicle", records))
    )
    with pytest.raises(METSRControlError):
        bridge_utils.collect_metsr_vehicle_data(
            client, {first: 4, second: 5}, known_states=states
        )
    assert states == {(True, "4"): pose(4, 10)}


def step_fixture(monkeypatch, *, admit=False):
    simulation = make_simulation()
    ego, boundary = Vehicle(name="ego"), Vehicle(name="boundary")
    simulation.ego = ego
    simulation.objects = [ego, boundary]
    simulation.carla_actors = [ego]
    simulation.metsr_actors = [boundary]
    simulation.metsr_state.private_vehicle_ids = {ego: 0, boundary: 1}
    simulation.render = False
    simulation.timestep = 0.1
    simulation._refresh_bubble = lambda: BubbleRoadSelection((), frozenset(), (), ())
    simulation.freeze_roads = lambda roads: None
    generation = [0]
    queries = []
    snapshots = []

    def query_vehicle(ids, private_veh, transform_coords):
        assert transform_coords
        private = (
            [private_veh] * len(ids) if isinstance(private_veh, bool) else private_veh
        )
        queries.append((tuple(ids), tuple(private), generation[0]))
        return metsr_response(
            "vehicle",
            [
                pose(vid, 10 * generation[0] + vid, private=p)
                for vid, p in zip(ids, private)
            ],
        )

    simulation.metsr_client = SimpleNamespace(
        query_vehicle=query_vehicle,
        query_boundary_vehicle=Mock(
            return_value=metsr_response(
                "boundaryVehicle",
                [
                    {"vehicleId": 1, "isPrivate": True, "segmentId": "exit"},
                ],
            )
        ),
    )

    def synchronize_boundary():
        return bridge_utils.native_boundary_states(
            simulation.metsr_client, simulation.metsr_state, [0]
        )

    def service_queue():
        if admit:
            generation[0] += 1
        return admit

    def advance():
        generation[0] += 1

    simulation._synchronize_boundary_vehicles = synchronize_boundary
    simulation._service_metsr_entering_queues = service_queue
    simulation.update_bubble_objects = lambda *, vehicle_data: snapshots.append(
        vehicle_data
    )
    simulation._refresh_carla_destination_paths = lambda data: None
    simulation.tick_carla = advance
    simulation.synchronize_clients = lambda **kwargs: advance()
    simulation._remove_completed_carla_objects = lambda: None
    simulation.tick_metsr = advance
    monkeypatch.setattr(runtime_utils, "record_step_statistics", lambda simulation: None)
    return simulation, queries, snapshots


def test_step_removes_duplicate_rows_but_refreshes_after_physics_and_next_step(
    monkeypatch,
):
    simulation, queries, snapshots = step_fixture(monkeypatch)
    simulation.step()
    assert queries == [((1,), (True,), 0), ((0,), (True,), 0), ((1, 0), (True, True), 3)]
    boundary = simulation.objects[1]
    assert snapshots[0][boundary]["x"] == 1
    assert simulation.obj_data_cache[boundary]["x"] == 31
    simulation.step()
    assert queries[3:] == [
        ((1,), (True,), 3),
        ((0,), (True,), 3),
        ((1, 0), (True, True), 6),
    ]
    assert snapshots[1][boundary]["x"] == 31
    assert simulation.obj_data_cache[boundary]["x"] == 61


def test_queue_admission_invalidates_all_boundary_pose_reuse(monkeypatch):
    simulation, queries, snapshots = step_fixture(monkeypatch, admit=True)
    simulation.step()
    assert queries == [
        ((1,), (True,), 0),
        ((1, 0), (True, True), 1),
        ((1, 0), (True, True), 4),
    ]
    assert snapshots[0][simulation.objects[1]]["x"] == 11


def test_unscoped_collect_calls_never_reuse_previous_observations():
    obj = object()
    client = SimpleNamespace(
        query_vehicle=Mock(
            side_effect=[
                metsr_response("vehicle", [pose(1, 10)]),
                metsr_response("vehicle", [pose(1, 20)]),
            ]
        )
    )
    assert bridge_utils.collect_metsr_vehicle_data(client, {obj: 1})[obj]["x"] == 10
    assert bridge_utils.collect_metsr_vehicle_data(client, {obj: 1})[obj]["x"] == 20
    assert client.query_vehicle.call_count == 2


@pytest.mark.parametrize("retryable", [False, True])
def test_queue_service_reports_attempted_mutation_even_for_retryable_admission(retryable):
    simulation = make_simulation()
    obj = Vehicle()
    simulation.metsr_state.private_vehicle_ids = {obj: 4}
    simulation.metsr_state.controlled_roads = {"A": True}
    simulation.metsr_state.active_bubble_roads = {"A"}
    record = {"vehicleId": 4, "roadId": "A", "isPrivate": True, "status": "ok"}
    if retryable:
        record.update(status="error", retryable=True, message="queue placement blocked")
    simulation.metsr_client = SimpleNamespace(
        query_cosim_entering_vehicle_queue=lambda: metsr_response(
            "coSimEnteringVehicleQueue",
            [
                {
                    "status": "ok",
                    "segmentId": "A",
                    "queue": [{"vehicleId": 4, "isPrivate": True, "ready": True}],
                }
            ],
        ),
        enter_road_from_queue=Mock(
            return_value=metsr_response("enterRoadFromQueue", [record])
        ),
    )
    assert simulation._service_metsr_entering_queues() is True
    simulation.metsr_client.enter_road_from_queue.assert_called_once()
    assert bool(simulation.metsr_state.admitted_vehicles) is not retryable
