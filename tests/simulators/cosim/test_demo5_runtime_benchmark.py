"""Benchmark boundaries and evidence readers preserve the measured workload."""

import csv
import io
from types import SimpleNamespace

import pytest

from tools.benchmarking.demo5_runtime import RunMeasurements
from tools.benchmarking.demo5_profile import summarize
from tools.benchmarking.demo5_records import inspect_records


class Client:
    def __init__(self):
        self.messages = []

    def send_msg(self, message):
        self.messages.append(message)
        return "sent"

    def get_rpc_profile(self):
        return {"rpc_count": len(self.messages), "average_server_tick_time": 3}


def test_full_loop_counters_exclude_setup_and_teardown_and_restore_inherited_method():
    class Base:
        def _run(self, *args, **kwargs):
            assert args == ("scenario",)
            assert kwargs == {"maxSteps": 1200}
            self.metsr_client.send_msg({"messageType": "onRoadVehicles"})
            assert self.metsr_client.send_msg({
                "messageType": "vehicle", "data": [
                    {"vehicleId": 7, "isPrivate": True},
                    {"vehicleId": 7, "isPrivate": False},
                ],
            }) == "sent"
            self.metsr_client.send_msg({"messageType": "step"})
            self.currentTime = 1200
            return "finished"

    class Simulation(Base):
        pass

    simulation = Simulation()
    simulation.currentTime = 0
    simulation.timestep = 0.05
    simulation.metsr_client = Client()
    ticks = iter((10.0, 70.0))
    measurements = RunMeasurements(60, clock=lambda: next(ticks))
    original_send = Client.send_msg
    with measurements.instrument(Simulation, Client):
        simulation.metsr_client.send_msg({"messageType": "setup"})
        assert simulation._run("scenario", maxSteps=1200) == "finished"
        simulation.metsr_client.send_msg({"messageType": "teardown"})

    assert "_run" not in vars(Simulation)
    assert Client.send_msg is original_send
    run = measurements.runs[0]
    assert run["full_loop_wall_seconds"] == 60
    assert run["simulated_seconds"] == 60
    assert run["real_time_factor"] == 1
    assert run["real_time_target_met"] is True
    assert run["wire_send_attempts"] == {"onRoadVehicles": 1, "step": 1, "vehicle": 1}
    assert run["vehicle_rows_requested"] == {"total": 2, "private": 1, "public": 1}
    assert run["native_rpc_counter_delta"] == {"rpc_count": 3}


def test_interrupted_loop_records_failure_and_preserves_exception():
    class Simulation:
        currentTime = 0
        timestep = 0.05
        metsr_client = Client()

        def _run(self):
            self.currentTime = 20
            raise KeyboardInterrupt("cancelled")

    original = Simulation._run
    ticks = iter((0.0, 0.5))
    measurements = RunMeasurements(60, clock=lambda: next(ticks))
    with pytest.raises(KeyboardInterrupt, match="cancelled"):
        with measurements.instrument(Simulation, Client):
            Simulation()._run()
    assert Simulation._run is original
    assert measurements.active is None
    run = measurements.runs[0]
    assert run["completed_loop"] is False
    assert run["completed_requested_interval"] is False
    assert run["real_time_target_met"] is False
    assert run["error"]["type"] == "KeyboardInterrupt"


def test_profiled_run_is_never_an_acceptance_measurement():
    class Simulation:
        currentTime = 0
        timestep = 0.05
        metsr_client = Client()

        def _run(self):
            self.currentTime = 1200

    ticks = iter((0.0, 10.0))
    measurements = RunMeasurements(60, profiled=True, clock=lambda: next(ticks))
    with measurements.instrument(Simulation, Client):
        Simulation()._run()
    assert measurements.runs[0]["acceptance_eligible"] is False
    assert measurements.runs[0]["real_time_target_met"] is None


def test_profile_summary_excludes_setup_and_partitions_nested_run_samples():
    def frame(name, path):
        return f"{name}\x00/work/{path}\x0010\x01l12"

    run = frame("_run", "scenic/core/simulators.py")
    native = frame("step", "scenic/simulators/cosim/simulator.py")
    tick = frame("tick_carla", "scenic/simulators/cosim/simulator.py")
    summary = summarize({
        "duration": 10,
        "sample_count": 4,
        "frame_records": [
            ([native, tick], 4),  # Setup does not contain the core run loop.
            ([run, native, tick], 3),
            ([run, native], 2),
            ([run], 1),
        ],
    })
    assert summary["selected_run_sample_count"] == 3
    assert summary["selected_run_sampled_seconds"] == 6
    inclusive = {row["operation"]: row["sampled_seconds"]
                 for row in summary["inclusive_operations"]}
    assert inclusive == {"native_cosim_step": 5, "carla_tick": 3}
    partition = {row["operation"]: row["sampled_seconds"]
                 for row in summary["deepest_selected_operation_partition"]}
    assert partition == {
        "carla_tick": 3, "native_cosim_step": 2, "other_within_run": 1,
    }


def test_record_evidence_distinguishes_value_changes_and_actor_order_changes():
    class MemoryPath:
        def __init__(self, rows):
            stream = io.StringIO()
            csv.writer(stream).writerows(rows)
            self.text = stream.getvalue()

        def open(self, **kwargs):
            return io.StringIO(self.text)

        def stat(self):
            return SimpleNamespace(st_size=len(self.text))

    header = ["all_positions", "all_velocities", "background_observation_times_s",
              "background_observation_ages_s"]
    row = ["(0, {'ego': Vector(1, -2.0, 3e-5)})",
           "(0, {'ego': [0, 1.0, -2]})", "(0, {'ego': None})", "(0, {'ego': 0.0})"]
    original = inspect_records(MemoryPath([header, row]))
    assert original["schema_error_count"] == 0
    assert original["actor_dictionary_order_mismatch_rows"] == 0
    row[1] = "(0, {'ego': [0, 2.0, -2]})"
    changed = inspect_records(MemoryPath([header, row]))
    field_a, field_b = (report["fields"]["all_velocities"]
                        for report in (original, changed))
    assert field_a["exact_cell_sha256"] != field_b["exact_cell_sha256"]
    assert field_a["actor_order_sha256"] == field_b["actor_order_sha256"]
    row[1] = "(0, {'car_0': [0, 2.0, -2]})"
    assert inspect_records(MemoryPath([header, row]))[
        "actor_dictionary_order_mismatch_rows"
    ] == 1
    row[1] = "(0, {'ego': [0, nan, -2]})"
    assert inspect_records(MemoryPath([header, row]))["schema_error_count"] == 1
