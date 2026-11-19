"""Dashboard recording helpers preserve full, live record values and schemas."""

from types import SimpleNamespace

import pytest

from scenic.core.simulators import DummySimulation, DummySimulator
from scenic.core.vectors import Vector
from scenic.simulators.cosim.recording import observation_ages, record_velocities
from tests.utils import compileScenic


class Actor(SimpleNamespace):
    __hash__ = object.__hash__


def test_velocity_record_reads_each_velocity_once_and_preserves_list_schema():
    class ObservedActor:
        def __init__(self, name):
            self.name = name
            self.velocity_reads = 0

        @property
        def velocity(self):
            self.velocity_reads += 1
            return Vector(1, 2, 3)

    actors = [ObservedActor(f"vehicle_{i}") for i in range(1000)]
    recorded = record_velocities(actors)
    assert list(recorded) == [obj.name for obj in actors]
    assert all(value == [1, 2, 3] and type(value) is list for value in recorded.values())
    assert all(obj.velocity_reads == 1 for obj in actors)
    record_velocities(actors)
    assert all(obj.velocity_reads == 2 for obj in actors)


def test_velocity_records_are_live_and_include_new_members_in_order():
    first = Actor(name="first", velocity=Vector(1, 2, 3))
    second = Actor(name="second", velocity=Vector(4, 5, 6))
    objects = [first]
    recorded = record_velocities(objects)
    first.velocity = Vector(10, 20, 30)
    objects.append(second)
    assert recorded == {"first": [1, 2, 3]}
    assert record_velocities(objects) == {"first": [10, 20, 30], "second": [4, 5, 6]}
    second.name = "first"
    assert record_velocities(objects) == {"first": [4, 5, 6]}


def test_existing_adapter_age_mapping_is_read_live_without_timestamp_fallback():
    actor = Actor(name="held")

    class Adapter:
        age = 2.0
        reads = 0

        @property
        def background_observation_ages_s(self):
            self.reads += 1
            return {actor: self.age}

        @property
        def background_observation_times_s(self):
            pytest.fail("An adapter age mapping must not be replaced by timestamp work")

    simulation = Adapter()
    assert observation_ages(simulation) == {"held": 2.0}
    simulation.age = 3.0
    actor.name = "renamed"
    assert observation_ages(simulation) == {"renamed": 3.0}
    assert simulation.reads == 2


def test_older_adapter_preserves_unknown_held_and_future_timestamps():
    current, held, unknown, future = [
        Actor(name=name) for name in ("current", "held", "unknown", "future")
    ]
    simulation = SimpleNamespace(
        currentTime=10,
        timestep=0.5,
        background_observation_times_s={
            current: 5.0,
            held: 2.0,
            unknown: None,
            future: 6.0,
        },
    )
    assert observation_ages(simulation) == {
        "current": 0.0,
        "held": 3.0,
        "unknown": None,
        "future": 0.0,
    }
    simulation.currentTime += 1
    assert observation_ages(simulation) == {
        "current": 0.5,
        "held": 3.5,
        "unknown": None,
        "future": 0.0,
    }


def test_untracked_and_empty_adapters_keep_existing_fallback():
    simulation = SimpleNamespace(
        objects=[Actor(name="ego"), Actor(name="npc")], currentTime=10, timestep=0.5
    )
    assert observation_ages(simulation) == {"ego": 0.0, "npc": 0.0}
    simulation.objects = []
    assert observation_ages(simulation) == {}
    assert record_velocities([]) == {}
    assert observation_ages(SimpleNamespace(background_observation_ages_s={})) == {}


def test_old_and_new_scenic_record_expressions_produce_identical_complete_records():
    class RecordedSimulation(DummySimulation):
        def __init__(self, *args, **kwargs):
            self.observed_at = [0.0, 0.0, None]
            self.events = []
            super().__init__(*args, **kwargs)

        def step(self):
            super().step()
            now = (self.currentTime + 1) * self.timestep
            self.observed_at[0] = now
            if self.currentTime % 2 == 1:
                self.observed_at[1] = now
                self.events.append((now, "observed"))

        def getProperties(self, obj, properties):
            result = super().getProperties(obj, properties)
            if "velocity" in result:
                result["velocity"] = Vector(0, self.currentTime, 0)
            return result

        @property
        def background_observation_times_s(self):
            return dict(zip(self.objects, self.observed_at))

        @property
        def background_observation_ages_s(self):
            now = self.currentTime * self.timestep
            return {
                obj: None if observed is None else max(0.0, now - observed)
                for obj, observed in self.background_observation_times_s.items()
            }

    class RecordedSimulator(DummySimulator):
        def createSimulation(self, scene, **kwargs):
            return RecordedSimulation(scene, drift=self.drift, **kwargs)

    # The original template helper is intentionally Scenic code, where max is
    # distribution-aware; the replacement delegates ordinary numbers to Python.
    scenario = """
from scenic.simulators.cosim.recording import observation_ages, record_velocities

def background_observation_times():
    sim = simulation()
    observed = getattr(sim, "background_observation_times_s", None)
    if observed is None:
        return {obj.name: sim.currentTime * sim.timestep for obj in sim.objects}
    return {obj.name: time_s for obj, time_s in observed.items()}

def background_observation_ages():
    sim = simulation()
    now = sim.currentTime * sim.timestep
    return {name: None if time_s is None else max(0.0, now - time_s)
            for name, time_s in background_observation_times().items()}

ego = new Object at 0@0, with name "ego"
new Object at 10@0, with name "held"
new Object at 20@0, with name "unknown"
record {obj.name: obj.position for obj in simulation().objects} as all_positions
record VELOCITY_EXPRESSION as all_velocities
record background_observation_times() as background_observation_times_s
record AGE_EXPRESSION as background_observation_ages_s
record simulation().currentTime * simulation().timestep as timestamp
record tuple(simulation().events) as test_events
"""

    def run(velocities, ages):
        code = scenario.replace("VELOCITY_EXPRESSION", velocities).replace(
            "AGE_EXPRESSION", ages
        )
        scene, _ = compileScenic(code).generate(maxIterations=1)
        return RecordedSimulator(drift=1).simulate(scene, maxSteps=3, timestep=0.5)

    old = run(
        "{obj.name: [obj.velocity.x, obj.velocity.y, obj.velocity.z] for obj in simulation().objects}",
        "background_observation_ages()",
    )
    new = run("record_velocities(simulation().objects)", "observation_ages(simulation())")
    assert new.records == old.records
    assert new.trajectory == old.trajectory
    assert new.records["background_observation_ages_s"][-1] == (
        3,
        {"ego": 0.0, "held": 0.5, "unknown": None},
    )
    assert new.records["all_velocities"][-1] == (
        3,
        {"ego": [0, 3, 0], "held": [0, 3, 0], "unknown": [0, 3, 0]},
    )
    assert new.records["timestamp"] == [(0, 0.0), (1, 0.5), (2, 1.0), (3, 1.5)]
    assert new.records["test_events"][-1] == (3, ((1.0, "observed"),))
