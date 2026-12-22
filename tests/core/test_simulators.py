import itertools
import random

import pytest

import scenic
from scenic.core.object_types import Object
from scenic.core.simulators import (
    DummySimulation,
    DummySimulator,
    Simulation,
    SimulationCreationError,
    SimulatorGroup,
    TerminatedSimulationException,
)
from scenic.core.vectors import Orientation
from tests.utils import (
    OrientationSimulation,
    OrientationSimulator,
    compileScenic,
    sampleResultFromScene,
    sampleSceneFrom,
)


def test_old_style_simulator():
    with pytest.raises(RuntimeError) as e:

        class MySimulation(Simulation):
            def run(*args, **kwargs):
                assert False

    assert "old-style simulation API" in str(e)

    with pytest.raises(RuntimeError) as e:

        class MySimulation(Simulation):
            def createObject(*args, **kwargs):
                assert False

    assert "old-style simulation API" in str(e)


def test_simulator_destruction():
    sim = DummySimulator()
    scene = sampleSceneFrom("ego = new Object")
    sim.simulate(scene, maxSteps=1)
    sim.destroy()
    with pytest.raises(RuntimeError) as e:
        sim.simulate(scene, maxSteps=1)
    assert "simulator cannot run additional simulations" in str(e)
    with pytest.raises(RuntimeError) as e:
        sim.destroy()
    assert "destroy() called twice" in str(e)


def test_simulator_stepped():
    simulator = DummySimulator()
    scene = sampleSceneFrom("ego = new Object")

    with simulator.simulateStepped(scene, maxSteps=5) as simulation:
        while simulation.result is None:
            simulation.advance()

        assert simulation.result is not None
        assert simulation.currentTime == 5

        # advance() should do nothing but raise an exception
        # if the simulation is already terminated
        with pytest.raises(TerminatedSimulationException):
            simulation.advance()

        assert simulation.currentTime == 5

    # Ensure all values are preserved after leaving the context manager
    assert simulation.result is not None
    assert simulation.currentTime == 5


def test_simulator_failed_setup():
    """A failure creating an object cleans up, and later simulations still run."""
    destroyed = []

    class TestSimulation(DummySimulation):
        def createObjectInSimulator(self, obj):
            if len(self.objects) == 2:
                raise SimulationCreationError("cannot create the second object")

        def destroy(self):
            destroyed.append(len(self.objects))
            super().destroy()

    class TestSimulator(DummySimulator):
        def createSimulation(self, scene, **kwargs):
            return TestSimulation(scene, **kwargs)

    scene = sampleSceneFrom(
        """
        behavior Foo():
            take 1
        ego = new Object with behavior Foo
        new Object at 10@10
        """
    )
    with pytest.raises(SimulationCreationError, match="second object"):
        TestSimulator().simulate(scene, maxSteps=1)
    assert destroyed == [2]
    result = DummySimulator().simulate(scene, maxSteps=1)
    assert result is not None

    # A start refused because another simulation is running leaves that one alone.
    with DummySimulator().simulateStepped(scene, maxSteps=2) as simulation:
        with pytest.raises(AssertionError):
            TestSimulator().simulate(scene, maxSteps=1)
        simulation.advance()
        simulation.advance()
    assert simulation.currentTime == 2
    assert destroyed == [2]


def test_simulator_set_property():
    class TestSimulation(DummySimulation):
        def createObjectInSimulator(self, obj):
            super().createObjectInSimulator(obj)
            obj.foo = "bar"

    class TestSimulator(DummySimulator):
        def createSimulation(self, scene, **kwargs):
            return TestSimulation(scene, drift=self.drift, **kwargs)

    scenario = compileScenic(
        """
        class TestObj:
            foo: None

        ego = new TestObj

        record ego.foo as test_val_1
        record initial ego.foo as test_val_2
        record final ego.foo as test_val_3
    """
    )

    scene, _ = scenario.generate(maxIterations=1)
    simulator = TestSimulator()
    result = simulator.simulate(scene, maxSteps=2)
    assert result is not None
    assert result.records["test_val_1"] == [(0, "bar"), (1, "bar"), (2, "bar")]
    assert result.records["test_val_2"] == result.records["test_val_3"] == "bar"


def test_simulator_bad_scheduler():
    class TestSimulation(DummySimulation):
        def scheduleForAgents(self):
            # Don't include the last agent
            return self.agents[:-1]

    class TestSimulator(DummySimulator):
        def createSimulation(self, scene, **kwargs):
            return TestSimulation(scene, **kwargs)

    scenario = compileScenic(
        """
        behavior Foo():
            take 1

        class TestObj:
            allowCollisions: True
            behavior: Foo

        for _ in range(5):
            new TestObj
        """
    )

    scene, _ = scenario.generate(maxIterations=1)
    simulator = TestSimulator()
    with pytest.raises(RuntimeError):
        result = simulator.simulate(scene, maxSteps=2)


@pytest.mark.slow
def test_simulator_group():
    scenario = compileScenic(
        """
        behavior Foo():
            while True:
                require Range(0,1) < 0.99
                wait

        new Object with behavior Foo()
        """
    )

    for numWorkers, serialized, scene_stream, sim_stream in itertools.product(
        [1, 2], [True, False], [True, False], [True, False]
    ):
        if scene_stream:
            scenes = scenario.generateStream(
                200, numWorkers=numWorkers, serialized=serialized, iterationCount=False
            )
        else:
            scenes, _ = scenario.generateBatch(
                200, numWorkers=numWorkers, serialized=serialized
            )

        sim_group = SimulatorGroup(
            numWorkers=2, simulatorClass=DummySimulator, mute=False
        )

        simulate_params = {"maxSteps": 10}

        if sim_stream:
            results = tuple(
                result
                for _, result in sim_group.simulateStream(
                    scenario,
                    scenes,
                    simulateParams=simulate_params,
                    serialized=serialized,
                )
            )
        else:
            results = sim_group.simulateBatch(
                scenario, scenes, simulateParams=simulate_params, serialized=serialized
            )

        assert any(val is None for val in results)
        assert any(val is not None for val in results)


def test_simulator_group_deterministic():
    scenario = compileScenic(
        """
        behavior Foo():
            while True:
                require Range(0,1) < 0.99
                wait

        new Object with behavior Foo()
        """
    )

    seed = random.getrandbits(32)

    scenic.setSeed(seed)
    scenes, _ = scenario.generateBatch(200, serialized=True)

    sim_group = SimulatorGroup(numWorkers=4, simulatorClass=DummySimulator, mute=False)
    simulate_params = {"maxSteps": 10}

    results1 = tuple(
        result
        for _, result in sim_group.simulateStream(
            scenario, scenes, simulateParams=simulate_params, deterministic=True
        )
    )

    scenic.setSeed(seed)
    scenes, _ = scenario.generateBatch(200, serialized=True)

    sim_group = SimulatorGroup(numWorkers=4, simulatorClass=DummySimulator, mute=False)
    simulate_params = {"maxSteps": 10}

    results2 = tuple(
        result
        for _, result in sim_group.simulateStream(
            scenario, scenes, simulateParams=simulate_params, deterministic=True
        )
    )

    assert len(results1) == len(results2)
    assert all((v1 is None) == (v2 is None) for v1, v2 in zip(results1, results2))


# Simulators providing orientation directly


def test_provides_orientation():
    scene = sampleSceneFrom(
        """
        ego = new Object
        record ego.orientation as orientation
        record ego.yaw as yaw
        record ego.pitch as pitch
        record ego.roll as roll
        record ego.heading as heading
        """
    )
    result = OrientationSimulator(spin=0.1).simulate(scene, maxSteps=2)
    for step in range(3):
        expected = Orientation._fromEuler(0.1 * step, 0.2, 0.3)
        assert result.records["orientation"][step][1] == expected
        assert result.records["yaw"][step][1] == pytest.approx(0.1 * step)
        assert result.records["pitch"][step][1] == pytest.approx(0.2)
        assert result.records["roll"][step][1] == pytest.approx(0.3)
        assert result.records["heading"][step][1] == pytest.approx(0.1 * step)


def test_provides_orientation_local():
    """Euler angles are derived in the frame of the parent orientation."""
    scene = sampleSceneFrom(
        """
        ego = new Object with parentOrientation (0, 0.2, 0.3)
        record ego.yaw as yaw
        record ego.pitch as pitch
        record ego.roll as roll
        record ego.orientation as orientation
        """
    )
    result = OrientationSimulator().simulate(scene, maxSteps=1)
    # The simulator reports the same orientation as the parent orientation, so the
    # local angles are all zero.
    assert result.records["orientation"][1][1] == Orientation._fromEuler(0, 0.2, 0.3)
    for prop in ("yaw", "pitch", "roll"):
        assert result.records[prop][1][1] == pytest.approx(0, abs=1e-12)


def test_derived_properties_are_lazy():
    """Derived properties are recomputed only when actually used."""
    present = []

    class LazySimulation(OrientationSimulation):
        def updateObjects(self):
            super().updateObjects()
            obj = self.objects[0]
            present.append({prop for prop in props if prop in obj.__dict__})

    class LazySimulator(DummySimulator):
        def createSimulation(self, scene, **kwargs):
            return LazySimulation(scene, **kwargs)

    props = ("orientation", "yaw", "pitch", "roll")
    scene = sampleSceneFrom("ego = new Object")
    LazySimulator().simulate(scene, maxSteps=2)
    # `orientation` is provided by the simulator, while nothing reads the Euler
    # angles, so they should never be recomputed.
    assert present == [{"orientation"}] * 3


def test_unknown_property():
    """Deriving properties on demand must not change the error for unknown ones."""
    obj = Object._with()
    with pytest.raises(AttributeError) as e:
        obj.notAProperty
    assert "'Object' object has no attribute 'notAProperty'" in str(e.value)
