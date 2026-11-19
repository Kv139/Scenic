"""Read complete co-simulation records without retaining observations between calls."""


def record_velocities(objects):
    """Record every object's current velocity using the dashboard's list schema."""
    velocities = {}
    for obj in objects:
        name = obj.name
        velocity = obj.velocity
        velocities[name] = [velocity.x, velocity.y, velocity.z]
    return velocities


def observation_ages(simulation):
    """Return named observation ages, including unknown and held background states.

    The adapter computes ages in ordinary Python, avoiding Scenic's distribution
    wrapper for ``max`` on each actor. Older adapters fall back to their timestamp
    mapping; adapters without observation tracking update all objects each tick.
    Nothing is cached, so repeated record evaluations see current state.
    """
    ages = getattr(simulation, "background_observation_ages_s", None)
    if ages is not None:
        return {obj.name: age for obj, age in ages.items()}

    now = simulation.currentTime * simulation.timestep
    observed = getattr(simulation, "background_observation_times_s", None)
    if observed is None:
        return {obj.name: 0.0 for obj in simulation.objects}
    return {
        obj.name: None if time_s is None else max(0.0, now - time_s)
        for obj, time_s in observed.items()
    }
