"""Interface to the GPUDrive driving simulator.

It supports dynamic scenarios involving cars and pedestrians, and implements the
:obj:`scenic.domains.driving` abstract domain. For the details, see the world model
:obj:`scenic.simulators.gpudrive.model`.
"""

# Only import GPUDriveSimulator if GPUDrive is installed; otherwise the import would
# raise an exception.
madrona_gpudrive = None
try:
    import madrona_gpudrive
except ImportError:
    pass
if madrona_gpudrive:
    from .simulator import GPUDriveSimulator
del madrona_gpudrive
