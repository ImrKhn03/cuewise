"""The console's host loop moved into the SDK as `cuewise.host`; the evaluation scripts still import it by this name."""
from cuewise.host import (DETECTORS, FRAME, OVERLAP_READS, PACKET, PAUSE_READS, WINDOW, BasicDetector,  # noqa: F401
                          EnergyGate, LiveDetector, make_detector)
from cuewise.host import Host as ConsoleSession  # noqa: F401
