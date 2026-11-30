"""Run AlpaSim's service_entry.py with this folder importable, for dynamics.model
`alpasim_vehicle:MuSyncVehicleModel`. AlpaSim's launcher clears PYTHONPATH.

Usage: python -I controller_service.py ALPASIM/tools/apptainer/service_entry.py --module ... [args]
"""

import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    entry = sys.argv[1]
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.argv = [entry, *sys.argv[2:]]
    runpy.run_path(entry, run_name="__main__")
