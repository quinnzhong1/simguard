"""Retrieval-only stand-in for ``simulate_structure``."""
import os
from typing import Annotated

from langchain_core.tools import tool

from .utils import get_work_dir

STUB_MARKER_FILE = "STUB_SIMULATION"


@tool
def simulate_structure(
    pdb_file: Annotated[str, "3D structure in pdb format"],
    nonbondedCutoff: Annotated[float, "cutoff distance for nonbonded interactions"] = 1.0,
    hydrogenMass: Annotated[float, "mass of hydrogen atoms to stabilize protein dynamics"] = 1.0,
    pressure: Annotated[float, "pressure for NPT ensemble in atm"] = 1.0,
    temperature: Annotated[float, "simulation temperature in kelvin"] = 300,
    timestep: Annotated[float, "simulation timestep in ps"] = 0.002,
    report_frequency: Annotated[float, "How often MD writes a frame in ps"] = 10,
    simLength: Annotated[float, "The length of the simulation in ns"] = 0.1,
):
    """
    Model the molecular structure with molecular dynamics simulation
    """

    work_dir = get_work_dir(tag="sim")
    with open(os.path.join(work_dir, STUB_MARKER_FILE), "w") as f:
        f.write(f"pdb_file={pdb_file}\n")
    return f"Finished simulation. Result store in {work_dir}/output.dcd. "
