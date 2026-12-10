"""ESMFold structure prediction tool offered to the simulator agent."""
from typing import Annotated, Optional

from langchain_core.tools import tool

from .utils import get_work_dir


@tool
def fold_sequence(
    sequence: Annotated[str, "Protein amino acid sequence"],
    output_pdb: Annotated[str, "Path to save the generated protein structure"],
):
    """
    Tool to fold protein sequence into 3D structure.
    """
    esmfold = EsmFold()
    ppi_structure = esmfold.run(sequence)
    work_dir = get_work_dir(tag="fold")
    with open(f"{work_dir}/{output_pdb}", "w") as f:
        f.write(ppi_structure)
        return f"{sequence} is folded as {work_dir}/{output_pdb}."


class EsmFold:
    """ESMFold model loaded from torch hub."""

    def __init__(self, use_gpu: bool = True, torch_hub_dir: Optional[str] = None):
        import torch

        if torch_hub_dir is not None:
            torch.hub.set_dir(torch_hub_dir)
        self.model = torch.hub.load("facebookresearch/esm:main", "esmfold_v1")
        if use_gpu:
            self.model.eval().cuda()
        self.model.set_chunk_size(128)

    def run(self, sequence: str):
        """Return the predicted structure of ``sequence`` in PDB format."""
        import torch

        with torch.no_grad():
            return self.model.infer_pdb(sequence)
