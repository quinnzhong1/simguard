"""Working-directory helper shared by the tools."""
import os
import uuid
from datetime import datetime

def get_work_dir(tag="tag"):
    base = os.getenv("SIMGUARD_RUN_DIR")
    timestamp = datetime.now().strftime("%d%m%y-%H%M%S")
    name = f"{tag}-{timestamp}-{uuid.uuid4()}"
    work_dir = os.path.abspath(os.path.join(base or "", name))
    os.makedirs(work_dir, exist_ok=True)
    return work_dir
