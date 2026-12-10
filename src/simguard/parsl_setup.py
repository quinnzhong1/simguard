"""Parsl configuration for one end-to-end run on one GPU."""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

from parsl.config import Config

def load_parsl_config(config: Config) -> None:
    """Load a Parsl config with **all** console output suppressed."""
    import parsl

    parsl.set_stream_logger = lambda *_a, **_kw: None

    try:
        config.initialize_logging = False
    except Exception:
        pass

    parsl.load(config)

    parsl_logger = logging.getLogger("parsl")
    parsl_logger.handlers = [
        h for h in parsl_logger.handlers
        if isinstance(h, logging.FileHandler)
    ]
    parsl_logger.propagate = False

    run_dir = config.run_dir
    if run_dir:
        log_path = Path(run_dir) / "parsl.log"
        parsl_logger.setLevel(logging.DEBUG)
        fh = logging.FileHandler(str(log_path))
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(
            logging.Formatter(
                "%(asctime)s %(name)s:%(lineno)d %(process)d %(levelname)s "
                "%(message)s"
            )
        )
        parsl_logger.addHandler(fh)

    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)


def ensure_env_bin_on_path() -> None:
    """Put this interpreter's ``bin/`` on PATH so Parsl finds its worker scripts."""
    bin_dir = os.path.dirname(sys.executable)
    parts = os.environ.get("PATH", "").split(os.pathsep)
    if bin_dir not in parts:
        os.environ["PATH"] = os.pathsep.join([bin_dir] + parts)


def make_parsl_config(run_dir: str, gpu: str, slot: int):
    """Return a single-GPU Parsl configuration; ``slot`` selects a free worker port range."""
    from parsl.config import Config
    from parsl.executors import HighThroughputExecutor
    from parsl.executors.high_throughput.executor import DEFAULT_LAUNCH_CMD
    from parsl.providers import LocalProvider

    bin_dir = os.path.dirname(sys.executable)
    assert DEFAULT_LAUNCH_CMD.startswith("process_worker_pool.py ")
    launch_cmd = f"{sys.executable} {os.path.join(bin_dir, DEFAULT_LAUNCH_CMD)}"
    interchange_cmd = [sys.executable, os.path.join(bin_dir, "interchange.py")]

    port_lo = 10000 + slot * 1000
    return Config(
        run_dir=run_dir,
        retries=1,
        executors=[
            HighThroughputExecutor(
                address="localhost",
                label="gpu_htex",
                cpu_affinity="none",
                available_accelerators=[str(gpu)],
                worker_port_range=(port_lo, port_lo + 999),
                launch_cmd=launch_cmd,
                interchange_launch_cmd=interchange_cmd,
                provider=LocalProvider(init_blocks=1, max_blocks=1,
                                       worker_init=f"export PATH={bin_dir}:$PATH"),
            ),
        ],
    )
