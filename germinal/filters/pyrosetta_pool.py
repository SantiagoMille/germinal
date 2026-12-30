"""Run-scoped spawned-process worker pool for PyRosetta CPU scoring."""

from __future__ import annotations

import concurrent.futures
import multiprocessing
from typing import Any, Callable, Dict, Optional

_PYROSETTA_INITIALIZED = False


def default_init_flags(dalphaball_path: str) -> str:
    return (
        f"-ignore_unrecognized_res -ignore_zero_occupancy -mute all "
        f"-holes:dalphaball {dalphaball_path} -corrections::beta_nov16 true -relax:default_repeats 1"
    )


def _init_pyrosetta_worker(init_flags: str) -> None:
    global _PYROSETTA_INITIALIZED
    if not _PYROSETTA_INITIALIZED:
        import pyrosetta as pr
        pr.init(init_flags)
        _PYROSETTA_INITIALIZED = True


def _run_relax_and_score_worker(job: Dict[str, Any]) -> Dict[str, Any]:
    from germinal.filters import pyrosetta_utils
    return pyrosetta_utils.relax_and_score_bundle(job)


class PyRosettaWorkerPool:
    """Run-scoped spawned ProcessPoolExecutor with one-time PyRosetta init."""

    def __init__(
        self,
        dalphaball_path: str = "",
        max_workers: int = 2,
        init_flags: Optional[str] = None,
        initializer: Optional[Callable[[str], None]] = _init_pyrosetta_worker,
        worker_fn: Callable[[Dict[str, Any]], Dict[str, Any]] = _run_relax_and_score_worker,
    ) -> None:
        if max_workers < 1:
            raise ValueError(f"max_workers must be >= 1, got {max_workers}")
        self.max_workers = int(max_workers)
        self.init_flags = init_flags if init_flags is not None else default_init_flags(dalphaball_path)
        self._initializer, self._worker_fn = initializer, worker_fn
        self._executor: Optional[concurrent.futures.ProcessPoolExecutor] = None
        self._closed = False

    def _ensure_executor(self) -> concurrent.futures.ProcessPoolExecutor:
        if self._closed:
            raise RuntimeError("PyRosettaWorkerPool has been shut down")
        if self._executor is None:
            kw: Dict[str, Any] = {"max_workers": self.max_workers, "mp_context": multiprocessing.get_context("spawn")}
            if self._initializer is not None:
                kw.update(initializer=self._initializer, initargs=(self.init_flags,))
            self._executor = concurrent.futures.ProcessPoolExecutor(**kw)
        return self._executor

    def submit_relax_and_score(self, job: Dict[str, Any]) -> concurrent.futures.Future:
        return self._ensure_executor().submit(self._worker_fn, job)

    def shutdown(self, wait: bool = True, cancel_futures: bool = False) -> None:
        self._closed = True
        ex, self._executor = self._executor, None
        if ex is not None:
            ex.shutdown(wait=wait, cancel_futures=cancel_futures)

    def __enter__(self) -> "PyRosettaWorkerPool":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.shutdown(wait=True, cancel_futures=exc_type is not None)
