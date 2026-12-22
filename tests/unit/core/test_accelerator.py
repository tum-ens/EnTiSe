"""The accelerator one generation call states with ``accelerator=``.

Process workers are covered in ``tests/integration/test_reproducibility.py``, which runs
them in a fresh process.
"""

import re
import threading

import pytest

from entise import perf
from entise.constants import Keys as K
from entise.constants import Objects as O
from entise.core.generator import Generator
from entise.core.storage import TimeseriesStorage

INVALID = "Unknown accelerator mode 'fast'; expected one of ['auto', 'none', 'numba']"


class _ModeProbe(Generator):
    """Records the accelerator mode each object is computed under, without resolving it against numba."""

    def __init__(self, n: int = 4, barrier: threading.Barrier | None = None):
        super().__init__()
        self.barrier = barrier
        self.calls = 0
        self.add_objects([{O.ID: i} for i in range(n)])

    def _process_object(self, obj, data):
        self.calls += 1
        if self.barrier is not None:
            self.barrier.wait(timeout=10)
        return {O.ID: obj[O.ID], K.SUMMARY: {"mode": perf._get_accelerator_mode()}, K.TIMESERIES: {}}


class _Sink(TimeseriesStorage):
    chunk_size = 2

    def setup(self):
        pass

    def write_batch(self, timeseries):
        pass

    def finalize(self):
        pass


@pytest.fixture
def default_mode():
    """Set the process default for a test and restore it afterwards."""
    before = perf._ACCELERATOR

    def set_default(mode):
        perf.set_accelerator(mode)
        return mode

    yield set_default
    perf.set_accelerator(before)


def _modes(summary) -> set:
    return set(summary["mode"])


@pytest.mark.parametrize("workers, backend", [(1, "loky"), (2, "threading")], ids=["sequential", "threads"])
def test_a_call_runs_on_the_stated_accelerator_and_keeps_the_default(default_mode, workers, backend):
    default = default_mode("auto")
    args = {"workers": workers, "batch_size": 1, "backend": backend, "show_progress": False}

    summary, _ = _ModeProbe().generate({}, accelerator="none", **args)

    assert _modes(summary) == {"none"}
    assert perf._get_accelerator_mode() == default


@pytest.mark.parametrize("workers, backend", [(1, "loky"), (2, "threading")], ids=["sequential", "threads"])
def test_without_the_argument_a_call_uses_the_default(default_mode, workers, backend):
    default = default_mode("none")
    args = {"workers": workers, "batch_size": 1, "backend": backend, "show_progress": False}

    summary, _ = _ModeProbe().generate({}, **args)
    assert _modes(summary) == {default}

    default = default_mode("numba")
    summary, _ = _ModeProbe().generate({}, accelerator=None, **args)
    assert _modes(summary) == {default}


def test_thread_workers_use_the_mode_of_the_call():
    # Threads do not inherit the caller's context, so the mode has to travel with each task.
    with perf._use_accelerator_mode("numba"):
        summary, _ = _ModeProbe().generate({}, workers=2, batch_size=1, backend="threading", show_progress=False)
    assert _modes(summary) == {"numba"}


@pytest.mark.parametrize("workers, backend", [(1, "loky"), (2, "threading")], ids=["sequential", "threads"])
def test_iter_generate_keeps_the_stated_accelerator_for_every_chunk(default_mode, workers, backend):
    default_mode("auto")
    # The chunks are computed while the caller iterates, after iter_generate has returned.
    chunks = _ModeProbe(n=5).iter_generate(
        {}, chunk_size=2, workers=workers, batch_size=1, backend=backend, show_progress=False, accelerator="none"
    )
    summaries = list(chunks)

    assert len(summaries) == 3
    assert all(_modes(summary) == {"none"} for summary, _ in summaries)
    assert perf._get_accelerator_mode() == "auto"


def test_storage_runs_use_the_stated_accelerator(default_mode):
    default_mode("auto")
    summary, timeseries = _ModeProbe(n=5).generate(
        {}, storage=_Sink(), workers=1, show_progress=False, accelerator="none"
    )

    assert len(summary) == 5 and _modes(summary) == {"none"}
    assert timeseries == {}
    assert perf._get_accelerator_mode() == "auto"


def test_the_stated_accelerator_is_not_case_sensitive(default_mode):
    default_mode("auto")
    summary, _ = _ModeProbe().generate({}, workers=1, show_progress=False, accelerator="NONE")
    assert _modes(summary) == {"none"}


@pytest.mark.parametrize("call", ["generate", "iter_generate", "storage"])
def test_an_unknown_accelerator_fails_like_set_accelerator_before_any_object_runs(call):
    with pytest.raises(ValueError, match=re.escape(INVALID)):
        perf.set_accelerator("fast")

    probe = _ModeProbe()
    with pytest.raises(ValueError, match=re.escape(INVALID)):
        if call == "generate":
            probe.generate({}, workers=1, show_progress=False, accelerator="fast")
        elif call == "storage":
            probe.generate({}, storage=_Sink(), workers=1, show_progress=False, accelerator="fast")
        else:
            probe.iter_generate({}, workers=1, show_progress=False, accelerator="fast")
    assert probe.calls == 0


def test_concurrent_calls_each_keep_their_own_accelerator(default_mode):
    default_mode("auto")
    # Each run waits inside its object until the other run is inside its own.
    barrier = threading.Barrier(2)
    summaries = {}
    errors = []

    def run(mode):
        try:
            summaries[mode], _ = _ModeProbe(n=1, barrier=barrier).generate(
                {}, workers=1, show_progress=False, accelerator=mode
            )
        except Exception as error:  # pragma: no cover - reported below
            errors.append(error)

    threads = [threading.Thread(target=run, args=(mode,)) for mode in ("none", "numba")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert not errors, errors
    assert {mode: _modes(summary) for mode, summary in summaries.items()} == {"none": {"none"}, "numba": {"numba"}}
    assert perf._get_accelerator_mode() == "auto"
