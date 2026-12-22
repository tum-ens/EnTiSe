"""The benchmark pads an example to more objects than it has, with unique ids."""

import os

import pandas as pd

from entise.constants import Objects as O
from examples.benchmark import benchmark_one, scale_objects
from examples.utils import load_input, run_simulation

EXAMPLES = os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, "examples")
EXAMPLE = "hvac_1r1c"  # 9 objects, each with rows in the id-keyed windows table


def _inputs() -> tuple[pd.DataFrame, dict]:
    objects, data = load_input(os.path.join(EXAMPLES, EXAMPLE), load_common_data=True)
    data[O.WEATHER] = data[O.WEATHER].iloc[:168]
    return objects, data


def test_benchmark_runs_more_objects_than_the_example_has():
    objects, data = _inputs()

    row = benchmark_one(EXAMPLE, (objects, data), workers=1, num_objects=len(objects) + 2, repeat=1)

    assert row["status"] == "ok", row["error"]


def test_padded_copies_have_unique_ids_and_the_results_of_their_originals():
    objects, data = _inputs()
    n0 = len(objects)

    padded, padded_data = scale_objects(objects, data, n0 + 2)

    assert len(padded) == n0 + 2
    assert padded[O.ID].is_unique
    pd.testing.assert_frame_equal(padded.iloc[:n0], objects)
    windows = padded_data["windows"]
    pairs = [(objects[O.ID].iloc[k], padded[O.ID].iloc[n0 + k]) for k in range(2)]
    for original, copy in pairs:
        assert copy == f"{original}__1"
        own = windows.loc[windows[O.ID] == original].drop(columns=O.ID).reset_index(drop=True)
        copied = windows.loc[windows[O.ID] == copy].drop(columns=O.ID).reset_index(drop=True)
        assert len(own) > 0
        pd.testing.assert_frame_equal(copied, own)

    summary, timeseries = run_simulation(padded, padded_data, workers=1)

    for original, copy in pairs:
        pd.testing.assert_series_equal(summary.loc[copy], summary.loc[original], check_names=False)
        assert timeseries[copy].keys() == timeseries[original].keys()
        for ts_type, frame in timeseries[original].items():
            pd.testing.assert_frame_equal(timeseries[copy][ts_type], frame)
