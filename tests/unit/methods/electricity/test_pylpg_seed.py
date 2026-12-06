"""PyLPG: predefined households and seeds (no engine needed)."""

import sys
import types

import pandas as pd
import pytest

from entise.constants import Columns as C
from entise.constants import Objects as O
from entise.core.generator import Generator
from entise.methods.electricity.pylpg import PyLPG, lpg_seed
from entise.methods.electricity.utils import run_year_chunk


def _fake_pylpg(monkeypatch, tmp_path, calls):
    """Install a stand-in pylpg that records the engine seed and the request."""

    def frame(startdate, enddate, value):
        idx = pd.date_range(startdate, enddate, freq="min", inclusive="left")
        return pd.DataFrame({"Electricity_HH1": value}, index=idx)

    def execute_lpg_tsib(**kwargs):
        calls.append({"path": "tsib", "seed": None})
        return frame(kwargs["startdate"], kwargs["enddate"], 1.0)

    def execute_lpg_single_household(year, householdref, housetype, **kwargs):
        calls.append({"path": "single", "seed": kwargs["random_seed"], "household": householdref, "house": housetype})
        return frame(kwargs["startdate"], kwargs["enddate"], 2.0)

    pylpg = types.ModuleType("pylpg")
    pylpg.__file__ = str(tmp_path / "__init__.py")
    execution = types.ModuleType("pylpg.lpg_execution")
    execution.execute_lpg_tsib = execute_lpg_tsib
    execution.execute_lpg_single_household = execute_lpg_single_household
    bindings = types.ModuleType("pylpg.lpgpythonbindings")
    bindings.EnergyIntensityType = types.SimpleNamespace(Random="Random")
    bindings.CalcOption = types.SimpleNamespace(JsonHouseholdSumFiles="JsonHouseholdSumFiles")
    lpgdata = types.ModuleType("pylpg.lpgdata")
    lpgdata.Households = types.SimpleNamespace(CHR01_Couple_both_at_Work="ref-CHR01")
    lpgdata.HouseTypes = types.SimpleNamespace(HT23_No_Infrastructure_at_all="HT23")
    pylpg.lpg_execution, pylpg.lpgpythonbindings, pylpg.lpgdata = execution, bindings, lpgdata
    for name, module in {
        "pylpg": pylpg,
        "pylpg.lpg_execution": execution,
        "pylpg.lpgpythonbindings": bindings,
        "pylpg.lpgdata": lpgdata,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)


def _chunk(**kwargs):
    args = dict(
        obj_id="a",
        year=2023,
        start=pd.Timestamp("2023-01-01 00:00"),
        end=pd.Timestamp("2023-01-01 01:00"),
        households=1,
        occupants_per_household=2,
        energy_intensity_name=None,
    )
    args.update(kwargs)
    return run_year_chunk(**args)


def test_household_type_runs_that_household_seeded_in_ht23(tmp_path, monkeypatch):
    calls = []
    _fake_pylpg(monkeypatch, tmp_path, calls)
    df = _chunk(household_type="CHR01_Couple_both_at_Work", seed=17)
    assert len(df) == 60
    assert calls == [{"path": "single", "seed": 17, "household": "ref-CHR01", "house": "HT23"}]


def test_unknown_household_type_is_an_error(tmp_path, monkeypatch):
    _fake_pylpg(monkeypatch, tmp_path, [])
    with pytest.raises(ValueError, match="Unknown household_type"):
        _chunk(household_type="CHR99_Nobody")


def test_random_members_ignore_a_seed_with_a_warning(caplog):
    with caplog.at_level("WARNING"):
        assert lpg_seed({}, {O.ID: "a", O.SEED: 5, O.HOUSEHOLDS: 1}, "electricity") is None
    assert "cannot seed" in caplog.text


def test_unseeded_random_members_keep_the_engine_default(tmp_path, monkeypatch):
    calls = []
    _fake_pylpg(monkeypatch, tmp_path, calls)
    _chunk()
    assert calls[0]["seed"] is None


def test_lpg_seed_follows_object_and_run_seeds():
    hh = {O.HOUSEHOLD_TYPE: "CHR01_Couple_both_at_Work"}
    obj = {O.ID: "a", O.SEED: 3, **hh}
    assert lpg_seed({}, obj, "electricity") == lpg_seed({}, obj, "electricity")
    assert lpg_seed({}, {O.ID: "a", **hh}, "electricity") is None
    assert lpg_seed({}, {O.ID: "a", O.SEED: 4, **hh}, "electricity") != lpg_seed({}, obj, "electricity")


def test_object_needs_a_household_type_or_counts():
    dts = pd.DataFrame({C.DATETIME: pd.date_range("2023-01-01", periods=4, freq="h", tz="UTC")})
    with pytest.raises(ValueError, match="household_type"):
        PyLPG()._get_input_data({O.ID: "a", O.HOUSEHOLDS: 1, O.DATETIMES: O.DATETIMES}, {O.DATETIMES: dts})


def test_run_seed_gives_each_object_its_own_reproducible_profile(tmp_path, monkeypatch):
    calls = []
    _fake_pylpg(monkeypatch, tmp_path, calls)
    dts = pd.DataFrame({C.DATETIME: pd.date_range("2023-01-01", periods=2, freq="h", tz="UTC")})
    objects = pd.DataFrame(
        {
            O.ID: ["a", "b"],
            "electricity": ["pylpg", "pylpg"],
            O.HOUSEHOLD_TYPE: ["CHR01_Couple_both_at_Work"] * 2,
            O.DATETIMES: [O.DATETIMES] * 2,
        }
    )

    def seeds(order):
        calls.clear()
        gen = Generator()
        gen.add_objects(objects.iloc[order])
        gen.generate({O.DATETIMES: dts}, workers=1, seed=42)
        return {c["seed"] for c in calls}, [c["seed"] for c in calls]

    first, _ = seeds([0, 1])
    assert len(first) == 2 and None not in first
    assert seeds([1, 0])[0] == first
