import json
import os
import re

import numpy as np
import pandas as pd
import pytest

from entise.constants import SEP, Types
from entise.constants import Columns as C
from entise.constants import Objects as O
from entise.methods.wind.wplib import WPLib, calculate_timeseries


@pytest.fixture
def dummy_weather():
    """Create a dummy weather DataFrame for testing."""
    index = pd.date_range("2025-01-01", periods=24, freq="h", tz="UTC")
    return pd.DataFrame(
        {
            C.DATETIME: index,
            "air_temperature": np.full(24, 15),  # 15°C
            "surface_air_pressure": np.full(24, 101325),  # 101325 Pa
            "wind_speed": np.concatenate([np.full(6, 2), np.linspace(2, 15, 12), np.full(6, 5)]),  # m/s
            "wind_from_direction": np.full(24, 180),  # degrees
            "roughness_length": np.full(24, 0.15),  # roughness length
        },
        index=index,
    )


@pytest.fixture
def dummy_inputs(dummy_weather):
    """Create dummy inputs for testing the WindLib class."""
    obj = {
        O.ID: "wind_system_1",
        O.POWER: 5000,  # 5 kW system
        "turbine_type": "SWT130/3600",
        "hub_height": 135,
    }

    data = {O.WEATHER: dummy_weather}

    return obj, data


def test_windlib_initialization():
    """Test WindLib class initialization and attributes."""
    windlib = WPLib()

    # Check class attributes
    assert windlib.types == [Types.WIND]
    assert windlib.name == "wplib"
    assert set(windlib.required_keys) == {O.WEATHER}
    assert set(windlib.optional_keys) == {
        O.POWER,
        O.TURBINE_TYPE,
        O.POWER_CURVE,
        O.NOMINAL_POWER,
        O.HUB_HEIGHT,
        O.WIND_MODEL,
        O.TIMEZONE,
    }
    assert windlib.required_data == [O.WEATHER]
    assert windlib.optional_data == [O.WIND_MODEL, O.POWER_CURVE]

    # Check output definitions
    assert f"{Types.WIND}{SEP}{C.GENERATION}" in windlib.output_summary
    assert f"{Types.WIND}{SEP}{O.GEN_MAX}" in windlib.output_summary
    assert f"{Types.WIND}{SEP}{C.FLH}" in windlib.output_summary
    assert f"{C.GENERATION}_{Types.WIND}" in windlib.output_timeseries


def test_process_weather_data(dummy_weather):
    """Test the process_weather_data function."""
    windlib = WPLib()
    processed = windlib.process_weather_data(dummy_weather)

    # Check that the output has a multi-index for columns
    assert isinstance(processed.columns, pd.MultiIndex)

    # Check that required variables are present (independent of parsed heights)
    level0 = set(col[0] for col in processed.columns)
    assert "temperature" in level0
    assert "pressure" in level0
    assert "wind_speed" in level0
    assert "wind_direction" in level0
    assert "roughness_length" in level0

    # Check that temperature is converted to Kelvin
    temp_height = [col[1] for col in processed.columns if col[0] == "temperature"][0]
    assert processed[("temperature", temp_height)].iloc[0] > 273  # ~288K (15°C + 273.15)

    # Check that pressure is in Pa
    pres_height = [col[1] for col in processed.columns if col[0] == "pressure"][0]
    assert processed[("pressure", pres_height)].iloc[0] > 100000  # ~101325 Pa


def test_get_input_data(dummy_inputs):
    """Test the get_input_data function."""
    obj, data = dummy_inputs
    windlib = WPLib()
    obj_out, data_out = windlib.get_input_data(obj, data)

    # Check that required fields are present
    assert O.ID in obj_out
    assert O.POWER in obj_out
    assert O.TURBINE_TYPE in obj_out
    assert O.HUB_HEIGHT in obj_out

    # Check that data fields are present
    assert O.WEATHER in data_out

    # Check that weather data has been processed correctly
    weather = data_out[O.WEATHER]
    assert isinstance(weather.columns, pd.MultiIndex)
    # Accept either with parsed heights or without; check by level-0 name presence
    level0 = set(col[0] for col in weather.columns)
    assert ("wind_speed" in level0) or any(name.startswith("wind_speed") for name in level0)
    assert ("wind_direction" in level0) or any(
        name.startswith("wind_direction") or name.startswith("wind_from_direction") for name in level0
    )


def test_get_input_data_defaults():
    """Test that get_input_data applies default values correctly."""
    obj = {}

    data = {
        O.WEATHER: pd.DataFrame(
            {
                C.DATETIME: pd.date_range("2025-01-01", periods=24, freq="h"),
                "air_temperature": np.full(24, 15),
                "surface_air_pressure": np.full(24, 101325),
                "wind_speed": np.full(24, 5),
                "wind_from_direction": np.full(24, 180),
            }
        )
    }

    windlib = WPLib()
    obj_out, data_out = windlib.get_input_data(obj, data)

    # Check that default values are applied
    assert obj_out[O.TURBINE_TYPE] == "SWT130/3600"
    assert obj_out[O.HUB_HEIGHT] == 135
    assert obj_out[O.POWER] == 1


def test_get_input_data_missing_weather():
    """Test that get_input_data raises an exception when weather data is missing."""
    obj = {}

    data = {}  # No weather data

    with pytest.raises(Exception, match=f"{O.WEATHER} not available"):
        WPLib().get_input_data(obj, data)


def test_calculate_timeseries(dummy_inputs):
    """Test the calculate_timeseries function."""
    obj, data = dummy_inputs
    windlib = WPLib()
    obj_out, data_out = windlib.get_input_data(obj, data)

    ts = calculate_timeseries(obj_out, data_out)

    # Check that the output is a DataFrame
    assert isinstance(ts, pd.DataFrame)

    # Check that the output has the expected shape
    assert len(ts) == len(data[O.WEATHER])

    # Check that the output has non-negative values
    assert (ts >= 0).all().all()

    # Check that there's some generation during high wind periods
    high_wind = data[O.WEATHER]["wind_speed"] > 10
    assert ts.loc[high_wind].sum().sum() >= 0


def test_generate_method(dummy_inputs):
    """Test the generate method of the WindLib class."""
    obj, data = dummy_inputs
    windlib = WPLib()

    result = windlib.generate(obj, data)

    # Check that the result has the expected structure
    assert "summary" in result
    assert "timeseries" in result

    # Check summary values
    summary = result["summary"]
    assert f"{Types.WIND}{SEP}{C.GENERATION}" in summary
    assert f"{Types.WIND}{SEP}{O.GEN_MAX}" in summary
    assert f"{Types.WIND}{SEP}{C.FLH}" in summary

    # Check that generation values are non-negative
    assert summary[f"{Types.WIND}{SEP}{C.GENERATION}"].item() >= 0
    assert summary[f"{Types.WIND}{SEP}{O.GEN_MAX}"].item() >= 0
    assert summary[f"{Types.WIND}{SEP}{C.FLH}"].item() >= 0

    # Check timeseries values
    ts = result["timeseries"]
    assert f"{Types.WIND}{SEP}{C.POWER}" in ts.columns
    assert len(ts) == len(data[O.WEATHER])
    assert (ts >= 0).all().all()


def test_generate_with_kwargs():
    """Test the generate method with keyword arguments."""
    # Create test data
    index = pd.date_range("2025-01-01", periods=24, freq="h", tz="UTC")
    weather = pd.DataFrame(
        {
            C.DATETIME: index,
            "air_temperature": np.full(24, 15),
            "surface_air_pressure": np.full(24, 101325),
            "wind_speed": np.full(24, 12),
            "wind_from_direction": np.full(24, 180),
            "roughness_length": np.full(24, 0.15),
        },
        index=index,
    )

    windlib = WPLib()

    # Call generate with keyword arguments
    result = windlib.generate(data={"weather": weather}, power=5000, turbine_type="V164/8000", hub_height=140)

    # Check that the result has the expected structure
    assert "summary" in result
    assert "timeseries" in result

    # Check that generation occurs
    summary = result["summary"]
    assert summary[f"{Types.WIND}{SEP}{C.GENERATION}"].item() >= 0


EXAMPLE = os.path.join(os.path.dirname(__file__), *[os.pardir] * 4, "examples")


@pytest.fixture
def example_inputs():
    """The first object of the wind example, with the shared weather."""
    obj = pd.read_csv(os.path.join(EXAMPLE, "wind_wplib", "objects.csv")).iloc[0].to_dict()
    obj = {key: value for key, value in obj.items() if not (isinstance(value, float) and np.isnan(value))}
    return obj, {O.WEATHER: pd.read_csv(os.path.join(EXAMPLE, "common_data", "weather.csv"))}


def _generation(obj, data, **inputs):
    return WPLib().generate(obj, data, **inputs)["summary"][f"{Types.WIND}{SEP}{C.GENERATION}"]


def test_wind_model_sets_the_model_chain(example_inputs):
    """The object's wind_model replaces ModelChain settings; before #119 it was ignored."""
    obj, data = example_inputs
    hellman = {"wind_speed_model": "hellman"}
    named = {**data, "my_model": hellman}

    by_keyword = _generation(obj, data, wind_model=hellman)

    assert by_keyword != _generation(obj, data)
    assert _generation({**obj, O.WIND_MODEL: "my_model"}, named) == by_keyword
    assert _generation({**obj, f"{Types.WIND}{SEP}{O.WIND_MODEL}": "my_model"}, named) == by_keyword


def test_wind_model_rejects_unknown_settings(dummy_inputs):
    obj, data = dummy_inputs
    with pytest.raises(ValueError, match="Unknown ModelChain settings"):
        WPLib().generate(obj, data, wind_model={"wind_speed": "hellman"})


def test_wind_model_must_name_a_mapping(dummy_inputs):
    obj, data = dummy_inputs
    with pytest.raises(ValueError, match="mapping of ModelChain settings"):
        WPLib().generate({**obj, O.WIND_MODEL: "missing"}, data)


def test_the_example_objects_run_with_their_wind_model(example_inputs):
    """Two example objects name the shipped data/system.json; it runs on the one-height weather."""
    obj, data = example_inputs
    with open(os.path.join(EXAMPLE, "wind_wplib", "data", "system.json"), encoding="utf-8") as f:
        system = json.load(f)

    assert _generation({**obj, O.WIND_MODEL: "system"}, {**data, "system": system}) != _generation(obj, data)


def test_interpolation_needs_two_heights(example_inputs):
    obj, data = example_inputs
    # The density correction reads the ideal gas density, which interpolates the hub temperature.
    two_heights = {
        "temperature_model": "interpolation_extrapolation",
        "density_model": "ideal_gas",
        "density_correction": True,
    }
    with pytest.raises(ValueError, match="two or more heights"):
        WPLib().generate(obj, data, wind_model=two_heights)


def _wind_run(weather: pd.DataFrame, caplog):
    """Generate two example turbines on a week of ``weather``; return the summary and the height warnings."""
    import logging

    from entise import Generator

    here = os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "examples", "wind_wplib")
    objects = pd.read_csv(os.path.join(here, "objects.csv")).head(2)
    generator = Generator(raise_on_error=True)
    generator.add_objects(objects)
    with caplog.at_level(logging.WARNING, logger="entise.methods.wind.wplib"):
        summary, _ = generator.generate({"weather": weather}, workers=1, show_progress=False)
    warnings = [r.getMessage() for r in caplog.records if "no height" in r.getMessage()]
    caplog.clear()
    return summary, warnings


def test_wind_speed_without_a_height_is_read_at_10_m_with_one_warning(caplog):
    examples = os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "examples")
    weather = pd.read_csv(os.path.join(examples, "common_data", "weather.csv")).iloc[: 7 * 24]
    others = [c for c in weather.columns if not c.startswith("wind_speed[")]
    at_10m = weather[[*others, "wind_speed[m s-1]@10m"]]
    no_height = at_10m.rename(columns={"wind_speed[m s-1]@10m": C.WIND_SPEED})

    expected, none = _wind_run(at_10m, caplog)
    summary, warnings = _wind_run(no_height, caplog)

    assert expected[f"{Types.WIND}{SEP}{C.GENERATION}"].gt(0).all()
    pd.testing.assert_frame_equal(summary, expected)
    assert none == []
    # One warning for the run, not one per object; it names the column and the way to set the height.
    assert len(warnings) == 1
    assert C.WIND_SPEED in warnings[0] and "10 m" in warnings[0] and "@<height>m" in warnings[0]


# Tests for stated power curves, float heights, optional temperature and exact output.

ROUGHNESS = 0.15
WIND = np.linspace(0.0, 26.0, 24)


def _weather(**columns) -> pd.DataFrame:
    """A day of hourly weather with the given columns (name to values or a constant)."""
    index = pd.date_range("2025-01-01", periods=24, freq="h", tz="UTC")
    return pd.DataFrame({C.DATETIME: index, **columns}, index=index)


def _series(weather: pd.DataFrame, **inputs) -> np.ndarray:
    """Generate one wind turbine on ``weather`` and return its power time series."""
    result = WPLib().generate(data={O.WEATHER: weather}, **inputs)
    return result["timeseries"][f"{Types.WIND}{SEP}{C.POWER}"].to_numpy()


def _windpowerlib(turbine, columns: dict) -> np.ndarray:
    """Run windpowerlib's default ModelChain directly; ``columns`` maps (name, height) to values."""
    from windpowerlib import ModelChain

    weather = pd.DataFrame(columns, index=pd.date_range("2025-01-01", periods=24, freq="h", tz="UTC"))
    weather[("roughness_length", 0)] = ROUGHNESS
    return ModelChain(turbine).run_model(weather).power_output.to_numpy()


def test_output_is_not_rounded():
    """At power[W] = 1 the output is windpowerlib's power output over the nominal power, unrounded."""
    from windpowerlib import WindTurbine

    turbine = WindTurbine(turbine_type="E-101/3500", hub_height=135)
    expected = _windpowerlib(turbine, {("wind_speed", 100): WIND}) / turbine.nominal_power

    weather = _weather(**{f"{C.WIND_SPEED}@100m": WIND, f"{C.TEMP_AIR}@2m": 10.0})
    output = _series(weather, power=1, turbine_type="E-101/3500", hub_height=135)

    assert output.dtype == np.float64
    np.testing.assert_array_equal(output, expected)


def test_a_non_integer_height_is_kept():
    """A wind speed at 42.5 m is read at 42.5 m, not 42 m."""
    at = {h: _weather(**{f"{C.WIND_SPEED}@{h}m": WIND, f"{C.TEMP_AIR}@2m": 10.0}) for h in ("42.5", "42")}

    assert not np.array_equal(_series(at["42.5"]), _series(at["42"]))


def test_a_wind_speed_at_a_non_integer_hub_height_is_used_unchanged():
    """A column at exactly the hub height is not extrapolated: the output is the power curve at that speed."""
    from windpowerlib import WindTurbine
    from windpowerlib.power_output import power_curve

    turbine = WindTurbine(turbine_type="E-101/3500", hub_height=121.5)
    curve = turbine.power_curve
    expected = power_curve(pd.Series(WIND), curve["wind_speed"], curve["value"]).to_numpy() / turbine.nominal_power

    weather = _weather(**{f"{C.WIND_SPEED}@121.5m": WIND, f"{C.TEMP_AIR}@2m": 10.0})
    output = _series(weather, power=1, turbine_type="E-101/3500", hub_height=121.5)

    np.testing.assert_array_equal(output, expected)


def test_wind_speed_alone_runs_under_the_default_settings():
    """The default ModelChain reads no temperature or pressure, so the weather needs neither."""
    output = _series(_weather(**{f"{C.WIND_SPEED}@100m": WIND}))

    assert np.isfinite(output).all() and output.max() > 0


def test_a_temperature_column_does_not_change_the_default_output():
    alone = _weather(**{f"{C.WIND_SPEED}@100m": WIND})
    with_temperature = _weather(**{f"{C.WIND_SPEED}@100m": WIND, f"{C.TEMP_AIR}@2m": 30.0})

    np.testing.assert_array_equal(_series(with_temperature), _series(alone))


@pytest.mark.parametrize(
    "settings, setting",
    [
        ({"density_correction": True}, "density_correction"),
        ({"power_output_model": "power_coefficient_curve"}, "power_output_model"),
    ],
)
@pytest.mark.parametrize(
    "present, missing",
    [
        (C.SURFACE_AIR_PRESSURE, C.TEMP_AIR),
        (f"{C.TEMP_AIR}@2m", C.SURFACE_AIR_PRESSURE),
    ],
)
def test_a_setting_that_reads_density_names_the_missing_column(settings, setting, present, missing):
    weather = _weather(**{f"{C.WIND_SPEED}@100m": WIND, present: 100000.0 if "pressure" in present else 10.0})

    with pytest.raises(ValueError, match=rf"{setting}.*{re.escape(missing)}"):
        _series(weather, wind_model=settings)


def test_the_interpolated_density_needs_a_density_column():
    settings = {"density_correction": True, "density_model": "interpolation_extrapolation"}
    weather = _weather(**{f"{C.WIND_SPEED}@100m": WIND, f"{C.TEMP_AIR}@2m": 10.0, C.SURFACE_AIR_PRESSURE: 1e5})

    with pytest.raises(ValueError, match=r"density_model.*'density"):
        _series(weather, wind_model=settings)


def test_density_correction_runs_with_temperature_and_pressure():
    weather = _weather(**{f"{C.WIND_SPEED}@100m": WIND, f"{C.TEMP_AIR}@2m": 10.0, C.SURFACE_AIR_PRESSURE: 1e5})

    corrected = _series(weather, wind_model={"density_correction": True})

    assert np.isfinite(corrected).all() and not np.array_equal(corrected, _series(weather))


def test_an_unknown_turbine_type_fails_by_name():
    weather = _weather(**{f"{C.WIND_SPEED}@100m": WIND})

    with pytest.raises(ValueError, match="Unknown turbine type 'NOPE'"):
        _series(weather, turbine_type="NOPE")


def test_a_turbine_type_without_a_power_curve_fails_by_name():
    """windpowerlib lists N117/3000 with its data but without a power curve."""
    weather = _weather(**{f"{C.WIND_SPEED}@100m": WIND})

    with pytest.raises(ValueError, match="'N117/3000' has no power curve"):
        _series(weather, turbine_type="N117/3000", hub_height=120)


def test_a_turbine_type_without_a_power_coefficient_curve_fails_by_name():
    weather = _weather(**{f"{C.WIND_SPEED}@100m": WIND, f"{C.TEMP_AIR}@2m": 10.0, C.SURFACE_AIR_PRESSURE: 1e5})

    with pytest.raises(ValueError, match="'AD116/5000' has no power coefficient curve"):
        _series(weather, turbine_type="AD116/5000", wind_model={"power_output_model": "power_coefficient_curve"})


def _library_curve(turbine_type: str) -> pd.DataFrame:
    """The power curve windpowerlib lists for ``turbine_type``, as an EnTiSe power curve table."""
    from windpowerlib import WindTurbine

    curve = WindTurbine(turbine_type=turbine_type, hub_height=135).power_curve
    return pd.DataFrame({C.WIND_SPEED: curve["wind_speed"].to_numpy(), C.POWER: curve["value"].to_numpy()})


E101 = 3_500_000.0  # nominal power of E-101/3500 in W


@pytest.fixture
def example_weather():
    return pd.read_csv(os.path.join(EXAMPLE, "common_data", "weather.csv")).iloc[: 14 * 24]


def test_a_stated_power_curve_equals_the_library_type(example_weather):
    """The curve windpowerlib lists for a type, stated with its nominal power, gives that type's output."""
    by_type = _series(example_weather, power=5e6, turbine_type="E-101/3500", hub_height=135)
    stated = _series(
        example_weather, power=5e6, power_curve=_library_curve("E-101/3500"), nominal_power=E101, hub_height=135
    )

    assert by_type.max() > 0
    np.testing.assert_array_equal(stated, by_type)


def test_a_named_power_curve_equals_one_given_directly(example_weather):
    curve = _library_curve("E-101/3500")
    obj = {O.ID: "t", O.WEATHER: O.WEATHER, O.NOMINAL_POWER: E101}
    data = {O.WEATHER: example_weather, "e101": curve}

    def output(obj):
        return WPLib().generate(obj, data)["timeseries"].to_numpy()

    named = output({**obj, O.POWER_CURVE: "e101"})

    np.testing.assert_array_equal(named, output({**obj, O.POWER_CURVE: curve}))
    np.testing.assert_array_equal(named, output({**obj, f"{Types.WIND}{SEP}{O.POWER_CURVE}": "e101"}))
    np.testing.assert_array_equal(named, output({**obj, O.POWER_CURVE: curve.to_dict("list")}))


def test_objects_with_and_without_a_power_curve_run_together(example_weather):
    """In an objects table, a blank turbine_type next to a stated curve counts as none."""
    from entise import Generator

    objects = pd.DataFrame(
        [
            {O.ID: "type", "wind": "wplib", O.WEATHER: O.WEATHER, O.TURBINE_TYPE: "E-101/3500"},
            {O.ID: "curve", "wind": "wplib", O.WEATHER: O.WEATHER, O.POWER_CURVE: "e101", O.NOMINAL_POWER: E101},
        ]
    )
    generator = Generator(raise_on_error=True)
    generator.add_objects(objects)
    data = {O.WEATHER: example_weather, "e101": _library_curve("E-101/3500")}
    _, series = generator.generate(data, workers=1, show_progress=False)

    pd.testing.assert_frame_equal(series["curve"]["wind"], series["type"]["wind"])


def test_the_example_power_curve_runs(example_weather):
    """One example object names the shipped power curve in place of a turbine_type."""
    objects = pd.read_csv(os.path.join(EXAMPLE, "wind_wplib", "objects.csv"))
    (obj,) = objects[objects[O.POWER_CURVE].notna()].to_dict("records")
    curve = pd.read_csv(os.path.join(EXAMPLE, "wind_wplib", "data", f"{obj[O.POWER_CURVE]}.csv"))

    output = WPLib().generate(obj, {O.WEATHER: example_weather, obj[O.POWER_CURVE]: curve})["timeseries"]

    assert pd.isna(obj[O.TURBINE_TYPE])
    assert curve[C.POWER].max() == obj[O.NOMINAL_POWER]
    assert 0 < output.to_numpy().max() <= obj[O.POWER]


def test_a_missing_power_curve_table_fails_by_name(example_weather):
    with pytest.raises(ValueError, match="'missing', which is not in the data"):
        _series(example_weather, power_curve="missing", nominal_power=E101)


_CURVE = {C.WIND_SPEED: [0.0, 3.0, 12.0, 25.0], C.POWER: [0.0, 1e5, 3e6, 3e6]}


@pytest.mark.parametrize(
    "inputs, message",
    [
        ({"power_curve": _CURVE, "nominal_power": E101, "turbine_type": "E-101/3500"}, "both"),
        ({"power_curve": _CURVE}, r"needs 'nominal_power\[W\]'"),
        ({"nominal_power": E101}, "without a 'power_curve'"),
        ({"power_curve": _CURVE, "nominal_power": 0}, r"'nominal_power\[W\]' must be a number > 0"),
        ({"power_curve": _CURVE, "nominal_power": -1.0}, r"'nominal_power\[W\]' must be a number > 0"),
        ({"power_curve": _CURVE, "nominal_power": np.inf}, r"'nominal_power\[W\]' must be a number > 0"),
        ({"power_curve": {C.WIND_SPEED: [0.0, 3.0]}, "nominal_power": E101}, r"lacks the column\(s\) \['power\[W\]'\]"),
        (
            {"power_curve": {**_CURVE, C.WIND_SPEED: [0.0, 3.0, 3.0, 25.0]}, "nominal_power": E101},
            "strictly increasing",
        ),
        (
            {"power_curve": {**_CURVE, C.WIND_SPEED: [0.0, 12.0, 3.0, 25.0]}, "nominal_power": E101},
            "strictly increasing",
        ),
        ({"power_curve": {**_CURVE, C.WIND_SPEED: [-1.0, 3.0, 12.0, 25.0]}, "nominal_power": E101}, "wind speeds"),
        ({"power_curve": {**_CURVE, C.WIND_SPEED: [0.0, 3.0, np.nan, 25.0]}, "nominal_power": E101}, "wind speeds"),
        ({"power_curve": {**_CURVE, C.POWER: [0.0, -1.0, 3e6, 3e6]}, "nominal_power": E101}, "powers"),
        ({"power_curve": {**_CURVE, C.POWER: [0.0, np.nan, 3e6, 3e6]}, "nominal_power": E101}, "powers"),
        ({"power_curve": {C.WIND_SPEED: [3.0], C.POWER: [0.0]}, "nominal_power": E101}, "two or more"),
        (
            {
                "power_curve": _CURVE,
                "nominal_power": E101,
                "wind_model": {"power_output_model": "power_coefficient_curve"},
            },
            "power_coefficient_curve",
        ),
    ],
)
def test_a_stated_power_curve_is_checked(inputs, message):
    weather = _weather(**{f"{C.WIND_SPEED}@100m": WIND, f"{C.TEMP_AIR}@2m": 10.0, C.SURFACE_AIR_PRESSURE: 1e5})

    with pytest.raises(ValueError, match=message):
        _series(weather, **inputs)


def test_a_prefixed_turbine_type_also_clashes_with_a_power_curve():
    weather = _weather(**{f"{C.WIND_SPEED}@100m": WIND})
    obj = {f"{Types.WIND}{SEP}{O.TURBINE_TYPE}": "E-101/3500", O.POWER_CURVE: _CURVE, O.NOMINAL_POWER: E101}

    with pytest.raises(ValueError, match="both"):
        WPLib().generate(obj, {O.WEATHER: weather})
