import numpy as np
import pandas as pd
import pytest

import entise.methods.hp.defaults as defs
from entise.constants import Columns as C
from entise.constants import Objects as O
from entise.constants import Types
from entise.methods.hp.ruhnau import Ruhnau


@pytest.fixture
def dummy_weather():
    """Create a dummy weather DataFrame for testing."""
    index = pd.date_range("2025-01-01", periods=24, freq="h", tz="UTC")

    # Create temperature data with daily variation
    air_temp = 5 + 5 * np.sin(np.linspace(0, 2 * np.pi, 24))  # Varies between 0 and 10°C
    soil_temp = 8 + 2 * np.sin(np.linspace(0, 2 * np.pi, 24))  # Varies between 6 and 10°C
    water_temp = np.full(24, 10)  # Constant 10°C

    return pd.DataFrame(
        {C.DATETIME: index, C.TEMP_AIR: air_temp, C.TEMP_SOIL: soil_temp, C.TEMP_WATER_GROUND: water_temp}, index=index
    )


@pytest.fixture
def dummy_inputs(dummy_weather):
    """Create dummy inputs for testing the Ruhnau class."""
    obj = {
        O.ID: "hp_system_1",
        O.HP_SOURCE: defs.HP_AIR,
        O.HP_SINK: defs.RADIATOR,
        O.TEMP_SINK: 40,
        O.GRADIENT_SINK: -1.0,
        O.TEMP_WATER: 50,
        O.CORRECTION_FACTOR: 0.85,
        O.WEATHER: "weather",
    }

    data = {"weather": dummy_weather}

    return obj, data


def test_ruhnau_initialization():
    """Test Ruhnau class initialization and attributes."""
    ruhnau = Ruhnau()

    # Check class attributes
    assert ruhnau.types == [Types.HP]
    assert ruhnau.name == "ruhnau"
    assert set(ruhnau.required_keys) == {O.WEATHER}
    assert set(ruhnau.optional_keys) == {
        O.HP_SOURCE,
        O.HP_SINK,
        O.TEMP_SINK,
        O.GRADIENT_SINK,
        O.TEMP_WATER,
        O.CORRECTION_FACTOR,
        O.COP_COEFFICIENTS,
        O.HP_SYSTEM,
        O.MIN_TEMP_LIFT,
        O.TIMEZONE,
    }
    assert ruhnau.required_data == [O.WEATHER]
    assert ruhnau.optional_data == [O.HP_SYSTEM]

    # Check output definitions
    assert f"{Types.HP}:{Types.HEATING}_avg[1]" in ruhnau.output_summary
    assert f"{Types.HP}:{Types.HEATING}_min[1]" in ruhnau.output_summary
    assert f"{Types.HP}:{Types.HEATING}_max[1]" in ruhnau.output_summary
    assert f"{Types.HP}:{Types.DHW}_avg[1]" in ruhnau.output_summary
    assert f"{Types.HP}:{Types.DHW}_min[1]" in ruhnau.output_summary
    assert f"{Types.HP}:{Types.DHW}_max[1]" in ruhnau.output_summary
    assert f"{Types.HP}:{Types.HEATING}[1]" in ruhnau.output_timeseries
    assert f"{Types.HP}:{Types.DHW}[1]" in ruhnau.output_timeseries


def test_generate_method(dummy_inputs):
    """Test the generate method of the Ruhnau class."""
    obj, data = dummy_inputs
    ruhnau = Ruhnau()

    result = ruhnau.generate(obj, data)

    # Check that the result has the expected structure
    assert "summary" in result
    assert "timeseries" in result

    # Check summary values
    summary = result["summary"]
    assert f"{Types.HP}:{Types.HEATING}_avg[1]" in summary
    assert f"{Types.HP}:{Types.HEATING}_min[1]" in summary
    assert f"{Types.HP}:{Types.HEATING}_max[1]" in summary
    assert f"{Types.HP}:{Types.DHW}_avg[1]" in summary
    assert f"{Types.HP}:{Types.DHW}_min[1]" in summary
    assert f"{Types.HP}:{Types.DHW}_max[1]" in summary

    # Check that COP values are positive and within reasonable range
    assert summary[f"{Types.HP}:{Types.HEATING}_avg[1]"] > 0
    assert summary[f"{Types.HP}:{Types.HEATING}_avg[1]"] < 10  # Reasonable upper bound
    assert summary[f"{Types.HP}:{Types.DHW}_avg[1]"] > 0
    assert summary[f"{Types.HP}:{Types.DHW}_avg[1]"] < 10  # Reasonable upper bound

    # Check timeseries values
    ts = result["timeseries"]
    assert f"{Types.HP}:{Types.HEATING}[1]" in ts.columns
    assert f"{Types.HP}:{Types.DHW}[1]" in ts.columns
    assert len(ts) == len(data["weather"])
    assert (ts > 0).all().all()  # All COP values should be positive


def test_different_heat_pump_sources(dummy_weather):
    """Test COP calculation for different heat pump sources."""
    ruhnau = Ruhnau()

    # Test air source heat pump
    air_obj = {
        O.ID: "air_hp",
        O.HP_SOURCE: defs.HP_AIR,
        O.HP_SINK: defs.RADIATOR,
        O.TEMP_SINK: 40,
        O.GRADIENT_SINK: -1.0,
        O.TEMP_WATER: 50,
        O.WEATHER: "weather",
    }

    # Test ground source heat pump
    ground_obj = {
        O.ID: "ground_hp",
        O.HP_SOURCE: defs.HP_SOIL,
        O.HP_SINK: defs.RADIATOR,
        O.TEMP_SINK: 40,
        O.GRADIENT_SINK: -1.0,
        O.TEMP_WATER: 50,
        O.WEATHER: "weather",
    }

    # Test water source heat pump
    water_obj = {
        O.ID: "water_hp",
        O.HP_SOURCE: defs.HP_WATER,
        O.HP_SINK: defs.RADIATOR,
        O.TEMP_SINK: 40,
        O.GRADIENT_SINK: -1.0,
        O.TEMP_WATER: 50,
        O.WEATHER: "weather",
    }

    data = {"weather": dummy_weather}

    # Generate results for each heat pump type
    air_result = ruhnau.generate(air_obj, data)
    ground_result = ruhnau.generate(ground_obj, data)
    water_result = ruhnau.generate(water_obj, data)

    # Check that all results have the expected structure
    for result in [air_result, ground_result, water_result]:
        assert "summary" in result
        assert "timeseries" in result

    # Check that ground and water source heat pumps have higher COP than air source
    # This is expected due to more stable source temperatures
    assert (
        ground_result["summary"][f"{Types.HP}:{Types.HEATING}_avg[1]"]
        > air_result["summary"][f"{Types.HP}:{Types.HEATING}_avg[1]"]
    )
    assert (
        water_result["summary"][f"{Types.HP}:{Types.HEATING}_avg[1]"]
        > air_result["summary"][f"{Types.HP}:{Types.HEATING}_avg[1]"]
    )


def test_different_heat_sink_types(dummy_weather):
    """Test COP calculation for different heat sink types."""
    ruhnau = Ruhnau()

    # Test floor heating (low temperature)
    floor_obj = {
        O.ID: "floor_heating",
        O.HP_SOURCE: defs.HP_AIR,
        O.HP_SINK: defs.FLOOR,
        O.TEMP_SINK: 30,
        O.GRADIENT_SINK: -0.5,
        O.TEMP_WATER: 50,
        O.WEATHER: "weather",
    }

    # Test radiator heating (medium temperature)
    radiator_obj = {
        O.ID: "radiator_heating",
        O.HP_SOURCE: defs.HP_AIR,
        O.HP_SINK: defs.RADIATOR,
        O.TEMP_SINK: 40,
        O.GRADIENT_SINK: -1.0,
        O.TEMP_WATER: 50,
        O.WEATHER: "weather",
    }

    data = {"weather": dummy_weather}

    # Generate results for each sink type
    floor_result = ruhnau.generate(floor_obj, data)
    radiator_result = ruhnau.generate(radiator_obj, data)

    # Check that all results have the expected structure
    for result in [floor_result, radiator_result]:
        assert "summary" in result
        assert "timeseries" in result

    # Check that floor heating (lower temperature) has higher COP than radiator heating
    assert (
        floor_result["summary"][f"{Types.HP}:{Types.HEATING}_avg[1]"]
        > radiator_result["summary"][f"{Types.HP}:{Types.HEATING}_avg[1]"]
    )


def test_custom_coefficients(dummy_inputs):
    """Test COP calculation with custom coefficients."""
    obj, data = dummy_inputs
    ruhnau = Ruhnau()

    # Generate result with default coefficients
    default_result = ruhnau.generate(obj, data)

    # Generate result with custom coefficients
    custom_coefficients = {
        "a": 0.0008,  # Modified coefficient (default for air is 0.000464)
        "b": -0.12,  # Modified coefficient (default for air is -0.0941)
        "c": 7.0,  # Modified coefficient (default for air is 6.08)
    }

    # Create a copy of the object and add cop_coefficients directly to it
    custom_obj = obj.copy()
    custom_obj["cop_coefficients"] = custom_coefficients

    custom_result = ruhnau.generate(custom_obj, data)

    # Check that both results have the expected structure
    assert "summary" in default_result
    assert "timeseries" in default_result
    assert "summary" in custom_result
    assert "timeseries" in custom_result

    # Check that the custom coefficients produce different COP values
    assert (
        custom_result["summary"][f"{Types.HP}:{Types.HEATING}_avg[1]"]
        != default_result["summary"][f"{Types.HP}:{Types.HEATING}_avg[1]"]
    )
    assert (
        custom_result["summary"][f"{Types.HP}:{Types.DHW}_avg[1]"]
        != default_result["summary"][f"{Types.HP}:{Types.DHW}_avg[1]"]
    )


def test_missing_weather_data():
    """Test that an error is raised when weather data is missing."""
    obj = {O.ID: "hp_system_error", O.HP_SOURCE: defs.HP_AIR, O.HP_SINK: defs.RADIATOR, O.WEATHER: "missing_weather"}

    data = {}  # No weather data

    ruhnau = Ruhnau()

    # Check that an error is raised
    # The actual error is an AttributeError when trying to access columns of None
    with pytest.raises((ValueError, AttributeError)):
        ruhnau.generate(obj, data)


def test_default_values(dummy_weather):
    """Test that default values are applied correctly."""
    obj = {
        O.ID: "hp_system_defaults",
        O.WEATHER: "weather",
        # No other parameters specified
    }

    data = {"weather": dummy_weather}

    ruhnau = Ruhnau()
    result = ruhnau.generate(obj, data)

    # Check that the result has the expected structure
    assert "summary" in result
    assert "timeseries" in result

    # Check that COP values are calculated (indicating defaults were applied)
    assert result["summary"][f"{Types.HP}:{Types.HEATING}_avg[1]"] > 0
    assert result["summary"][f"{Types.HP}:{Types.DHW}_avg[1]"] > 0


def test_temperature_relationship(dummy_weather):
    """Test that COP values decrease as temperature difference increases."""
    # Create a modified weather dataset with varying temperatures
    modified_weather = dummy_weather.copy()

    # Create a range of temperatures from -10 to 20°C
    temperatures = np.linspace(-10, 20, len(modified_weather))
    modified_weather[C.TEMP_AIR] = temperatures

    obj = {
        O.ID: "hp_system_temp_test",
        O.HP_SOURCE: defs.HP_AIR,
        O.HP_SINK: defs.RADIATOR,
        O.TEMP_SINK: 40,  # Fixed sink temperature
        O.GRADIENT_SINK: 0,  # No gradient
        O.WEATHER: "weather",
    }

    data = {"weather": modified_weather}

    ruhnau = Ruhnau()
    result = ruhnau.generate(obj, data)

    # Get the COP time series
    cop_series = result["timeseries"][f"{Types.HP}:{Types.HEATING}[1]"]

    # Check that COP increases as outdoor temperature increases (smaller temperature difference)
    # We can check this by comparing the first half (colder) with the second half (warmer)
    first_half_avg = cop_series.iloc[: len(cop_series) // 2].mean()
    second_half_avg = cop_series.iloc[len(cop_series) // 2 :].mean()

    assert second_half_avg > first_half_avg


def test_reference_values():
    """Test COP calculation against when2heat at points of the paper's three heat pump types."""
    # Create a weather dataset with specific temperatures
    index = pd.date_range("2025-01-01", periods=3, freq="h", tz="UTC")

    # 1. Air source heat pump, outdoor temp = 0°C, radiator (40°C): lift 40 K
    # 2. Ground source heat pump, soil temp = 10°C (brine 5°C), floor heating (30°C): lift 25 K
    # 3. Water source heat pump, water temp = 10°C (source 5°C), radiator (40°C): lift 35 K

    weather_data = pd.DataFrame(
        {C.DATETIME: index, C.TEMP_AIR: [0, 0, 0], C.TEMP_SOIL: [10, 10, 10], C.TEMP_WATER_GROUND: [10, 10, 10]},
        index=index,
    )

    data = {"weather": weather_data}

    ruhnau = Ruhnau()

    # Test air source heat pump
    air_obj = {
        O.ID: "air_reference",
        O.HP_SOURCE: defs.HP_AIR,
        O.HP_SINK: defs.RADIATOR,
        O.TEMP_SINK: 40,
        O.GRADIENT_SINK: 0,
        O.WEATHER: "weather",
    }

    # Test ground source heat pump
    ground_obj = {
        O.ID: "ground_reference",
        O.HP_SOURCE: defs.HP_SOIL,
        O.HP_SINK: defs.FLOOR,
        O.TEMP_SINK: 30,
        O.GRADIENT_SINK: 0,
        O.WEATHER: "weather",
    }

    # Test water source heat pump
    water_obj = {
        O.ID: "water_reference",
        O.HP_SOURCE: defs.HP_WATER,
        O.HP_SINK: defs.RADIATOR,
        O.TEMP_SINK: 40,
        O.GRADIENT_SINK: 0,
        O.WEATHER: "weather",
    }

    # Generate results
    air_result = ruhnau.generate(air_obj, data)
    ground_result = ruhnau.generate(ground_obj, data)
    water_result = ruhnau.generate(water_obj, data)

    # Check against reference values (with some tolerance)
    air_cop = air_result["summary"][f"{Types.HP}:{Types.HEATING}_avg[1]"]
    ground_cop = ground_result["summary"][f"{Types.HP}:{Types.HEATING}_avg[1]"]
    water_cop = water_result["summary"][f"{Types.HP}:{Types.HEATING}_avg[1]"]

    # The summary rounds to two decimals.
    assert air_cop == pytest.approx(_quadratic(_WHEN2HEAT[defs.HP_AIR], 40), abs=0.005)
    assert ground_cop == pytest.approx(_quadratic(_WHEN2HEAT[defs.HP_SOIL], 25), abs=0.005)
    assert water_cop == pytest.approx(_quadratic(_WHEN2HEAT[defs.HP_WATER], 35), abs=0.005)


def test_prefixed_keys_take_precedence(dummy_inputs):
    """An ``hp:`` key overrides the plain key, as for every other method (#119)."""
    obj, data = dummy_inputs
    plain = Ruhnau().generate(obj, data)["summary"]
    prefixed = Ruhnau().generate({**obj, f"{Types.HP}:{O.CORRECTION_FACTOR}": 0.5}, data)["summary"]
    same = Ruhnau().generate({**obj, O.CORRECTION_FACTOR: 0.5}, data)["summary"]

    assert prefixed == same
    assert prefixed != plain


# -- a named hp_system table -------------------------------------------------------------------------------------------

_SYSTEM = {
    "heat_pump_parameters": {O.HP_SOURCE: defs.HP_AIR, "coeffs": {"a": 0.0005, "b": -0.09, "c": 6.58}},
    "heating_parameters": {O.HP_SINK: defs.RADIATOR, O.TEMP_SINK: 40, O.GRADIENT_SINK: -1.0},
    "dhw_parameters": {O.HP_SINK: defs.WATER, O.TEMP_SINK: 50, O.GRADIENT_SINK: 0},
}


def _system_obj(**keys):
    return {O.ID: "hp1", O.WEATHER: "weather", O.CORRECTION_FACTOR: 0.85, **keys}


def _same(result, expected):
    pd.testing.assert_frame_equal(result["timeseries"], expected["timeseries"])
    assert result["summary"] == expected["summary"]


def test_a_named_hp_system_table_is_used(dummy_weather):
    by_keys = Ruhnau().generate(
        _system_obj(
            **{O.HP_SOURCE: defs.HP_AIR, O.HP_SINK: defs.RADIATOR, O.TEMP_SINK: 40, O.GRADIENT_SINK: -1.0},
            **{O.TEMP_WATER: 50, O.COP_COEFFICIENTS: _SYSTEM["heat_pump_parameters"]["coeffs"]},
        ),
        {"weather": dummy_weather},
    )

    by_table = Ruhnau().generate(
        _system_obj(**{O.HP_SYSTEM: "my_system"}), {"weather": dummy_weather, "my_system": _SYSTEM}
    )

    _same(by_table, by_keys)


def test_a_missing_hp_system_table_names_it(dummy_weather):
    message = r"^Object 'hp1' names the hp_system table 'my_system', which is not in the data\.$"
    with pytest.raises(ValueError, match=message):
        Ruhnau().generate(_system_obj(**{O.HP_SYSTEM: "my_system"}), {"weather": dummy_weather, "other": _SYSTEM})


def test_a_blank_hp_system_counts_as_none(dummy_weather):
    keys = {O.HP_SOURCE: defs.HP_AIR, O.HP_SINK: defs.RADIATOR}
    without = Ruhnau().generate(_system_obj(**keys), {"weather": dummy_weather})

    _same(Ruhnau().generate(_system_obj(**{O.HP_SYSTEM: " "}, **keys), {"weather": dummy_weather}), without)


# -- Ruhnau et al. (2019) and when2heat --------------------------------------------------------------------------------
# The reference is the when2heat code behind the paper's dataset: scripts/cop.py and input/cop/cop_parameters.csv
# (https://github.com/oruhnau/when2heat). The expected values are computed here from that file's coefficients and
# when2heat's steps, not from the method's own table.

_WHEN2HEAT = {  # c, b, a from cop_parameters.csv
    defs.HP_AIR: (6.08, -0.0941, 0.000464),
    defs.HP_SOIL: (10.29, -0.2084, 0.001322),
    defs.HP_WATER: (9.99, -0.2049, 0.001249),
}
_HEATING = f"{Types.HP}:{Types.HEATING}[1]"
_DHW = f"{Types.HP}:{Types.DHW}[1]"


def _quadratic(coeffs, lift, min_lift=15.0):
    c, b, a = coeffs
    lift = max(lift, min_lift)
    return 0.85 * (c + b * lift + a * lift**2)


def _point_weather(air, soil=None, groundwater=None):
    index = pd.date_range("2025-01-01", periods=1, freq="h", tz="UTC")
    columns = {C.TEMP_AIR: [air]}
    if soil is not None:
        columns[C.TEMP_SOIL] = [soil]
    if groundwater is not None:
        columns[C.TEMP_WATER_GROUND] = [groundwater]
    return pd.DataFrame(columns, index=index)


def _point_cop(source, weather, sink, column=_HEATING, **keys):
    obj = {
        O.ID: "point",
        O.WEATHER: "weather",
        O.HP_SOURCE: source,
        O.HP_SINK: defs.RADIATOR,
        O.TEMP_SINK: sink,
        O.GRADIENT_SINK: 0,
        **keys,
    }
    return Ruhnau().generate(obj, {"weather": weather})["timeseries"][column].iloc[0]


@pytest.mark.parametrize(
    ("source", "weather", "sink", "lift", "expected"),
    [
        # Air at -12 C into a 55 C sink.
        (defs.HP_AIR, {"air": -12, "soil": 5}, 55, 67, 1.5795),
        # Soil at 5 C: the brine is 5 K colder, at 0 C.
        (defs.HP_SOIL, {"air": 10, "soil": 5}, 35, 35, 3.9231),
        # The default groundwater of 10 C: the source is 5 C.
        (defs.HP_WATER, {"air": 10, "soil": 5}, 35, 30, 4.2220),
    ],
    ids=["air", "soil", "water"],
)
def test_cop_matches_when2heat(source, weather, sink, lift, expected):
    cop = _point_cop(source, _point_weather(**weather), sink)

    assert _quadratic(_WHEN2HEAT[source], lift) == pytest.approx(expected, abs=5e-5)
    assert cop == pytest.approx(_quadratic(_WHEN2HEAT[source], lift), rel=1e-12)


@pytest.mark.parametrize(
    ("source", "weather"),
    [(defs.HP_SOIL, {"soil": 8}), (defs.HP_WATER, {"groundwater": 8})],
    ids=["soil", "water"],
)
def test_ground_and_water_sources_are_5_k_below_their_temperature(source, weather):
    """The source is 5 K colder than the soil or groundwater, so the lift grows by 5 K."""
    coeffs = {"a": 0.001, "b": -0.15, "c": 8.0}
    cop = _point_cop(source, _point_weather(air=0, **weather), 40, **{O.COP_COEFFICIENTS: coeffs})
    air_at_3 = _point_cop(defs.HP_AIR, _point_weather(air=3), 40, **{O.COP_COEFFICIENTS: coeffs})

    assert cop == pytest.approx(air_at_3, rel=1e-12)
    assert cop == pytest.approx(_quadratic((8.0, -0.15, 0.001), 37), rel=1e-12)

    warmer = _point_cop(source, _point_weather(air=0, **{k: v + 4 for k, v in weather.items()}), 40)
    colder = _point_cop(source, _point_weather(air=0, **weather), 40)
    assert colder < warmer


def test_lift_is_bounded_below_at_15_k():
    at_15 = _point_cop(defs.HP_AIR, _point_weather(air=20), 35)

    assert _point_cop(defs.HP_AIR, _point_weather(air=25), 35) == pytest.approx(at_15, rel=1e-12)
    assert _point_cop(defs.HP_AIR, _point_weather(air=30), 35) == pytest.approx(at_15, rel=1e-12)
    assert at_15 == pytest.approx(_quadratic(_WHEN2HEAT[defs.HP_AIR], 15), rel=1e-12)
    # Above the bound, the quadratic applies unchanged.
    assert _point_cop(defs.HP_AIR, _point_weather(air=15), 35) == pytest.approx(
        _quadratic(_WHEN2HEAT[defs.HP_AIR], 20, min_lift=-np.inf), rel=1e-12
    )


def test_min_temperature_lift_is_a_key():
    weather = _point_weather(air=25)
    lower = _point_cop(defs.HP_AIR, weather, 35, **{O.MIN_TEMP_LIFT: 5})
    higher = _point_cop(defs.HP_AIR, weather, 35, **{O.MIN_TEMP_LIFT: 20})

    assert lower == pytest.approx(_quadratic(_WHEN2HEAT[defs.HP_AIR], 10, min_lift=5), rel=1e-12)
    assert higher == pytest.approx(_quadratic(_WHEN2HEAT[defs.HP_AIR], 20), rel=1e-12)
    prefixed = _point_cop(defs.HP_AIR, weather, 35, **{f"{Types.HP}:{O.MIN_TEMP_LIFT}": 5, O.MIN_TEMP_LIFT: 20})
    assert prefixed == pytest.approx(lower, rel=1e-12)


def test_dhw_cop_matches_when2heat():
    """The DHW sink is 50 C; a water source at the default groundwater sits at 5 C."""
    dhw = _point_cop(defs.HP_WATER, _point_weather(air=0), 35, column=_DHW)

    assert dhw == pytest.approx(_quadratic(_WHEN2HEAT[defs.HP_WATER], 45), rel=1e-12)


def test_custom_coefficients_keep_their_values():
    """Custom coefficients are used as given; the offset and the lower bound apply to them too."""
    coeffs = {"a": 0.0005, "b": -0.09, "c": 6.58}
    system = {
        "heat_pump_parameters": {O.HP_SOURCE: defs.HP_SOIL, "coeffs": coeffs},
        "heating_parameters": {O.HP_SINK: defs.RADIATOR, O.TEMP_SINK: 40, O.GRADIENT_SINK: 0},
        "dhw_parameters": {O.HP_SINK: defs.WATER, O.TEMP_SINK: 50, O.GRADIENT_SINK: 0},
    }
    weather = _point_weather(air=0, soil=8)
    data = {"weather": weather, "system": system}
    obj = {O.ID: "custom", O.WEATHER: "weather", O.HP_SYSTEM: "system"}
    by_table = Ruhnau().generate(obj, data)["timeseries"]

    by_key = _point_cop(defs.HP_SOIL, weather, 40, **{O.COP_COEFFICIENTS: coeffs})
    expected = _quadratic((6.58, -0.09, 0.0005), 40 - (8 - 5))
    assert by_table[_HEATING].iloc[0] == pytest.approx(expected, rel=1e-12)
    assert by_key == pytest.approx(expected, rel=1e-12)
    assert by_table[_DHW].iloc[0] == pytest.approx(_quadratic((6.58, -0.09, 0.0005), 50 - (8 - 5)), rel=1e-12)

    warm = _point_weather(air=0, soil=30)
    assert Ruhnau().generate(obj, {**data, "weather": warm})["timeseries"][_HEATING].iloc[0] == pytest.approx(
        _quadratic((6.58, -0.09, 0.0005), 15), rel=1e-12
    )
