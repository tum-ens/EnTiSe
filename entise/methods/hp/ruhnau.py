import logging

import pandas as pd

import entise.methods.hp.defaults as defs
from entise.constants import SEP, Types
from entise.constants import Columns as C
from entise.constants import Objects as O
from entise.core._time import RUN_TIME_KEY, output_index, run_time
from entise.core.base import Method

logger = logging.getLogger(__name__)

# Default COP coefficients per source, COP = c + b * lift + a * lift**2. They are the unrounded
# values when2heat uses (input/cop/cop_parameters.csv); Eq. (4) of the paper prints them rounded.
HP_SYSTEM = {
    defs.HP_AIR: {
        "a": 0.000464,
        "b": -0.0941,
        "c": 6.08,
    },
    defs.HP_SOIL: {
        "a": 0.001322,
        "b": -0.2084,
        "c": 10.29,
    },
    defs.HP_WATER: {
        "a": 0.001249,
        "b": -0.2049,
        "c": 9.99,
    },
}

# The soil and water sources are this much colder than the soil or groundwater temperature
# (heat transfer to the brine or an intermediate heat exchanger), in K.
SOURCE_TEMPERATURE_DROP = 5.0
SOURCES_WITH_DROP = (defs.HP_SOIL, defs.HP_WATER)

# Lower bound on the temperature lift, in K: the fit's manufacturer data have no smaller lifts.
DEFAULT_MIN_TEMP_LIFT = 15.0

# Define default temperature parameters for each sink type
DEFAULT_SINKS = {
    defs.FLOOR: {O.TEMP_SINK: 30, O.GRADIENT_SINK: -0.5},
    defs.RADIATOR: {O.TEMP_SINK: 40, O.GRADIENT_SINK: -1.0},
    defs.WATER: {O.TEMP_SINK: 50, O.GRADIENT_SINK: 0},
}

# Default correction factor
DEFAULT_CORRECTION_FACTOR = 0.85

# Strings
HP_PARAMS = "heat_pump_parameters"
HEAT_PARAMS = "heating_parameters"
DHW_PARAMS = "dhw_parameters"


class Ruhnau(Method):
    """Heat pump COP model following Ruhnau et al. (2019) and its code, when2heat.

    Purpose and scope:
    - Computes coefficient of performance (COP) time series for heat pumps from the
      temperature lift between the source (air, soil or groundwater) and the sink
      (space heating or DHW), for every time step of the weather.

    Method outline:
    - Source temperature: the air temperature for ``air``. For ``soil`` and
      ``water``, 5 K below the soil or groundwater temperature, for the heat
      transfer to the brine or an intermediate heat exchanger. The soil
      temperature defaults to an estimate from the 24-hour mean air temperature,
      the groundwater temperature to 10 °C, so the default water source is 5 °C.
    - Sink temperature: ``sink_temperature[C] + gradient_sink * T_air``. The
      defaults are 40 − T_air for radiators, 30 − 0.5 · T_air for floor heating
      and 50 °C for DHW.
    - Lift: ΔT = T_sink − T_source, bounded below by ``min_temperature_lift[K]``
      (default 15 K). The fit's manufacturer data have no smaller lifts, so the
      quadratic is not evaluated below the bound.
    - COP = (c + b · ΔT + a · ΔT²) · ``correction_factor`` (default 0.85, for
      real-world operation against the laboratory data of the fit).
    - Default coefficients (c, b, a), from when2heat's ``cop_parameters.csv``:
      air 6.08, −0.0941, 0.000464; soil 10.29, −0.2084, 0.001322; water 9.99,
      −0.2049, 0.001249. Eq. (4) of the paper prints them rounded. Coefficients
      from ``cop_coefficients`` or an ``hp_system`` table replace them; the
      source offset and the lower bound on the lift apply to them as well.
    - Provides parallel COP streams for space heating and DHW.

    Typical use:
    - Combine with HVAC load time series to estimate electrical demand of HP
      systems, or evaluate seasonal performance under different setpoints.

    References:
    - Ruhnau, O., Hirth, L., & Praktiknjo, A. (2019). Time series of heat demand
      and heat pump efficiency for energy system modeling. Scientific Data, 6, 189.
      doi:10.1038/s41597-019-0199-y
    - when2heat, scripts/cop.py and input/cop/cop_parameters.csv:
      https://github.com/oruhnau/when2heat
    """

    types = [Types.HP]
    name = "ruhnau"
    required_keys = [O.WEATHER]
    optional_keys = {
        O.HP_SOURCE: defs.DEFAULT_HP,
        O.HP_SINK: defs.DEFAULT_HEAT,
        # The sink defaults depend on the sink type; see DEFAULT_SINKS.
        O.TEMP_SINK: None,
        O.GRADIENT_SINK: None,
        O.TEMP_WATER: None,
        O.CORRECTION_FACTOR: DEFAULT_CORRECTION_FACTOR,
        O.COP_COEFFICIENTS: None,
        O.HP_SYSTEM: None,
        O.MIN_TEMP_LIFT: DEFAULT_MIN_TEMP_LIFT,
        O.TIMEZONE: None,
    }
    required_data = [O.WEATHER]
    optional_data = [O.HP_SYSTEM]
    output_summary = {
        f"{Types.HP}{SEP}{Types.HEATING}_avg[1]": "average heating COP value",
        f"{Types.HP}{SEP}{Types.HEATING}_min[1]": "minimum heating COP value",
        f"{Types.HP}{SEP}{Types.HEATING}_max[1]": "maximum heating COP value",
        f"{Types.HP}{SEP}{Types.DHW}_avg[1]": "average DHW COP value",
        f"{Types.HP}{SEP}{Types.DHW}_min[1]": "minimum DHW COP value",
        f"{Types.HP}{SEP}{Types.DHW}_max[1]": "maximum DHW COP value",
    }
    output_timeseries = {
        f"{Types.HP}{SEP}{Types.HEATING}[1]": "heating COP time series",
        f"{Types.HP}{SEP}{Types.DHW}[1]": "DHW COP time series",
    }

    input_aliases = {"temp_sink": O.TEMP_SINK, "temp_water": O.TEMP_WATER}

    def generate(
        self,
        obj: dict | None = None,
        data: dict | None = None,
        results: dict | None = None,
        ts_type: str = Types.HP,
        **inputs,
    ) -> dict:
        """Generate heat pump COP time series for both heating and DHW.

        Args:
            obj (dict, optional): Dictionary with heat pump parameters
            data (dict, optional): Dictionary with input data
            results (dict, optional): Dictionary with results from previously generated time series
            ts_type (str, optional): Time series type to generate
            **inputs: Any input of the method, by its key or by its Python name (the key
                without its unit, such as ``area`` for ``area[m2]``). Keywords override the
                same keys in ``obj``. A table input, such as ``weather``, can be a
                DataFrame. For example:

                - ``weather`` (DataFrame or str): Weather data with temperatures.
                - ``hp_source`` (str): Heat pump source type ('air', 'soil', 'water').
                - ``hp_sink`` (str): Heat sink type ('floor', 'radiator').
                - ``temp_sink`` (``sink_temperature[C]``): Temperature setting for heating.
                - ``gradient_sink`` (float): Gradient setting for heating.
                - ``temp_water`` (``water_temperature[C]``): Temperature setting for DHW.
                - ``correction_factor`` (float): Efficiency correction factor.
                - ``hp_system`` (dict or str): System configuration for the heat pump.
                - ``cop_coefficients`` (dict): Custom coefficients for the COP calculation (a, b, c).
                - ``min_temperature_lift`` (``min_temperature_lift[K]``): Lower bound on the
                  temperature lift, 15 K by default.

        Returns:
            dict: Dictionary with summary statistics and COP time series for both heating and DHW

        Raises:
            ValueError: If required parameters are missing or invalid
        """
        # Process inputs
        processed_obj, processed_data = self._process_kwargs(obj, data, ts_type, **inputs)

        # Get input data with validation
        # Read the tables once for this call; every helper below reuses this run.
        processed_data = {**processed_data, RUN_TIME_KEY: run_time(processed_data)}
        site_obj, run_data = processed_obj, processed_data
        processed_obj, processed_data = self._get_input_data(processed_obj, processed_data, ts_type)

        # Calculate heating COP time series
        heating_cop_series = _calculate_heating_cop_series(processed_obj, processed_data)

        # Calculate DHW COP time series
        dhw_cop_series = _calculate_dhw_cop_series(processed_obj, processed_data)

        index = output_index(processed_data[O.WEATHER].index, site_obj, run_data)
        return self._format_output(heating_cop_series, dhw_cop_series, processed_data, index)

    def _get_input_data(self, obj, data, method_type=Types.HP):
        """Process and validate input parameters.

        Args:
            obj (dict): Dictionary with heat pump parameters
            data (dict): Dictionary with input data

        Returns:
            tuple: Processed object, data, and custom coefficients

        Raises:
            ValueError: If required parameters are missing or invalid
        """
        obj_out = {}
        obj_out[HP_PARAMS] = {}
        obj_out[HEAT_PARAMS] = {}
        obj_out[DHW_PARAMS] = {}
        data_out = {}
        keys = self.get_relevant_objects(obj, method_type)

        # Get system parameters either from the table the object names or from its keys.
        # A blank name counts as none; a name that is not in the data raises.
        hp_system = keys.get(O.HP_SYSTEM)
        params = self.named_table(keys, data, O.HP_SYSTEM) if isinstance(hp_system, str) else None
        if params is not None:
            obj_out[HP_PARAMS] = params[HP_PARAMS]
            obj_out[HEAT_PARAMS] = params[HEAT_PARAMS]
            obj_out[DHW_PARAMS] = params[DHW_PARAMS]
        else:
            hp_source = keys[O.HP_SOURCE]
            obj_out[HP_PARAMS][O.HP_SOURCE] = hp_source

            # Check for custom coefficients first
            cop_coefficients = keys.get(O.COP_COEFFICIENTS)
            obj_out[HP_PARAMS]["coeffs"] = cop_coefficients if cop_coefficients is not None else HP_SYSTEM[hp_source]
            hp_sink = keys[O.HP_SINK]
            obj_out[HEAT_PARAMS][O.HP_SINK] = hp_sink
            obj_out[HEAT_PARAMS][O.TEMP_SINK] = keys.get(O.TEMP_SINK, DEFAULT_SINKS[hp_sink][O.TEMP_SINK])
            obj_out[HEAT_PARAMS][O.GRADIENT_SINK] = keys.get(O.GRADIENT_SINK, DEFAULT_SINKS[hp_sink][O.GRADIENT_SINK])
            dhw_sink = defs.WATER
            obj_out[DHW_PARAMS][O.HP_SINK] = dhw_sink
            obj_out[DHW_PARAMS][O.TEMP_SINK] = keys.get(O.TEMP_WATER, DEFAULT_SINKS[dhw_sink][O.TEMP_SINK])
            obj_out[DHW_PARAMS][O.GRADIENT_SINK] = DEFAULT_SINKS[dhw_sink][O.GRADIENT_SINK]

        obj_out[O.CORRECTION_FACTOR] = keys[O.CORRECTION_FACTOR]
        obj_out[O.MIN_TEMP_LIFT] = float(keys[O.MIN_TEMP_LIFT])

        # Process weather data
        weather = keys.get(O.WEATHER)
        if weather is None:
            logger.warning("No weather provided")
            raise ValueError("Weather data is required but not provided")
        run = run_time(data)
        if weather not in run:
            raise ValueError(f"Weather table '{weather}' is not in the data.")
        # The run returns a copy indexed by UTC instants, so this cannot change the caller's frame.
        weather = self._strip_weather_height(run.table(weather))
        data_out[O.WEATHER] = self._add_missing_temperature_columns(weather)

        return obj_out, data_out

    @staticmethod
    def _add_missing_temperature_columns(df):
        """Add missing temperature columns to the DataFrame.

        Args:
            df (pd.DataFrame): DataFrame to process

        Returns:
            pd.DataFrame: DataFrame with missing temperature columns added
        """
        # Check if the air temperature column is missing
        if C.TEMP_AIR not in df.columns:
            logger.warning("No air temperature column found in weather data")
            raise Warning(f"No air temperature column '{C.TEMP_AIR}' found in weather data")

        # Add soil temperature column if missing
        if C.TEMP_SOIL not in df.columns:
            logger.info("Calculating soil temperature from air temperature")
            # Mean air temperature of the last 24 hours, whatever the time step.
            df["rolling_temp"] = df[C.TEMP_AIR].rolling("24h", min_periods=1).mean()
            df[C.TEMP_SOIL] = df["rolling_temp"].apply(_calc_soil_temp)
            df = df.drop(columns=["rolling_temp"])

        # Add groundwater temperature column if missing
        if C.TEMP_WATER_GROUND not in df.columns:
            logger.info("Setting default groundwater temperature to 10°C")
            df[C.TEMP_WATER_GROUND] = 10

        return df

    @staticmethod
    def _format_output(heating_cop_series, dhw_cop_series, processed_data, index):
        """Format the output dictionary for the method.

        Args:
            summary (dict): Summary statistics
            timeseries (pd.DataFrame): Time series data

        Returns:
            dict: Formatted output dictionary
        """

        # Prepare output
        summary = {
            f"{Types.HP}{SEP}{Types.HEATING}_avg[1]": heating_cop_series.mean().round(2),
            f"{Types.HP}{SEP}{Types.HEATING}_min[1]": heating_cop_series.min().round(2),
            f"{Types.HP}{SEP}{Types.HEATING}_max[1]": heating_cop_series.max().round(2),
            f"{Types.HP}{SEP}{Types.DHW}_avg[1]": dhw_cop_series.mean().round(2),
            f"{Types.HP}{SEP}{Types.DHW}_min[1]": dhw_cop_series.min().round(2),
            f"{Types.HP}{SEP}{Types.DHW}_max[1]": dhw_cop_series.max().round(2),
        }

        timeseries = pd.DataFrame(
            {
                f"{Types.HP}{SEP}{Types.HEATING}[1]": heating_cop_series,
                f"{Types.HP}{SEP}{Types.DHW}[1]": dhw_cop_series,
            },
        )
        timeseries.index = index

        return {
            "summary": summary,
            "timeseries": timeseries,
        }


def _calc_soil_temp(t_avg):
    """Calculate soil temperature based on average air temperature.

    Based on "WP Monitor" Feldmessung von Wärmepumpenanlagen, Frauenhofer ISE, 2014.

    Args:
        t_avg (float): Average air temperature

    Returns:
        float: Calculated soil temperature
    """
    t_soil = -0.0003 * t_avg**3 + 0.0086 * t_avg**2 + 0.3047 * t_avg + 5.0647
    return t_soil


def _calculate_heating_cop_series(obj, data):
    """Calculate heating COP time series based on temperature differences.

    Args:
        obj (dict): Dictionary with heat pump parameters
        data (dict): Dictionary with input data

    Returns:
        pd.Series: Heating COP time series
    """
    weather_df = data[O.WEATHER]
    hp_source = obj[HP_PARAMS][O.HP_SOURCE]
    hp_coeffs = obj[HP_PARAMS]["coeffs"]
    temp_sink = obj[HEAT_PARAMS][O.TEMP_SINK]
    gradient_sink = obj[HEAT_PARAMS][O.GRADIENT_SINK]
    correction_factor = obj[O.CORRECTION_FACTOR]
    min_lift = obj[O.MIN_TEMP_LIFT]
    return _calculate_cop(weather_df, hp_source, hp_coeffs, temp_sink, gradient_sink, correction_factor, min_lift)


def _calculate_dhw_cop_series(obj, data):
    """Calculate DHW COP time series based on temperature differences.

    Args:
        obj (dict): Dictionary with heat pump parameters
        data (dict): Dictionary with input data

    Returns:
        pd.Series: DHW COP time series
    """
    weather_df = data[O.WEATHER]
    hp_source = obj[HP_PARAMS][O.HP_SOURCE]
    hp_coeffs = obj[HP_PARAMS]["coeffs"]
    temp_sink = obj[DHW_PARAMS][O.TEMP_SINK]
    gradient_sink = obj[DHW_PARAMS][O.GRADIENT_SINK]
    correction_factor = obj[O.CORRECTION_FACTOR]
    min_lift = obj[O.MIN_TEMP_LIFT]
    return _calculate_cop(weather_df, hp_source, hp_coeffs, temp_sink, gradient_sink, correction_factor, min_lift)


def _calculate_cop(
    weather_df,
    hp_source,
    coeffs,
    temp_sink,
    gradient_sink,
    correction_factor,
    min_lift: float = DEFAULT_MIN_TEMP_LIFT,
):
    """Calculate COP time series based on temperature differences.

    Args:
        weather_df (pd.DataFrame): Weather data containing temperature information
        hp_source (str): Heat pump source type
        coeffs (dict): Coefficients for the COP formula
        temp_sink (float): Temperature setting for the heat sink
        gradient_sink (float): Gradient for sink temperature calculation
        correction_factor (float): Efficiency correction factor
        min_lift (float, optional): Lower bound on the temperature lift in K

    Returns:
        pd.Series: COP time series
    """
    # Calculate sink temperature
    sink_temp = temp_sink + gradient_sink * weather_df[C.TEMP_AIR]

    # The soil and water sources are colder than the soil or groundwater temperature
    source_temp = weather_df[defs.SOURCE_MAP[hp_source]]
    if hp_source in SOURCES_WITH_DROP:
        source_temp = source_temp - SOURCE_TEMPERATURE_DROP

    # Temperature lift, bounded below where the fit has no data
    delta_t = (sink_temp - source_temp).clip(lower=min_lift)

    # Apply COP formula and correction factor
    cop_values = _apply_cop_formula(delta_t, coeffs) * correction_factor

    return cop_values


def _apply_cop_formula(delta_t, coeffs):
    """Apply the quadratic COP formula with the provided coefficients.

    Args:
        delta_t (pd.Series): Temperature difference series
        coeffs (dict): Coefficients for the quadratic formula with keys 'a', 'b', and 'c'

    Returns:
        pd.Series: COP values calculated using the quadratic formula

    Raises:
        KeyError: If coeffs is missing any of the required keys
    """
    # Ensure all required keys are present
    if not all(key in coeffs for key in ["a", "b", "c"]):
        raise KeyError("Coefficients must contain keys 'a', 'b', and 'c'")

    # Apply quadratic formula: c + b*x + a*x²
    return coeffs["c"] + coeffs["b"] * delta_t + coeffs["a"] * delta_t**2
