import logging
from collections.abc import Mapping
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from entise.constants import SEP, Types
from entise.constants import Columns as C
from entise.constants import Objects as O
from entise.core._random import method_rng
from entise.core._time import RUN_TIME_KEY, output_index, site_zone
from entise.core.base import Method
from entise.methods.electricity.utils import extract_hh_electricity_columns, run_year_chunk
from entise.methods.utils._calendar import read_profile, time_table, wall_window

logger = logging.getLogger(__name__)


class PyLPG(Method):
    """PyLPG electricity demand generation (EnTiSe standard interface).

    The Load Profile Generator simulates a plain local calendar in minutes. EnTiSe
    runs it over the local wall-clock span of the run in the object's ``timezone``
    (UTC if unset). Each row is the mean power over the interval that starts at
    its label. On the 23-hour day of the change to summer time the skipped hour is
    not read; on the 25-hour day the repeated hour is read twice.

    An object either names a predefined LPG household with ``household_type``
    (an attribute of ``pylpg.lpgdata.Households``, such as
    ``"CHR01_Couple_both_at_Work"``), which LPG simulates alone in house type
    ``HT23_No_Infrastructure_at_all``, or gives ``households`` and
    ``occupants_per_household``, for which pylpg draws the members' ages and genders.

    A predefined household is reproducible when the object has a ``seed`` or the run
    has one (``Generator.generate(..., seed=...)``): the method draws the LPG engine
    seed from :func:`~entise.core._random.method_rng`. Without either seed, LPG chooses
    its own seed and the results differ from run to run. Random members are never
    reproducible: pylpg draws their ages and genders with Python's global random
    numbers, and LPG picks their behaviour with random numbers the engine seed does
    not reach, so a seed is ignored for them with a warning.
    """

    name = "pylpg"
    types = [Types.ELECTRICITY]

    required_keys = [O.DATETIMES]
    optional_keys = {
        O.HOUSEHOLDS: None,
        O.OCCUPANTS_PER_HOUSEHOLD: None,
        O.HOUSEHOLD_TYPE: None,
        O.ENERGY_INTENSITY: None,
        O.SEED: None,
        O.TIMEZONE: None,
    }

    required_data = [O.DATETIMES]

    output_summary = {
        f"{Types.ELECTRICITY}{SEP}{C.DEMAND}[Wh]": "total electricity demand",
        f"{Types.ELECTRICITY}{SEP}{O.LOAD_MAX}[W]": "maximum electricity load",
    }
    output_timeseries = {
        f"{Types.ELECTRICITY}{SEP}{C.LOAD}[W]": "electricity load",
    }

    def generate(
        self,
        obj: dict | None = None,
        data: dict | None = None,
        results: dict | None = None,
        ts_type: str = Types.ELECTRICITY,
        **inputs,
    ) -> dict:
        """Generate an electricity load timeseries using the PyLPG backend.

        This is the public entry point for the PyLPG electricity method. It accepts
        either an object/data mapping or keyword overrides, prepares inputs,
        executes PyLPG year-by-year to produce minute-resolution household
        electricity energies, aggregates them energy-conservingly to the requested
        timestep, converts to average power [W], and returns a summary and
        timeseries dataframe.

        Notes:
        - The instants come from the O.DATETIMES table, and the local calendar
          from the object's ``timezone`` (UTC if unset).
        - Timestep must be a multiple of 60 seconds (>= 60 s). Other steps are
          rejected because PyLPG natively produces minute energies.

        Args:
            obj: Optional object dictionary providing inputs. Recognized keys:
                - O.ID: Optional identifier used in log messages.
                - O.HOUSEHOLDS: Number of households to simulate (int); required
                  without O.HOUSEHOLD_TYPE.
                - O.OCCUPANTS_PER_HOUSEHOLD: Occupants per household (int); required
                  without O.HOUSEHOLD_TYPE.
                - O.HOUSEHOLD_TYPE: Optional predefined LPG household, the name of an
                  attribute of ``pylpg.lpgdata.Households``. It replaces O.HOUSEHOLDS
                  and O.OCCUPANTS_PER_HOUSEHOLD.
                - O.SEED: Optional object seed; see the class docstring.
                - O.ENERGY_INTENSITY: Optional PyLPG energy intensity profile name.
                - O.DATETIMES: Optional override key for selecting the datetimes
                  timeseries from the data mapping.
            data: Data dictionary containing required timeseries. Must include an
                entry for O.DATETIMES that is a DataFrame with a C.DATETIME column
                of wall-clock timestamps (tz-naive or parseable strings).
            results: Unused placeholder for interface compatibility.
            ts_type: Timeseries type; defaults to Types.ELECTRICITY (ignored here).
            **inputs: Any input of the method, by its key or by its Python name (the key
                without its unit, such as ``area`` for ``area[m2]``). Keywords override the
                same keys in ``obj``. A table input, such as ``datetimes``, can be a
                DataFrame. For example:

                - ``households`` (int): Number of households to simulate.
                - ``occupants_per_household`` (int): Occupants per household.
                - ``datetimes`` (DataFrame or str): The run's datetimes, or the key of their
                  table in ``data``.
                - ``energy_intensity`` (str): PyLPG energy intensity scenario name.
                - ``household_type`` (str): Predefined LPG household.
                - ``seed`` (int): Object seed.

        Returns:
            dict: A dictionary with keys:
                - "summary": Mapping with total electricity demand [Wh] and
                  maximum load [W] over the horizon.
                - "timeseries": DataFrame with one column
                  "ELECTRICITY|load[W]" containing integer Watts indexed like
                  the input datetimes.
        """
        processed_obj, processed_data = self._process_kwargs(obj, data, ts_type, **inputs)

        processed_obj, processed_data = self._get_input_data(processed_obj, processed_data, ts_type)

        ts = calculate_timeseries(processed_obj, processed_data)

        logger.debug("[pylpg]: Generated successfully.")
        return self._format_output(ts, processed_obj, processed_data)

    def _get_input_data(self, obj: dict, data: dict, method_type: str = Types.ELECTRICITY) -> tuple[dict, dict]:
        obj_out = self.get_relevant_objects(obj, method_type)
        if obj_out.get(O.HOUSEHOLD_TYPE) is None and (
            obj_out.get(O.HOUSEHOLDS) is None or obj_out.get(O.OCCUPANTS_PER_HOUSEHOLD) is None
        ):
            raise ValueError(
                f"[pylpg] Object {obj_out.get(O.ID)!r} needs '{O.HOUSEHOLD_TYPE}', or both "
                f"'{O.HOUSEHOLDS}' and '{O.OCCUPANTS_PER_HOUSEHOLD}'."
            )
        dts_key = Method.get_with_method_backup(obj, O.DATETIMES, method_type, O.DATETIMES)
        table, step, hours = time_table(data, dts_key, site_zone(obj_out))
        data_out = {
            O.DATETIMES: table,
            "step": step,
            "hours": hours,
            "run_data": data,
            "lpg_seed": lpg_seed(data, obj_out, method_type),
        }
        return obj_out, data_out

    @staticmethod
    def _format_output(ts: pd.DataFrame, obj: dict, data: dict) -> dict:
        out_col = f"{Types.ELECTRICITY}{SEP}{C.LOAD}[W]"
        ts.columns = [out_col]

        demand_wh = int(round(float(np.dot(ts[out_col].to_numpy(dtype=float), data["hours"]))))
        load_max_w = int(round(float(ts[out_col].max())))

        summary = {
            f"{Types.ELECTRICITY}{SEP}{C.DEMAND}[Wh]": demand_wh,
            f"{Types.ELECTRICITY}{SEP}{O.LOAD_MAX}[W]": load_max_w,
        }

        ts.index = output_index(ts.index, obj, data["run_data"])

        return {"summary": summary, "timeseries": ts}


def lpg_seed(data: Mapping[str, Any], obj: Mapping[str, Any], ts_type: str) -> Optional[int]:
    """Return the LPG seed of one object, or None if neither the object nor the run has a seed.

    The seed is the first draw of the object's :func:`~entise.core._random.method_rng`
    stream, so it does not depend on the order of the objects or the number of workers.
    """
    run_seed = getattr(data.get(RUN_TIME_KEY), "seed", None)
    if obj.get(O.SEED) is None and run_seed is None:
        return None
    if obj.get(O.HOUSEHOLD_TYPE) is None:
        logger.warning(
            "[pylpg] Object %r has random household members, which LPG cannot seed; its profile is not reproducible.",
            obj.get(O.ID),
        )
        return None
    rng = method_rng(data, obj.get(O.ID), ts_type, seed=obj.get(O.SEED))
    # The LPG engine takes a 32-bit signed seed.
    return int(rng.integers(0, 2**31 - 1))


def calculate_timeseries(processed_obj: Dict[str, Any], processed_data: Dict[str, Any]) -> pd.DataFrame:
    """Compute the electricity load timeseries at the requested resolution using PyLPG.

    The function executes the PyLPG backend for all calendar years covered
    by the requested horizon, extracts household-level electricity outputs
    at minute resolution, aggregates them to the user-defined timestep in an
    energy-conserving manner, and converts the resulting energy per step
    into average power [W].

    LPG simulates a plain local calendar. EnTiSe runs it over the local
    wall-clock span of the run, one calendar year at a time, and each row of
    the run, which covers ``[t, t + step)``, takes the mean power of the same
    span of the site's legal wall clock (see :mod:`entise.methods.utils._calendar`).
    On the 23-hour day the skipped hour is not read; on the 25-hour day the
    repeated hour is read twice.

    Args:
        processed_obj: Validated object mapping containing:
            - O.HOUSEHOLD_TYPE, or O.HOUSEHOLDS and O.OCCUPANTS_PER_HOUSEHOLD
            - optional O.ENERGY_INTENSITY
        processed_data: Mapping with the run's normalized O.DATETIMES table, its step
            and the LPG seed (``"lpg_seed"``, None for an unseeded run).

    Returns:
        pandas.DataFrame: Single-column DataFrame of integer Watts indexed
        by the run's UTC instants.
    """
    obj_id: str = str(processed_obj.get(O.ID, "obj"))
    household_type: Optional[str] = processed_obj.get(O.HOUSEHOLD_TYPE)
    households: int = 1 if household_type else int(processed_obj[O.HOUSEHOLDS])
    occ: int = 0 if household_type else int(processed_obj[O.OCCUPANTS_PER_HOUSEHOLD])
    seed: Optional[int] = processed_data.get("lpg_seed")
    ei_name: Optional[str] = processed_obj.get(O.ENERGY_INTENSITY)
    zone = site_zone(processed_obj)

    axis = processed_data[O.DATETIMES].index
    step = processed_data["step"]
    dt_s = step / pd.Timedelta(1, unit="s")
    if dt_s < 60.0 or (dt_s % 60.0) != 0.0:
        raise ValueError(f"[pylpg] Unsupported timestep {dt_s}s (must be >=60s and multiple of 60s)")

    # LPG simulates a plain local calendar in minutes. Run it over the local wall-clock span of the run,
    # one calendar year at a time.
    start, end = wall_window(axis, zone, step)
    start, end = start.floor("min"), end.ceil("min")

    minute_chunks: List[pd.DataFrame] = []
    for year in range(start.year, (end - pd.Timedelta(1, unit="us")).year + 1):
        chunk_start = max(start, pd.Timestamp(year, 1, 1))
        chunk_end = min(end, pd.Timestamp(year + 1, 1, 1))
        logger.info("[pylpg] Running chunk id=%s year=%s start=%s end=%s", obj_id, year, chunk_start, chunk_end)
        minute_chunks.append(
            run_year_chunk(
                obj_id=obj_id,
                year=year,
                start=chunk_start,
                end=chunk_end,
                households=households,
                occupants_per_household=occ,
                energy_intensity_name=ei_name,
                household_type=household_type,
                seed=None if seed is None else (seed + year - start.year) % (2**31 - 1),
            )
        )

    df_min_all = pd.concat(minute_chunks).sort_index()

    # Minute energies [kWh] per household; their sum is the mean power of each minute.
    energy_kwh = extract_hh_electricity_columns(df_min_all, households).sum(axis=1)
    minutes = pd.date_range(start, end, freq="min", inclusive="left")
    energy_kwh = energy_kwh.groupby(level=0).sum()
    missing = minutes.difference(energy_kwh.index)
    if len(missing):
        raise ValueError(
            f"[pylpg] The engine returned no value for {len(missing)} minutes of local time, "
            f"the first at {missing[0]:%Y-%m-%d %H:%M}."
        )
    power_w = energy_kwh.reindex(minutes) * 60_000.0

    load_w = read_profile(power_w, axis, zone, step, name="pylpg")
    return pd.DataFrame({"pylpg": np.round(load_w).astype(int)}, index=axis)
