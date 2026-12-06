"""
Helper utilities for the PyLPG method
"""

import contextlib
import logging
import os
import shutil
import tempfile
from typing import Dict, Optional

import pandas as pd

from entise._optional import requires_extra
from entise.constants import Columns as C

logger = logging.getLogger(__name__)


@contextlib.contextmanager
def _silence_fds():
    """Temporarily redirect OS-level stdout/stderr (fd 1 and 2) to os.devnull.
    Silences output from native extensions and child processes.

    Notes:
    - On Windows, low-level fd redirection can raise WinError 1 ("Incorrect function") in
      native/CLR code paths used by pylpg. To keep benchmarks stable, we disable
      fd-level silencing on Windows and simply yield (no-op). If needed, set the
      env var ENTISE_PYLPG_SILENCE_FDS=1 to force silencing (use with caution).
    """
    # No-op on Windows by default to avoid sporadic WinError 1 from native libs
    if os.name == "nt" and os.environ.get("ENTISE_PYLPG_SILENCE_FDS", "0") != "1":
        yield
        return

    devnull_fd = os.open(os.devnull, os.O_RDWR)
    try:
        saved_out = os.dup(1)
        saved_err = os.dup(2)
        try:
            os.dup2(devnull_fd, 1)
            os.dup2(devnull_fd, 2)
            yield
        finally:
            # Restore original fds
            os.dup2(saved_out, 1)
            os.dup2(saved_err, 2)
            os.close(saved_out)
            os.close(saved_err)
    finally:
        os.close(devnull_fd)


def run_year_chunk(
    *,
    obj_id: str,
    year: int,
    start: pd.Timestamp,
    end: pd.Timestamp,
    households: int,
    occupants_per_household: int,
    energy_intensity_name: Optional[str],
    household_type: Optional[str] = None,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """
    Run PyLPG for one chunk (minute resolution). Returns a DataFrame indexed by datetime.

    With ``household_type`` LPG simulates that predefined household alone in house type
    ``HT23_No_Infrastructure_at_all``, and ``seed`` seeds the LPG engine (None leaves it
    unseeded). Otherwise LPG simulates ``households`` households of
    ``occupants_per_household`` random members; that run cannot be seeded, because LPG
    picks the members' behaviour with random numbers the seed does not reach.
    """
    with requires_extra("electricity-pylpg", "pylpg", feature="PyLPG"):
        import pylpg
        from pylpg.lpg_execution import execute_lpg_tsib
        from pylpg.lpgpythonbindings import EnergyIntensityType

        if household_type:
            from pylpg import lpgdata
            from pylpg.lpg_execution import execute_lpg_single_household
            from pylpg.lpgpythonbindings import CalcOption

    household_ref = None
    if household_type:
        household_ref = getattr(lpgdata.Households, str(household_type), None)
        if household_ref is None:
            raise ValueError(f"[pylpg] Unknown household_type={household_type!r} for id={obj_id}")

    tmp_base = None
    prev_cwd = os.getcwd()

    try:
        # pyLPG writes its calculation folder (C1/) into the current directory,
        # so each run works in its own temporary folder. Older pyLPG releases
        # ship a C1 template, which is copied there.
        tmp_base = tempfile.mkdtemp(prefix=f"pylpg_run_{os.getpid()}_")
        work_dir = tmp_base
        src_c1 = os.path.join(os.path.dirname(pylpg.__file__), "C1")
        if os.path.isdir(src_c1):
            work_dir = os.path.join(tmp_base, "C1")
            shutil.copytree(src_c1, work_dir)

        os.chdir(work_dir)
        os.environ["PYLPG_HOME"] = work_dir
    except Exception as e:
        logger.warning("[pylpg] Could not prepare isolated PyLPG dir (continuing): %s", e)

    # Energy intensity handling:
    energy_intensity = EnergyIntensityType.Random
    if energy_intensity_name:
        try:
            energy_intensity = getattr(EnergyIntensityType, str(energy_intensity_name))
        except Exception:
            logger.warning("[pylpg] Unknown energy_intensity='%s', using Random", energy_intensity_name)

    start_s = pd.Timestamp(start).strftime("%Y-%m-%d %H:%M:%S")
    end_s = pd.Timestamp(end).strftime("%Y-%m-%d %H:%M:%S")

    try:
        # Silence all outputs from the external simulator and any native libs it loads
        with _silence_fds():
            if household_ref is not None:
                df = execute_lpg_single_household(
                    int(year),
                    household_ref,
                    lpgdata.HouseTypes.HT23_No_Infrastructure_at_all,
                    startdate=start_s,
                    enddate=end_s,
                    random_seed=seed,
                    energy_intensity=energy_intensity,
                    resolution="00:01:00",
                    # The household sums hold the electricity profile; the other result files are not read.
                    calc_options=[CalcOption.JsonHouseholdSumFiles],
                )
            else:
                df = execute_lpg_tsib(
                    year=int(year),
                    number_of_households=int(households),
                    number_of_people_per_household=int(occupants_per_household),
                    startdate=start_s,
                    enddate=end_s,
                    energy_intensity=energy_intensity,
                )
    except Exception as e:
        raise RuntimeError(f"[pylpg] Execution failed for id={obj_id} year={year}: {e}") from e
    finally:
        try:
            os.chdir(prev_cwd)
        except Exception:
            pass
        if tmp_base and os.path.exists(tmp_base):
            shutil.rmtree(tmp_base, ignore_errors=True)

    if df is None or getattr(df, "empty", True):
        raise RuntimeError(f"[pylpg] Empty output for id={obj_id} year={year}")

    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index, errors="raise")

    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)

    df = df.sort_index()
    df = df.loc[(df.index >= start) & (df.index < end)].copy()
    df.index.name = C.DATETIME
    return df


def extract_hh_electricity_columns(df_min_all: pd.DataFrame, households: int) -> pd.DataFrame:
    """
    Find HH electricity columns in PyLPG output and return a DataFrame with those columns.
    If HH columns cannot be found, tries a 'house electricity' fallback.
    """
    df_min_all = df_min_all.apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all")
    if df_min_all.empty:
        raise RuntimeError("[pylpg] Empty numeric output after coercion")

    hh_cols: Dict[int, str] = {}
    for col in df_min_all.columns:
        c = str(col)
        lc = c.lower()

        if "electric" not in lc:
            continue
        if "house" in lc:
            continue

        pos = lc.find("hh")
        if pos == -1:
            continue

        num = ""
        for ch in lc[pos + 2 :]:
            if ch.isdigit():
                num += ch
            else:
                break
        if not num:
            continue

        hh = int(num)
        if hh not in hh_cols:
            hh_cols[hh] = col

    if not hh_cols:
        house_like = [c for c in df_min_all.columns if "electric" in str(c).lower() and "house" in str(c).lower()]
        if not house_like:
            raise RuntimeError(
                "[pylpg] Could not find HH electricity columns or a House electricity column. "
                f"Columns (sample): {list(df_min_all.columns)[:40]}"
            )
        return df_min_all[[house_like[0]]].copy()

    keep_hhs = [hh for hh in sorted(hh_cols.keys()) if 1 <= hh <= households]
    if not keep_hhs:
        raise RuntimeError(f"[pylpg] No HH columns in range 1..{households}. Found: {sorted(hh_cols.keys())}")

    if len(keep_hhs) < households:
        logger.warning("[pylpg] Requested households=%s but only found HH columns: %s", households, keep_hhs)

    return df_min_all[[hh_cols[hh] for hh in keep_hhs]].copy()
