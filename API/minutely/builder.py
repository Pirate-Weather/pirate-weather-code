"""Minutely interpolation and object construction helpers."""

from __future__ import annotations

import numpy as np

from API.api_utils import (
    ensemble_vote_winner,
    fast_nearest_interp,
    map_canadian_precip_type_to_ptype,
    map_ensemble_precip_rates_to_ptype,
    map_wmo4677_to_ptype,
    wet_bulb_snow_mask,
    zero_small_values,
)
from API.constants.api_const import (
    PRECIP_IDX,
    PRECIP_NOISE_THRESHOLD_MMH,
    PRECIP_TYPE_DISPLAY,
    PRECIP_TYPES,
)
from API.constants.forecast_const import DATA_MINUTELY
from API.constants.model_const import (
    DWD_MOSMIX,
    ECMWF,
    ERA5,
    GDPS,
    GEFS,
    GEPS,
    GFS,
    HRRR,
    HRRR_SUBH,
    LIBREWXR,
    NBM,
    REPS,
    RRFS,
    RRFS_SUBH,
)
from API.constants.shared_const import MISSING_DATA
from API.utils.geo import is_in_canada
from API.utils.precip import dbz_to_rate
from API.utils.source_priority import should_gfs_precede_dwd


def _rows_with_time(model_data):
    """
    Return a model array whose time column np.interp can search.

    The merged arrays cover the whole request window from local midnight, so
    rows before a model's first lead (models without short-term history, such
    as REPS) and after its last lead have NaN times, as does any row the reader
    blanked because every variable was missing. np.interp and
    fast_nearest_interp need increasing sample times: a NaN breaks their binary
    search, and a minute that lies between two valid hours can come back NaN
    (seen at minute 0 for REPS probability and error in Canada).

    Rows outside the model's span are dropped: no data exists there, and the
    interpolation's left/right fill already marks those minutes missing. A row
    without a time inside the span keeps its NaN values and gets its time from
    its neighbours, so missing data stays missing instead of being bridged.

    A model with a single timed row is dropped too: on a future day (#689) a
    store whose last hour is the day's local midnight leaves one row, which the
    interpolations' ``[:, 0].squeeze()`` turns into a 0-d array that np.interp
    rejects, and one hour can't be interpolated across the minutes anyway.

    Returns:
        The array with a finite, increasing time column, or None when fewer
        than two rows have a time.
    """
    if model_data is None or len(model_data) == 0:
        return model_data

    times = model_data[:, 0]
    has_time = np.isfinite(times)
    if np.count_nonzero(has_time) < 2:
        return None
    if has_time.all():
        return model_data

    timed_rows = np.flatnonzero(has_time)
    trimmed = model_data[timed_rows[0] : timed_rows[-1] + 1]
    trimmed_has_time = has_time[timed_rows[0] : timed_rows[-1] + 1]
    if not trimmed_has_time.all():
        trimmed = trimmed.copy()
        row_index = np.arange(len(trimmed))
        trimmed[~trimmed_has_time, 0] = np.interp(
            row_index[~trimmed_has_time],
            row_index[trimmed_has_time],
            trimmed[trimmed_has_time, 0],
        )
    return trimmed


def _interp_cmc(minute_array_grib, model_data, categorical_columns=()):
    """Interpolate a CMC model array to the minutely time grid."""
    if model_data is None or len(model_data) == 0:
        return None

    # Standardize integer or sequence inputs into a set for fast lookup
    if isinstance(categorical_columns, int):
        cat_cols = {categorical_columns}
    else:
        cat_cols = set(categorical_columns)

    interpolation = np.zeros((len(minute_array_grib), model_data.shape[1]))
    for column in range(1, model_data.shape[1]):
        if column in cat_cols:
            interpolation[:, column] = fast_nearest_interp(
                minute_array_grib,
                model_data[:, 0].squeeze(),
                model_data[:, column],
            )
            continue
        interpolation[:, column] = np.interp(
            minute_array_grib,
            model_data[:, 0].squeeze(),
            model_data[:, column],
            left=MISSING_DATA,
            right=MISSING_DATA,
        )
    return interpolation


def _interp_gefs(minute_array_grib, gefs_data):
    """
    Interpolate GEFS data to minutely intervals.

    Args:
        minute_array_grib: Minutely time array.
        gefs_data: GEFS data array.

    Returns:
        Interpolated GEFS data.
    """
    if gefs_data is None or len(gefs_data) == 0:
        return None

    gefsMinuteInterpolation = np.zeros((len(minute_array_grib), len(gefs_data[0, :])))
    for i in range(len(gefs_data[0, :]) - 1):
        gefsMinuteInterpolation[:, i + 1] = np.interp(
            minute_array_grib,
            gefs_data[:, 0].squeeze(),
            gefs_data[:, i + 1],
            left=MISSING_DATA,
            right=MISSING_DATA,
        )
    return gefsMinuteInterpolation


def _interp_gfs(minute_array_grib, gfs_data):
    """
    Interpolate GFS data to minutely intervals.

    Args:
        minute_array_grib: Minutely time array.
        gfs_data: GFS data array.

    Returns:
        Interpolated GFS data.
    """
    if gfs_data is None or len(gfs_data) == 0:
        return None

    gfsMinuteInterpolation = np.zeros((len(minute_array_grib), len(gfs_data[0, :])))
    for i in range(len(gfs_data[0, :]) - 1):
        gfsMinuteInterpolation[:, i + 1] = np.interp(
            minute_array_grib,
            gfs_data[:, 0].squeeze(),
            gfs_data[:, i + 1],
            left=MISSING_DATA,
            right=MISSING_DATA,
        )
    return gfsMinuteInterpolation


def _interp_ecmwf(minute_array_grib, ecmwf_data):
    """
    Interpolate ECMWF data to minutely intervals.

    Args:
        minute_array_grib: Minutely time array.
        ecmwf_data: ECMWF data array.

    Returns:
        Interpolated ECMWF data.
    """
    if ecmwf_data is None or len(ecmwf_data) == 0:
        return None

    ecmwfMinuteInterpolation = np.zeros((len(minute_array_grib), len(ecmwf_data[0, :])))
    for i in range(len(ecmwf_data[0, :]) - 1):
        if i + 1 == ECMWF["ptype"]:
            ecmwfMinuteInterpolation[:, i + 1] = fast_nearest_interp(
                minute_array_grib,
                ecmwf_data[:, 0].squeeze(),
                ecmwf_data[:, i + 1],
            )
        else:
            ecmwfMinuteInterpolation[:, i + 1] = np.interp(
                minute_array_grib,
                ecmwf_data[:, 0].squeeze(),
                ecmwf_data[:, i + 1],
                left=MISSING_DATA,
                right=MISSING_DATA,
            )
    return ecmwfMinuteInterpolation


def _interp_nbm(minute_array_grib, nbm_data):
    """
    Interpolate NBM data to minutely intervals.

    Args:
        minute_array_grib: Minutely time array.
        nbm_data: NBM data array.

    Returns:
        Interpolated NBM data.
    """
    if nbm_data is None:
        return None

    nbmMinuteInterpolation = np.zeros((len(minute_array_grib), 18))
    for i in [
        NBM["accum"],
        NBM["prob"],
        NBM["rain"],
        NBM["freezing_rain"],
        NBM["snow"],
        NBM["ice"],
        NBM["temp"],
        NBM["dew"],
    ]:
        nbmMinuteInterpolation[:, i] = np.interp(
            minute_array_grib,
            nbm_data[:, 0].squeeze(),
            nbm_data[:, i],
            left=MISSING_DATA,
            right=MISSING_DATA,
        )
    return nbmMinuteInterpolation


def _interp_hrrr(minute_array_grib, hrrr_subh_data, hrrr_merged):
    """
    Interpolate HRRR data to minutely intervals.

    Args:
        minute_array_grib: Minutely time array.
        hrrr_subh_data: HRRR sub-hourly data array.
        hrrr_merged: HRRR merged data array.

    Returns:
        Interpolated HRRR data.
    """
    if hrrr_subh_data is None:
        return None

    hrrrSubHInterpolation = np.zeros(
        (len(minute_array_grib), len(hrrr_subh_data[0, :]))
    )
    for i in range(len(hrrr_subh_data[0, :]) - 1):
        hrrrSubHInterpolation[:, i + 1] = np.interp(
            minute_array_grib,
            hrrr_subh_data[:, 0].squeeze(),
            hrrr_subh_data[:, i + 1],
            left=MISSING_DATA,
            right=MISSING_DATA,
        )

    # Fallback to hourly HRRR if SubH is out of range
    if np.isnan(hrrrSubHInterpolation[1, 1]) and hrrr_merged is not None:
        for key in [
            "gust",
            "pressure",
            "temp",
            "dew",
            "wind_u",
            "wind_v",
            "intensity",
            "snow",
            "ice",
            "freezing_rain",
            "rain",
            "refc",
            "solar",
            "vis",
        ]:
            hrrrSubHInterpolation[:, HRRR_SUBH[key]] = np.interp(
                minute_array_grib,
                hrrr_merged[:, 0].squeeze(),
                hrrr_merged[:, HRRR[key]],
                left=MISSING_DATA,
                right=MISSING_DATA,
            )
    return hrrrSubHInterpolation


def _interp_rrfs(minute_array_grib, rrfs_subh_data, rrfs_merged):
    """
    Interpolate RRFS (include=rrfs) to minutely intervals in the RRFS_SUBH layout.

    The 15-minute store is used where it covers the hour; it only runs to 5 h
    and exists for CONUS only, so otherwise (and on the 13 km North American
    grid) the hourly RRFS fields fill the same columns. Columns the hourly
    store does not have stay NaN so later sources fill them.

    Returns:
        Interpolated RRFS data, or None without any RRFS data.
    """
    if rrfs_subh_data is not None:
        rrfsSubHInterpolation = np.full(
            (len(minute_array_grib), len(rrfs_subh_data[0, :])), np.nan
        )
        for i in range(len(rrfs_subh_data[0, :]) - 1):
            rrfsSubHInterpolation[:, i + 1] = np.interp(
                minute_array_grib,
                rrfs_subh_data[:, 0].squeeze(),
                rrfs_subh_data[:, i + 1],
                left=MISSING_DATA,
                right=MISSING_DATA,
            )
        if not np.isnan(rrfsSubHInterpolation[1, 1]) or rrfs_merged is None:
            return rrfsSubHInterpolation
    elif rrfs_merged is None:
        return None

    rrfsSubHInterpolation = np.full(
        (len(minute_array_grib), max(RRFS_SUBH.values()) + 1), np.nan
    )
    for key in [
        "gust",
        "pressure",
        "temp",
        "dew",
        "wind_u",
        "wind_v",
        "intensity",
        "snow",
        "ice",
        "freezing_rain",
        "rain",
        "refc",
        "solar",
        "vis",
    ]:
        rrfsSubHInterpolation[:, RRFS_SUBH[key]] = np.interp(
            minute_array_grib,
            rrfs_merged[:, 0].squeeze(),
            rrfs_merged[:, RRFS[key]],
            left=MISSING_DATA,
            right=MISSING_DATA,
        )
    return rrfsSubHInterpolation


def _interp_librewxr(minute_array_grib, librewxr_data):
    """
    Interpolate the LibreWXR radar composite to minutely intervals.

    The store holds composite reflectivity at the latest radar frame and each
    10-minute nowcast step. Minutes outside that span, and cells outside radar
    coverage (NaN in the store), stay NaN so the model intensity is kept there.
    """
    if librewxr_data is None:
        return None

    librewxrMinuteInterpolation = np.full(
        (len(minute_array_grib), librewxr_data.shape[1]), MISSING_DATA
    )
    librewxrMinuteInterpolation[:, 0] = minute_array_grib
    # The reader blanks the time column of a step with no data, so only the
    # steps with a reflectivity value define the interpolation; minutes
    # before the first or after the last of them stay NaN.
    valid = np.isfinite(librewxr_data[:, 0]) & np.isfinite(
        librewxr_data[:, LIBREWXR["refc"]]
    )
    if np.any(valid):
        librewxrMinuteInterpolation[:, LIBREWXR["refc"]] = np.interp(
            minute_array_grib,
            librewxr_data[valid, 0],
            librewxr_data[valid, LIBREWXR["refc"]],
            left=MISSING_DATA,
            right=MISSING_DATA,
        )
    return librewxrMinuteInterpolation


def _interp_era5(minute_array_grib, era5_data):
    """
    Interpolate ERA5 data to minutely intervals.

    Args:
        minute_array_grib: Minutely time array.
        era5_data: ERA5 data array.

    Returns:
        Interpolated ERA5 data.
    """
    if era5_data is None or len(era5_data) == 0:
        return None

    era5_MinuteInterpolation = np.zeros(
        (len(minute_array_grib), max(ERA5.values()) + 1)
    )
    for i in [
        ERA5["large_scale_rain_rate"],
        ERA5["convective_rain_rate"],
        ERA5["large_scale_snowfall_rate_water_equivalent"],
        ERA5["convective_snowfall_rate_water_equivalent"],
    ]:
        era5_MinuteInterpolation[:, i] = np.interp(
            minute_array_grib,
            era5_data[:, 0].squeeze(),
            era5_data[:, i],
            left=MISSING_DATA,
            right=MISSING_DATA,
        )

    era5_MinuteInterpolation[:, ERA5["precipitation_type"]] = fast_nearest_interp(
        minute_array_grib,
        era5_data[:, 0].squeeze(),
        era5_data[:, ERA5["precipitation_type"]],
    )
    era5_MinuteInterpolation[:, ERA5["prob"]] = np.interp(
        minute_array_grib,
        era5_data[:, 0].squeeze(),
        era5_data[:, ERA5["prob"]],
        left=MISSING_DATA,
        right=MISSING_DATA,
    )
    return era5_MinuteInterpolation


def _interp_dwd_mosmix(minute_array_grib, dwd_mosmix_data):
    """
    Interpolate DWD MOSMIX data to minutely intervals.

    Args:
        minute_array_grib: Minutely time array.
        dwd_mosmix_data: DWD MOSMIX data array.

    Returns:
        Interpolated DWD MOSMIX data.
    """
    if dwd_mosmix_data is None or len(dwd_mosmix_data) == 0:
        return None

    # If the station has no RR1c data at all (accum column entirely NaN or
    # MISSING_DATA), return None so the elif chain falls through to ECMWF/GFS.
    accum_col = dwd_mosmix_data[:, DWD_MOSMIX["accum"]]
    if np.all(np.isnan(accum_col) | (accum_col == MISSING_DATA)):
        return None

    dwd_mosmix_MinuteInterpolation = np.zeros(
        (len(minute_array_grib), max(DWD_MOSMIX.values()) + 1)
    )

    # Interpolate precipitation accumulation
    dwd_mosmix_MinuteInterpolation[:, DWD_MOSMIX["accum"]] = np.interp(
        minute_array_grib,
        dwd_mosmix_data[:, 0].squeeze(),
        dwd_mosmix_data[:, DWD_MOSMIX["accum"]],
        left=MISSING_DATA,
        right=MISSING_DATA,
    )

    # Temperature and dew point, for the wet-bulb type of untyped precipitation
    for i in [DWD_MOSMIX["temp"], DWD_MOSMIX["dew"]]:
        dwd_mosmix_MinuteInterpolation[:, i] = np.interp(
            minute_array_grib,
            dwd_mosmix_data[:, 0].squeeze(),
            dwd_mosmix_data[:, i],
            left=MISSING_DATA,
            right=MISSING_DATA,
        )

    # Use nearest neighbor for precipitation type (categorical data)
    dwd_mosmix_MinuteInterpolation[:, DWD_MOSMIX["ptype"]] = fast_nearest_interp(
        minute_array_grib,
        dwd_mosmix_data[:, 0].squeeze(),
        dwd_mosmix_data[:, DWD_MOSMIX["ptype"]],
    )

    return dwd_mosmix_MinuteInterpolation


def _calculate_prob(
    minute_array_grib,
    source_list,
    nbmMinuteInterpolation,
    ecmwfMinuteInterpolation,
    gefsMinuteInterpolation,
    gepsMinuteInterpolation,
    repsMinuteInterpolation,
    era5_MinuteInterpolation,
    lat,
    lon,
    prioritize_ai_models=False,
    used=None,
):
    """
    Calculate precipitation probability.

    Args:
        minute_array_grib: Minutely time array.
        source_list: List of data sources.
        nbmMinuteInterpolation: NBM interpolated data.
        ecmwfMinuteInterpolation: ECMWF interpolated data.
        gefsMinuteInterpolation: GEFS interpolated data.
        era5_MinuteInterpolation: ERA5 interpolated data.

    Returns:
        Array of precipitation probabilities.
    """
    # Sources that supplied the returned values (flags.sources)
    if used is None:
        used = set()
    InterPminute_prob = np.full(len(minute_array_grib), MISSING_DATA)

    if is_in_canada(lat, lon) and not prioritize_ai_models:
        if "reps" in source_list and repsMinuteInterpolation is not None:
            used.add("reps")
            InterPminute_prob = repsMinuteInterpolation[:, REPS["prob"]]
        elif "geps" in source_list and gepsMinuteInterpolation is not None:
            used.add("geps")
            InterPminute_prob = gepsMinuteInterpolation[:, GEPS["prob"]]
        elif "nbm" in source_list and nbmMinuteInterpolation is not None:
            used.add("nbm")
            InterPminute_prob = nbmMinuteInterpolation[:, NBM["prob"]] * 0.01
        elif "ecmwf_ifs" in source_list and ecmwfMinuteInterpolation is not None:
            used.add("ecmwf_ifs")
            InterPminute_prob = ecmwfMinuteInterpolation[:, ECMWF["prob"]]
        elif "gefs" in source_list and gefsMinuteInterpolation is not None:
            used.add("gefs")
            InterPminute_prob = gefsMinuteInterpolation[:, GEFS["prob"]]
        elif "era5" in source_list and era5_MinuteInterpolation is not None:
            used.add("era5")
            InterPminute_prob = era5_MinuteInterpolation[:, ERA5["prob"]] * 0.01
        InterPminute_prob[InterPminute_prob < 0.05] = 0
        return InterPminute_prob

    if prioritize_ai_models:
        if should_gfs_precede_dwd(lat, lon):
            if "gefs" in source_list and gefsMinuteInterpolation is not None:
                used.add("gefs")
                InterPminute_prob = gefsMinuteInterpolation[:, GEFS["prob"]]
            elif "ecmwf_ifs" in source_list and ecmwfMinuteInterpolation is not None:
                used.add("ecmwf_ifs")
                InterPminute_prob = ecmwfMinuteInterpolation[:, ECMWF["prob"]]
            elif "nbm" in source_list and nbmMinuteInterpolation is not None:
                used.add("nbm")
                InterPminute_prob = nbmMinuteInterpolation[:, NBM["prob"]] * 0.01
            elif "geps" in source_list and gepsMinuteInterpolation is not None:
                used.add("geps")
                InterPminute_prob = gepsMinuteInterpolation[:, GEPS["prob"]]
            elif "era5" in source_list and era5_MinuteInterpolation is not None:
                used.add("era5")
                InterPminute_prob = era5_MinuteInterpolation[:, ERA5["prob"]] * 0.01
        else:
            if "ecmwf_ifs" in source_list and ecmwfMinuteInterpolation is not None:
                used.add("ecmwf_ifs")
                InterPminute_prob = ecmwfMinuteInterpolation[:, ECMWF["prob"]]
            elif "nbm" in source_list and nbmMinuteInterpolation is not None:
                used.add("nbm")
                InterPminute_prob = nbmMinuteInterpolation[:, NBM["prob"]] * 0.01
            elif "gefs" in source_list and gefsMinuteInterpolation is not None:
                used.add("gefs")
                InterPminute_prob = gefsMinuteInterpolation[:, GEFS["prob"]]
            elif "geps" in source_list and gepsMinuteInterpolation is not None:
                used.add("geps")
                InterPminute_prob = gepsMinuteInterpolation[:, GEPS["prob"]]
            elif "era5" in source_list and era5_MinuteInterpolation is not None:
                used.add("era5")
                InterPminute_prob = era5_MinuteInterpolation[:, ERA5["prob"]] * 0.01
        InterPminute_prob[InterPminute_prob < 0.05] = 0
        return InterPminute_prob

    if "nbm" in source_list and nbmMinuteInterpolation is not None:
        used.add("nbm")
        InterPminute_prob = nbmMinuteInterpolation[:, NBM["prob"]] * 0.01
    elif "ecmwf_ifs" in source_list and ecmwfMinuteInterpolation is not None:
        used.add("ecmwf_ifs")
        InterPminute_prob = ecmwfMinuteInterpolation[:, ECMWF["prob"]]
    elif "gefs" in source_list and gefsMinuteInterpolation is not None:
        used.add("gefs")
        InterPminute_prob = gefsMinuteInterpolation[:, GEFS["prob"]]
    elif "geps" in source_list and gepsMinuteInterpolation is not None:
        used.add("geps")
        InterPminute_prob = gepsMinuteInterpolation[:, GEPS["prob"]]
    elif "era5" in source_list and era5_MinuteInterpolation is not None:
        used.add("era5")
        InterPminute_prob = era5_MinuteInterpolation[:, ERA5["prob"]] * 0.01

    InterPminute_prob[InterPminute_prob < 0.05] = 0
    return InterPminute_prob


def _process_ecmwf_ptype(ecmwfMinuteInterpolation, InterTminute):
    """Process ECMWF precipitation type data (GRIB table 4.201 codes, grouped as
    GRIB_PTYPE_TABLE in data_inputs: 8 ice pellets -> sleet, 3 freezing rain
    -> ice)."""
    ptype_ecmwf = ecmwfMinuteInterpolation[:, ECMWF["ptype"]]
    InterTminute[:, PRECIP_IDX["snow"]] = np.where(
        np.isin(ptype_ecmwf, [5, 6, 9]), 1, 0
    )
    InterTminute[:, PRECIP_IDX["sleet"]] = np.where(
        np.isin(ptype_ecmwf, [4, 8, 10]), 1, 0
    )
    InterTminute[:, PRECIP_IDX["ice"]] = np.where(np.isin(ptype_ecmwf, [3, 12]), 1, 0)
    InterTminute[:, PRECIP_IDX["rain"]] = np.where(
        np.isin(ptype_ecmwf, [1, 2, 7, 11]), 1, 0
    )


def _process_dwd_mosmix_ptype(dwd_mosmix_MinuteInterpolation, InterTminute):
    """Process DWD MOSMIX precipitation type data with WMO 4677 mapping."""
    ptype_dwd = dwd_mosmix_MinuteInterpolation[:, DWD_MOSMIX["ptype"]]
    temp_dwd = dwd_mosmix_MinuteInterpolation[:, DWD_MOSMIX["temp"]]
    mapped = map_wmo4677_to_ptype(np.round(ptype_dwd), temperature_c=temp_dwd)
    _set_ptype_categories(mapped, InterTminute)


def _process_component_ptype(minuteInterpolation, index_map, InterTminute):
    """Precipitation type columns from a model's categorical components (GFS,
    GEFS, HRRR, RRFS: CSNOW, CICEP, CFRZR, CRAIN; NBM: type probabilities).
    The "ice" component is ice pellets, shown as sleet; freezing rain goes to
    PRECIP_IDX["ice"] (Freezing Rain), as in the Canadian mappings."""
    InterTminute[:, PRECIP_IDX["snow"]] = minuteInterpolation[:, index_map["snow"]]
    InterTminute[:, PRECIP_IDX["sleet"]] = minuteInterpolation[:, index_map["ice"]]
    InterTminute[:, PRECIP_IDX["ice"]] = minuteInterpolation[
        :, index_map["freezing_rain"]
    ]
    InterTminute[:, PRECIP_IDX["rain"]] = minuteInterpolation[:, index_map["rain"]]


def _process_gfs_ptype(gfsMinuteInterpolation, InterTminute):
    """Process GFS precipitation type data."""
    _process_component_ptype(gfsMinuteInterpolation, GFS, InterTminute)


def _process_gefs_ptype(gefsMinuteInterpolation, InterTminute):
    """Process GEFS precipitation type data."""
    _process_component_ptype(gefsMinuteInterpolation, GEFS, InterTminute)


def _set_ptype_categories(mapped_ptype, InterTminute):
    """Populate categorical precipitation columns from mapped type codes.

    The minutely columns have no mixed category, so a mixed hour counts as sleet.
    """
    for precip_type in range(1, 5):
        InterTminute[:, precip_type] = (mapped_ptype == precip_type).astype(int)
    InterTminute[mapped_ptype == PRECIP_IDX["mixed"], PRECIP_IDX["sleet"]] = 1


def _process_gdps_ptype(gdpsMinuteInterpolation, InterTminute):
    """Process GDPS categorical precipitation type data."""
    mapped = map_canadian_precip_type_to_ptype(
        np.round(gdpsMinuteInterpolation[:, GDPS["type"]])
    )
    _set_ptype_categories(mapped, InterTminute)


def _process_canadian_ensemble_ptype(minuteInterpolation, index_map, InterTminute):
    """GEPS or REPS precipitation type from the members' type votes: the type
    with the most votes wins, a tie going to the larger type mean, as in the
    hourly type (ensemble_vote_winner). Minutes without votes (NaN, from a store
    before them, or no wet member) take the type of the largest type mean. The
    minutely columns have no mixed category, so a split vote keeps its winner."""
    # ENSEMBLE_COMPONENT_TYPES order: snow, ice pellets, freezing rain, rain
    votes = np.column_stack(
        [
            minuteInterpolation[:, index_map[f"{component}_votes"]]
            for component in ("snow", "ice", "freezing_rain", "rain")
        ]
    )
    no_votes = ~(votes.sum(axis=1) > 0)
    mapped = np.zeros(len(votes))
    if not no_votes.all():
        rates = np.column_stack(
            [
                minuteInterpolation[~no_votes, index_map[component]]
                for component in ("snow", "ice", "freezing_rain", "rain")
            ]
        )
        mapped[~no_votes] = ensemble_vote_winner(votes[~no_votes], rates)
    if no_votes.any():
        mapped[no_votes] = map_ensemble_precip_rates_to_ptype(
            rain=minuteInterpolation[no_votes, index_map["rain"]],
            ice=minuteInterpolation[no_votes, index_map["ice"]],
            freezing_rain=minuteInterpolation[no_votes, index_map["freezing_rain"]],
            snow=minuteInterpolation[no_votes, index_map["snow"]],
        )
    _set_ptype_categories(mapped, InterTminute)


def _process_geps_ptype(gepsMinuteInterpolation, InterTminute):
    """Process GEPS ensemble precipitation component data."""
    _process_canadian_ensemble_ptype(gepsMinuteInterpolation, GEPS, InterTminute)


def _process_reps_ptype(repsMinuteInterpolation, InterTminute):
    """Process REPS ensemble precipitation component data."""
    _process_canadian_ensemble_ptype(repsMinuteInterpolation, REPS, InterTminute)


def _process_aigefs_ptype_with_temperature(
    aigefsMinuteInterpolation, gfsMinuteInterpolation, InterTminute
):
    """Fallback precipitation type for AIGEFS using GFS/AIGFS temperatures."""
    # AIGEFS does not expose explicit precip-type channels. When AI ensemble
    # precipitation is present, classify as rain or snow by GFS 2 m wet bulb.
    if gfsMinuteInterpolation is None:
        return
    snow = wet_bulb_snow_mask(
        gfsMinuteInterpolation[:, GFS["temp"]], gfsMinuteInterpolation[:, GFS["dew"]]
    )
    precip_mask = (
        np.nan_to_num(aigefsMinuteInterpolation[:, GEFS["accum"]], nan=0.0) > 0
    )
    precip_mask |= (
        np.nan_to_num(aigefsMinuteInterpolation[:, GEFS["prob"]], nan=0.0) > 0
    )
    InterTminute[:, PRECIP_IDX["snow"]] = (precip_mask & snow).astype(int)
    InterTminute[:, PRECIP_IDX["rain"]] = (precip_mask & ~snow).astype(int)


def _era5_minutely_intensity(era5_MinuteInterpolation):
    """ERA5 precipitation rate (mm/h) per minute: rain plus snow water equivalent."""
    return (
        era5_MinuteInterpolation[:, ERA5["large_scale_snowfall_rate_water_equivalent"]]
        + era5_MinuteInterpolation[:, ERA5["convective_snowfall_rate_water_equivalent"]]
        + era5_MinuteInterpolation[:, ERA5["large_scale_rain_rate"]]
        + era5_MinuteInterpolation[:, ERA5["convective_rain_rate"]]
    ) * 3600


def _era5_covers_minutes(era5_MinuteInterpolation):
    """True if ERA5 has every minute of the block. Time machine prefers ERA5 over
    GFS; an hour ERA5 hasn't reached yet (NaN) keeps GFS's minutes instead."""
    return era5_MinuteInterpolation is not None and bool(
        np.isfinite(_era5_minutely_intensity(era5_MinuteInterpolation)).all()
    )


def _process_era5_ptype(era5_MinuteInterpolation, InterTminute):
    """Process ERA5 precipitation type data."""
    ptype_era5 = era5_MinuteInterpolation[:, ERA5["precipitation_type"]]
    InterTminute[:, PRECIP_IDX["snow"]] = np.where(np.isin(ptype_era5, [5, 6, 9]), 1, 0)
    InterTminute[:, PRECIP_IDX["sleet"]] = np.where(
        np.isin(ptype_era5, [4, 8, 10]), 1, 0
    )
    InterTminute[:, PRECIP_IDX["ice"]] = np.where(np.isin(ptype_era5, [3, 12]), 1, 0)
    InterTminute[:, PRECIP_IDX["rain"]] = np.where(
        np.isin(ptype_era5, [1, 2, 7, 11]), 1, 0
    )


def _calculate_precip_type_probs(
    source_list,
    hrrrSubHInterpolation,
    nbmMinuteInterpolation,
    dwd_mosmix_MinuteInterpolation,
    ecmwfMinuteInterpolation,
    gefsMinuteInterpolation,
    gfsMinuteInterpolation,
    gdpsMinuteInterpolation,
    repsMinuteInterpolation,
    gepsMinuteInterpolation,
    era5_MinuteInterpolation,
    lat,
    lon,
    prioritize_ai_models=False,
    rrfsSubHInterpolation=None,
    used=None,
):
    """
    Calculate precipitation type probabilities.

    Args:
        source_list: List of data sources.
        hrrrSubHInterpolation: HRRR sub-hourly interpolated data.
        nbmMinuteInterpolation: NBM interpolated data.
        dwd_mosmix_MinuteInterpolation: DWD MOSMIX interpolated data.
        ecmwfMinuteInterpolation: ECMWF interpolated data.
        gefsMinuteInterpolation: GEFS interpolated data.
        gfsMinuteInterpolation: GFS interpolated data.
        gdpsMinuteInterpolation: GDPS interpolated data.
        repsMinuteInterpolation: REPS interpolated data.
        ecmwfMinuteInterpolation: ECMWF interpolated data.
        era5_MinuteInterpolation: ERA5 interpolated data.
        lat: Latitude of the location.
        lon: Longitude of the location.

    Returns:
        Array of precipitation type probabilities.
    """
    # Sources that supplied the returned values (flags.sources)
    if used is None:
        used = set()
    InterTminute = np.zeros((61, 5))

    # RRFS is only present for include=rrfs, which puts it ahead of every model
    if rrfsSubHInterpolation is not None and not np.all(
        np.isnan(rrfsSubHInterpolation[:, RRFS_SUBH["rain"]])
    ):
        _process_component_ptype(rrfsSubHInterpolation, RRFS_SUBH, InterTminute)
        used.add("rrfssubh")
        return InterTminute

    # Determine priority order based on location
    # In North America: ECMWF > GFS > DWD MOSMIX > GEFS > ERA5
    # Rest of world: DWD MOSMIX > ECMWF > GFS > GEFS > ERA5
    gfs_before_dwd = should_gfs_precede_dwd(lat, lon)

    # AI models override all conventional sources for supported elements.
    if prioritize_ai_models:
        if gfs_before_dwd:
            if "gefs" in source_list and gefsMinuteInterpolation is not None:
                used.add("gefs")
                has_ptype = not np.all(
                    np.isnan(
                        gefsMinuteInterpolation[
                            :,
                            [
                                GEFS["snow"],
                                GEFS["ice"],
                                GEFS["freezing_rain"],
                                GEFS["rain"],
                            ],
                        ]
                    )
                )
                if has_ptype:
                    _process_gefs_ptype(gefsMinuteInterpolation, InterTminute)
                else:
                    # The AIGEFS store has no type; GFS temperature decides it
                    used.add("gfs")
                    _process_aigefs_ptype_with_temperature(
                        gefsMinuteInterpolation, gfsMinuteInterpolation, InterTminute
                    )
                return InterTminute
            if "gfs" in source_list and gfsMinuteInterpolation is not None:
                used.add("gfs")
                _process_gfs_ptype(gfsMinuteInterpolation, InterTminute)
                return InterTminute
        else:
            if "ecmwf_ifs" in source_list and ecmwfMinuteInterpolation is not None:
                used.add("ecmwf_ifs")
                _process_ecmwf_ptype(ecmwfMinuteInterpolation, InterTminute)
                return InterTminute

    # Process high-priority conventional sources next (same for all regions).
    if "hrrrsubh" in source_list and hrrrSubHInterpolation is not None:
        used.add("hrrrsubh")
        _process_component_ptype(hrrrSubHInterpolation, HRRR_SUBH, InterTminute)
        return InterTminute

    if "nbm" in source_list and nbmMinuteInterpolation is not None:
        used.add("nbm")
        _process_component_ptype(nbmMinuteInterpolation, NBM, InterTminute)
        return InterTminute

    # Try each source in priority order
    if gfs_before_dwd:
        # North America priority
        if "ecmwf_ifs" in source_list and ecmwfMinuteInterpolation is not None:
            used.add("ecmwf_ifs")
            _process_ecmwf_ptype(ecmwfMinuteInterpolation, InterTminute)
            return InterTminute
        if "era5" in source_list and _era5_covers_minutes(era5_MinuteInterpolation):
            used.add("era5")
            _process_era5_ptype(era5_MinuteInterpolation, InterTminute)
            return InterTminute
        if "gfs" in source_list and gfsMinuteInterpolation is not None:
            used.add("gfs")
            _process_gfs_ptype(gfsMinuteInterpolation, InterTminute)
            return InterTminute
        if "dwd_mosmix" in source_list and dwd_mosmix_MinuteInterpolation is not None:
            used.add("dwd_mosmix")
            _process_dwd_mosmix_ptype(dwd_mosmix_MinuteInterpolation, InterTminute)
            return InterTminute
        if "gefs" in source_list and gefsMinuteInterpolation is not None:
            used.add("gefs")
            _process_gefs_ptype(gefsMinuteInterpolation, InterTminute)
            return InterTminute
        if "reps" in source_list and repsMinuteInterpolation is not None:
            used.add("reps")
            _process_reps_ptype(repsMinuteInterpolation, InterTminute)
            return InterTminute
        if "gdps" in source_list and gdpsMinuteInterpolation is not None:
            used.add("gdps")
            _process_gdps_ptype(gdpsMinuteInterpolation, InterTminute)
            return InterTminute
        if "geps" in source_list and gepsMinuteInterpolation is not None:
            used.add("geps")
            _process_geps_ptype(gepsMinuteInterpolation, InterTminute)
            return InterTminute
        if "era5" in source_list and era5_MinuteInterpolation is not None:
            used.add("era5")
            _process_era5_ptype(era5_MinuteInterpolation, InterTminute)
            return InterTminute
    else:
        # Rest of world priority
        if "dwd_mosmix" in source_list and dwd_mosmix_MinuteInterpolation is not None:
            used.add("dwd_mosmix")
            _process_dwd_mosmix_ptype(dwd_mosmix_MinuteInterpolation, InterTminute)
            return InterTminute
        if "ecmwf_ifs" in source_list and ecmwfMinuteInterpolation is not None:
            used.add("ecmwf_ifs")
            _process_ecmwf_ptype(ecmwfMinuteInterpolation, InterTminute)
            return InterTminute
        if "era5" in source_list and _era5_covers_minutes(era5_MinuteInterpolation):
            used.add("era5")
            _process_era5_ptype(era5_MinuteInterpolation, InterTminute)
            return InterTminute
        if "gfs" in source_list and gfsMinuteInterpolation is not None:
            used.add("gfs")
            _process_gfs_ptype(gfsMinuteInterpolation, InterTminute)
            return InterTminute
        if "gefs" in source_list and gefsMinuteInterpolation is not None:
            used.add("gefs")
            _process_gefs_ptype(gefsMinuteInterpolation, InterTminute)
            return InterTminute
        if "reps" in source_list and repsMinuteInterpolation is not None:
            used.add("reps")
            _process_reps_ptype(repsMinuteInterpolation, InterTminute)
            return InterTminute
        if "gdps" in source_list and gdpsMinuteInterpolation is not None:
            used.add("gdps")
            _process_gdps_ptype(gdpsMinuteInterpolation, InterTminute)
            return InterTminute
        if "geps" in source_list and gepsMinuteInterpolation is not None:
            used.add("geps")
            _process_geps_ptype(gepsMinuteInterpolation, InterTminute)
            return InterTminute
        if "era5" in source_list and era5_MinuteInterpolation is not None:
            used.add("era5")
            _process_era5_ptype(era5_MinuteInterpolation, InterTminute)
            return InterTminute

    return InterTminute


def _calculate_intensity(
    source_list,
    precipTypes,
    hrrrSubHInterpolation,
    nbmMinuteInterpolation,
    dwd_mosmix_MinuteInterpolation,
    ecmwfMinuteInterpolation,
    gefsMinuteInterpolation,
    gfsMinuteInterpolation,
    gdpsMinuteInterpolation,
    repsMinuteInterpolation,
    gepsMinuteInterpolation,
    era5_MinuteInterpolation,
    lat,
    lon,
    prioritize_ai_models=False,
    rrfsSubHInterpolation=None,
    used=None,
):
    """
    Calculate precipitation intensity.

    Args:
        source_list: List of data sources.
        precipTypes: Array of precipitation types.
        hrrrSubHInterpolation: HRRR sub-hourly interpolated data.
        nbmMinuteInterpolation: NBM interpolated data.
        dwd_mosmix_MinuteInterpolation: DWD MOSMIX interpolated data.
        ecmwfMinuteInterpolation: ECMWF interpolated data.
        gefsMinuteInterpolation: GEFS interpolated data.
        gfsMinuteInterpolation: GFS interpolated data.
        era5_MinuteInterpolation: ERA5 interpolated data.

    Returns:
        Tuple containing intensity array and updated precipitation types.
    """
    # Sources that supplied the returned values (flags.sources)
    if used is None:
        used = set()
    intensity = np.full(len(precipTypes), MISSING_DATA)
    refc_used = False

    # RRFS (include=rrfs) leads, from reflectivity like the HRRR path below
    if rrfsSubHInterpolation is not None and not np.all(
        np.isnan(rrfsSubHInterpolation[:, RRFS_SUBH["refc"]])
    ):
        refc_arr = rrfsSubHInterpolation[:, RRFS_SUBH["refc"]]
        mask = (precipTypes == PRECIP_TYPES["none"]) & (refc_arr > 0)
        precipTypes[mask] = _rain_or_snow(
            rrfsSubHInterpolation[mask, RRFS_SUBH["temp"]],
            rrfsSubHInterpolation[mask, RRFS_SUBH["dew"]],
        )
        intensity = dbz_to_rate(refc_arr, precipTypes)
        refc_used = True
        used.add("rrfssubh")
        return intensity, precipTypes, refc_used

    if prioritize_ai_models:
        if should_gfs_precede_dwd(lat, lon):
            if "gefs" in source_list and gefsMinuteInterpolation is not None:
                used.add("gefs")
                intensity = gefsMinuteInterpolation[:, GEFS["accum"]]
                return intensity, precipTypes, refc_used
            if "gfs" in source_list and gfsMinuteInterpolation is not None:
                used.add("gfs")
                intensity = dbz_to_rate(
                    gfsMinuteInterpolation[:, GFS["refc"]], precipTypes
                )
                refc_used = True
                return intensity, precipTypes, refc_used
        elif "ecmwf_ifs" in source_list and ecmwfMinuteInterpolation is not None:
            used.add("ecmwf_ifs")
            intensity = ecmwfMinuteInterpolation[:, ECMWF["intensity"]] * 3600
            return intensity, precipTypes, refc_used

    if "hrrrsubh" in source_list and hrrrSubHInterpolation is not None:
        used.add("hrrrsubh")
        refc_arr = hrrrSubHInterpolation[:, HRRR_SUBH["refc"]]
        mask = (precipTypes == PRECIP_TYPES["none"]) & (refc_arr > 0)
        precipTypes[mask] = _rain_or_snow(
            hrrrSubHInterpolation[mask, HRRR_SUBH["temp"]],
            hrrrSubHInterpolation[mask, HRRR_SUBH["dew"]],
        )
        intensity = dbz_to_rate(refc_arr, precipTypes)
        refc_used = True
    elif "nbm" in source_list and nbmMinuteInterpolation is not None:
        used.add("nbm")
        intensity = nbmMinuteInterpolation[:, NBM["accum"]]
    elif "dwd_mosmix" in source_list and dwd_mosmix_MinuteInterpolation is not None:
        used.add("dwd_mosmix")
        # DWD MOSMIX RR1c is in kg/m^2 = mm (hourly accumulation)
        intensity = np.nan_to_num(
            dwd_mosmix_MinuteInterpolation[:, DWD_MOSMIX["accum"]]
        )
        mask = (precipTypes == PRECIP_TYPES["none"]) & (intensity > 0)
        precipTypes[mask] = _rain_or_snow(
            dwd_mosmix_MinuteInterpolation[mask, DWD_MOSMIX["temp"]],
            dwd_mosmix_MinuteInterpolation[mask, DWD_MOSMIX["dew"]],
        )
    elif "ecmwf_ifs" in source_list and ecmwfMinuteInterpolation is not None:
        used.add("ecmwf_ifs")
        intensity = ecmwfMinuteInterpolation[:, ECMWF["intensity"]] * 3600
    elif "gefs" in source_list and gefsMinuteInterpolation is not None:
        used.add("gefs")
        intensity = gefsMinuteInterpolation[:, GEFS["accum"]]
    elif "era5" in source_list and _era5_covers_minutes(era5_MinuteInterpolation):
        used.add("era5")
        intensity = _era5_minutely_intensity(era5_MinuteInterpolation)
    elif "gfs" in source_list and gfsMinuteInterpolation is not None:
        used.add("gfs")
        intensity = dbz_to_rate(gfsMinuteInterpolation[:, GFS["refc"]], precipTypes)
        refc_used = True
    elif "gdps" in source_list and gdpsMinuteInterpolation is not None:
        used.add("gdps")
        intensity = gdpsMinuteInterpolation[:, GDPS["intensity"]] * 3600
    elif "reps" in source_list and repsMinuteInterpolation is not None:
        used.add("reps")
        intensity = (
            repsMinuteInterpolation[:, REPS["rain"]]
            + repsMinuteInterpolation[:, REPS["snow"]]
            + repsMinuteInterpolation[:, REPS["ice"]]
            + repsMinuteInterpolation[:, REPS["freezing_rain"]]
        )
    elif "geps" in source_list and gepsMinuteInterpolation is not None:
        used.add("geps")
        intensity = (
            gepsMinuteInterpolation[:, GEPS["rain"]]
            + gepsMinuteInterpolation[:, GEPS["snow"]]
            + gepsMinuteInterpolation[:, GEPS["ice"]]
            + gepsMinuteInterpolation[:, GEPS["freezing_rain"]]
        )
    elif "era5" in source_list and era5_MinuteInterpolation is not None:
        used.add("era5")
        intensity = _era5_minutely_intensity(era5_MinuteInterpolation)

    return intensity, precipTypes, refc_used


def _rain_or_snow(temperature_c, dewpoint_c):
    """PRECIP_TYPES rain or snow for untyped precipitation, by 2 m wet bulb."""
    return np.where(
        wet_bulb_snow_mask(temperature_c, dewpoint_c),
        PRECIP_TYPES["snow"],
        PRECIP_TYPES["rain"],
    )


def _minutely_temp_and_dew(
    rrfsSubHInterpolation,
    hrrrSubHInterpolation,
    nbmMinuteInterpolation,
    dwd_mosmix_MinuteInterpolation,
    ecmwfMinuteInterpolation,
    gfsMinuteInterpolation,
    gdpsMinuteInterpolation,
):
    """2 m temperature and dew point (C) per minute from the first model with a
    temperature there, to type radar echoes no model forecast, and the
    flags.sources key of that model per minute ("" where none has one).

    The order follows the current-conditions temperature (_get_temp): the
    sub-hourly CAMs, then NBM and DWD MOSMIX, then the global models, so the
    radar is typed by the same kind of temperature ``currently`` shows. URMA and
    RTMA-RU are analyses of the current hour only and are not passed to the
    minutely block. Everything here is already interpolated, so this adds no
    reads.
    """
    temperature_c = np.full(61, np.nan)
    dewpoint_c = np.full(61, np.nan)
    temperature_source = np.full(61, "", dtype=object)
    for interpolation, model, source in (
        (rrfsSubHInterpolation, RRFS_SUBH, "rrfssubh"),
        (hrrrSubHInterpolation, HRRR_SUBH, "hrrrsubh"),
        (nbmMinuteInterpolation, NBM, "nbm"),
        (dwd_mosmix_MinuteInterpolation, DWD_MOSMIX, "dwd_mosmix"),
        (ecmwfMinuteInterpolation, ECMWF, "ecmwf_ifs"),
        (gfsMinuteInterpolation, GFS, "gfs"),
        (gdpsMinuteInterpolation, GDPS, "gdps"),
    ):
        if interpolation is None:
            continue
        fill = np.isnan(temperature_c) & np.isfinite(interpolation[:, model["temp"]])
        temperature_c[fill] = interpolation[fill, model["temp"]]
        dewpoint_c[fill] = interpolation[fill, model["dew"]]
        temperature_source[fill] = source
    return temperature_c, dewpoint_c, temperature_source


def _apply_librewxr_intensity(
    intensity,
    precipTypes,
    temperature_c,
    dewpoint_c,
    temperature_source,
    librewxrMinuteInterpolation,
    used=None,
):
    """
    Replace the model intensity with the LibreWXR radar composite where it has coverage.

    Observed and extrapolated radar beats any model over the next hour, so every
    minute with a finite reflectivity takes the radar rate; minutes outside radar
    coverage or past the nowcast keep the model value. Where the radar sees an
    echo the models did not type, it is rain or snow by the 2 m wet bulb of
    ``temperature_c`` and ``dewpoint_c`` (_minutely_temp_and_dew), and rain
    where no model has a temperature. The models whose temperature typed an
    echo are added to ``used`` (flags.sources), as GFS is for AIGEFS.

    A gap in the models' type (the string "nan") counts as untyped too. Covered
    minutes without an echo then have the type none: the radar rate is 0 there,
    so nothing falls that could need a type, and a missing one would report the
    whole next hour as unavailable. Minutes without radar stay missing.

    Returns:
        Tuple of the updated intensity and precipitation types.
    """
    refc = librewxrMinuteInterpolation[:, LIBREWXR["refc"]]
    covered = np.isfinite(refc)
    if not np.any(covered):
        return intensity, precipTypes

    precipTypes[covered & (precipTypes == "nan")] = PRECIP_TYPES["none"]
    untyped = covered & (precipTypes == PRECIP_TYPES["none"]) & (refc > 0)
    precipTypes[untyped] = _rain_or_snow(temperature_c[untyped], dewpoint_c[untyped])
    if used is not None:
        used.update(source for source in temperature_source[untyped] if source)

    radar_rate = dbz_to_rate(np.where(covered, refc, 0.0), precipTypes)
    intensity = np.where(covered, radar_rate, intensity)
    return intensity, precipTypes


def _calculate_error(
    minute_array_grib,
    source_list,
    ecmwfMinuteInterpolation,
    gefsMinuteInterpolation,
    gepsMinuteInterpolation,
    repsMinuteInterpolation,
    lat,
    lon,
    prioritize_ai_models=False,
    used=None,
):
    """
    Calculate precipitation intensity error.

    Args:
        minute_array_grib: Minutely time array.
        source_list: List of data sources.
        ecmwfMinuteInterpolation: ECMWF interpolated data.
        gefsMinuteInterpolation: GEFS interpolated data.
        prioritize_ai_models: Whether AI model output should take precedence.

    Returns:
        Array of precipitation intensity errors.
    """
    # Sources that supplied the returned values (flags.sources)
    if used is None:
        used = set()
    error = np.ones(len(minute_array_grib)) * MISSING_DATA

    if prioritize_ai_models:
        if should_gfs_precede_dwd(lat, lon):
            if "gefs" in source_list and gefsMinuteInterpolation is not None:
                used.add("gefs")
                return gefsMinuteInterpolation[:, GEFS["error"]]
            if "ecmwf_ifs" in source_list and ecmwfMinuteInterpolation is not None:
                used.add("ecmwf_ifs")
                return ecmwfMinuteInterpolation[:, ECMWF["accum_stddev"]] * 1000
        elif "ecmwf_ifs" in source_list and ecmwfMinuteInterpolation is not None:
            used.add("ecmwf_ifs")
            return ecmwfMinuteInterpolation[:, ECMWF["accum_stddev"]] * 1000

    if (
        is_in_canada(lat, lon)
        and "reps" in source_list
        and repsMinuteInterpolation is not None
    ):
        used.add("reps")
        error = repsMinuteInterpolation[:, REPS["error"]]
    elif "ecmwf_ifs" in source_list and ecmwfMinuteInterpolation is not None:
        used.add("ecmwf_ifs")
        error = ecmwfMinuteInterpolation[:, ECMWF["accum_stddev"]] * 1000
    elif "gefs" in source_list and gefsMinuteInterpolation is not None:
        used.add("gefs")
        error = gefsMinuteInterpolation[:, GEFS["error"]]
    elif "geps" in source_list and gepsMinuteInterpolation is not None:
        used.add("geps")
        error = gepsMinuteInterpolation[:, GEPS["error"]]

    return error


def _process_minute_items(
    InterPminute,
    minuteType,
    prep_intensity_unit,
    refc_used,
):
    """
    Process minutely items for output.

    Args:
        InterPminute: Minutely interpolated data.
        minuteType: List of precipitation types.
        prep_intensity_unit: Precipitation intensity unit.
        refc_used: Whether reflectivity data was used in the request.

    Returns:
        Tuple containing minute items and SI minute items.
    """
    minuteTimes = InterPminute[:, DATA_MINUTELY["time"]]
    minuteIntensity = np.maximum(InterPminute[:, DATA_MINUTELY["intensity"]], 0)
    minuteProbability = np.minimum(
        np.maximum(InterPminute[:, DATA_MINUTELY["prob"]], 0), 1
    )
    minuteIntensityError = np.maximum(InterPminute[:, DATA_MINUTELY["error"]], 0)

    minuteRainIntensity = np.maximum(
        InterPminute[:, DATA_MINUTELY["rain_intensity"]], 0
    )
    minuteSnowIntensity = np.maximum(
        InterPminute[:, DATA_MINUTELY["snow_intensity"]], 0
    )
    minuteSleetIntensity = np.maximum(
        InterPminute[:, DATA_MINUTELY["ice_intensity"]], 0
    )

    if not refc_used:
        for arr in [
            minuteRainIntensity,
            minuteSnowIntensity,
            minuteSleetIntensity,
            minuteProbability,
            minuteIntensityError,
            minuteIntensity,
        ]:
            zero_small_values(arr, threshold=PRECIP_NOISE_THRESHOLD_MMH)

    # If type is none, zero out everything
    # We need to reconstruct maxPchance or pass it in?
    # Or just rely on minuteType being 'none'
    zero_type_mask = np.array(minuteType) == PRECIP_TYPES["none"]

    minuteRainIntensity[zero_type_mask] = 0.0
    minuteSnowIntensity[zero_type_mask] = 0.0
    minuteSleetIntensity[zero_type_mask] = 0.0
    minuteProbability[zero_type_mask] = 0.0
    minuteIntensityError[zero_type_mask] = 0.0
    minuteIntensity[zero_type_mask] = 0.0

    minuteIntensity_display = np.round(minuteIntensity * prep_intensity_unit, 4)
    minuteIntensityError_display = np.round(
        minuteIntensityError * prep_intensity_unit, 4
    )
    minuteRainIntensity_display = np.round(minuteRainIntensity * prep_intensity_unit, 4)
    minuteSnowIntensity_display = np.round(minuteSnowIntensity * prep_intensity_unit, 4)
    minuteSleetIntensity_display = np.round(
        minuteSleetIntensity * prep_intensity_unit, 4
    )
    minuteProbability_display = np.round(minuteProbability, 2)

    minuteItems = []
    minuteItems_si = []

    minuteKeys = [
        "time",
        "precipIntensity",
        "precipProbability",
        "precipIntensityError",
        "precipType",
        "rainIntensity",
        "snowIntensity",
        "sleetIntensity",
    ]

    times = [int(value) for value in minuteTimes.tolist()]
    for items, columns in (
        (
            minuteItems,
            (
                minuteIntensity_display,
                minuteProbability_display,
                minuteIntensityError_display,
                minuteRainIntensity_display,
                minuteSnowIntensity_display,
                minuteSleetIntensity_display,
            ),
        ),
        (
            minuteItems_si,
            (
                minuteIntensity,
                minuteProbability,
                minuteIntensityError,
                minuteRainIntensity,
                minuteSnowIntensity,
                minuteSleetIntensity,
            ),
        ),
    ):
        intensity, prob, error, rain, snow, sleet = (
            column.tolist() for column in columns
        )
        for values in zip(times, intensity, prob, error, minuteType, rain, snow, sleet):
            items.append(dict(zip(minuteKeys, values)))

    return minuteItems, minuteItems_si


def build_minutely_block(
    *,
    minute_array_grib: np.ndarray,
    source_list: list[str],
    hrrr_subh_data: np.ndarray | None,
    hrrr_merged: np.ndarray | None,
    nbm_data: np.ndarray | None,
    dwd_mosmix_data: np.ndarray | None,
    gefs_data: np.ndarray | None,
    gfs_data: np.ndarray | None,
    ecmwf_data: np.ndarray | None,
    era5_data: np.ndarray | None,
    prep_intensity_unit: float,
    version: float,
    lat: float,
    lon: float,
    prioritize_ai_models: bool = False,
    gdps_data: np.ndarray | None = None,
    geps_data: np.ndarray | None = None,
    reps_data: np.ndarray | None = None,
    librewxr_data: np.ndarray | None = None,
    rrfs_subh_data: np.ndarray | None = None,
    rrfs_merged: np.ndarray | None = None,
    used_sources: set | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    list,
    list,
    np.ndarray,
    list,
    list,
    np.ndarray | None,
    np.ndarray | None,
]:
    """
    Compute minutely interpolations and output objects.

    This function coordinates the interpolation of minutely weather data
    from various sources, calculates probabilities, intensities, and errors,
    and constructs the final minutely data arrays and lists.

    Args:
        minute_array_grib: Minutely time array.
        source_list: List of data sources.
        hrrr_subh_data: HRRR sub-hourly data.
        hrrr_merged: HRRR merged data.
        nbm_data: NBM data.
        dwd_mosmix_data: DWD MOSMIX data.
        gefs_data: GEFS data.
        gfs_data: GFS data.
        ecmwf_data: ECMWF data.
        era5_data: ERA5 data.
        librewxr_data: LibreWXR radar composite (reflectivity at T+0 and each
            nowcast step), which takes precedence wherever it has coverage.
        rrfs_subh_data: RRFS sub-hourly data (include=rrfs only).
        rrfs_merged: RRFS merged hourly data (include=rrfs only). RRFS leads
            every model; only the LibreWXR radar observations take precedence.
        prep_intensity_unit: Precipitation intensity unit.
        version: API version.
        lat: Latitude of the location.
        lon: Longitude of the location.
        used_sources: Set the sources the minutely values came from are added
            to (flags.sources), or None. A sub-hourly source is reported as
            "hrrrsubh" / "rrfssubh" even where its hourly store filled in.

    Returns:
        Tuple containing minutely data arrays and lists.
    """
    InterPminute = np.full((61, max(DATA_MINUTELY.values()) + 1), MISSING_DATA)
    InterPminute[:, DATA_MINUTELY["time"]] = minute_array_grib

    # Every interpolation below searches the model's time column, which has NaN
    # rows outside the model's span; give each model a searchable time column
    # first. LibreWXR masks its own rows (time and reflectivity both finite).
    hrrr_subh_data = _rows_with_time(hrrr_subh_data)
    hrrr_merged = _rows_with_time(hrrr_merged)
    nbm_data = _rows_with_time(nbm_data)
    dwd_mosmix_data = _rows_with_time(dwd_mosmix_data)
    gefs_data = _rows_with_time(gefs_data)
    gfs_data = _rows_with_time(gfs_data)
    ecmwf_data = _rows_with_time(ecmwf_data)
    era5_data = _rows_with_time(era5_data)
    gdps_data = _rows_with_time(gdps_data)
    geps_data = _rows_with_time(geps_data)
    reps_data = _rows_with_time(reps_data)
    rrfs_subh_data = _rows_with_time(rrfs_subh_data)
    rrfs_merged = _rows_with_time(rrfs_merged)

    # Interpolate data sources
    gefsMinuteInterpolation = (
        _interp_gefs(minute_array_grib, gefs_data) if "gefs" in source_list else None
    )
    gfsMinuteInterpolation = (
        _interp_gfs(minute_array_grib, gfs_data) if "gfs" in source_list else None
    )
    ecmwfMinuteInterpolation = (
        _interp_ecmwf(minute_array_grib, ecmwf_data)
        if "ecmwf_ifs" in source_list
        else None
    )
    nbmMinuteInterpolation = (
        _interp_nbm(minute_array_grib, nbm_data) if "nbm" in source_list else None
    )
    hrrrSubHInterpolation = (
        _interp_hrrr(minute_array_grib, hrrr_subh_data, hrrr_merged)
        if "hrrrsubh" in source_list
        else None
    )
    rrfsSubHInterpolation = _interp_rrfs(minute_array_grib, rrfs_subh_data, rrfs_merged)
    librewxrMinuteInterpolation = (
        _interp_librewxr(minute_array_grib, librewxr_data)
        if "librewxr" in source_list
        else None
    )
    era5_MinuteInterpolation = (
        _interp_era5(minute_array_grib, era5_data) if "era5" in source_list else None
    )
    dwd_mosmix_MinuteInterpolation = (
        _interp_dwd_mosmix(minute_array_grib, dwd_mosmix_data)
        if "dwd_mosmix" in source_list
        else None
    )
    gdpsMinuteInterpolation = (
        _interp_cmc(minute_array_grib, gdps_data, categorical_columns=(GDPS["type"]))
        if "gdps" in source_list
        else None
    )
    gepsMinuteInterpolation = (
        _interp_cmc(minute_array_grib, geps_data) if "geps" in source_list else None
    )
    repsMinuteInterpolation = (
        _interp_cmc(minute_array_grib, reps_data) if "reps" in source_list else None
    )

    # Handle GEFS error interpolation inside HRRR block logic from original code
    # The original code updated gefsMinuteInterpolation inside the HRRR block.
    # We need to replicate that if it's critical.
    if (
        "hrrrsubh" in source_list
        and hrrrSubHInterpolation is not None
        and (
            "gefs" in source_list
            and gefsMinuteInterpolation is not None
            and gefs_data is not None
        )
    ):
        gefsMinuteInterpolation[:, GEFS["error"]] = np.interp(
            minute_array_grib,
            gefs_data[:, 0].squeeze(),
            gefs_data[:, GEFS["error"]],
            left=MISSING_DATA,
            right=MISSING_DATA,
        )

    # Calculate Probability
    InterPminute[:, DATA_MINUTELY["prob"]] = _calculate_prob(
        minute_array_grib,
        source_list,
        nbmMinuteInterpolation,
        ecmwfMinuteInterpolation,
        gefsMinuteInterpolation,
        gepsMinuteInterpolation,
        repsMinuteInterpolation,
        era5_MinuteInterpolation,
        lat,
        lon,
        prioritize_ai_models,
        used=used_sources,
    )

    # Calculate Precip Type Probs
    InterTminute = _calculate_precip_type_probs(
        source_list,
        hrrrSubHInterpolation,
        nbmMinuteInterpolation,
        dwd_mosmix_MinuteInterpolation,
        ecmwfMinuteInterpolation,
        gefsMinuteInterpolation,
        gfsMinuteInterpolation,
        gdpsMinuteInterpolation,
        repsMinuteInterpolation=repsMinuteInterpolation,
        gepsMinuteInterpolation=gepsMinuteInterpolation,
        era5_MinuteInterpolation=era5_MinuteInterpolation,
        lat=lat,
        lon=lon,
        prioritize_ai_models=prioritize_ai_models,
        rrfsSubHInterpolation=rrfsSubHInterpolation,
        used=used_sources,
    )

    # A gap in the type source (NaN in any minute) leaves the type unknown, not
    # mixed or none: none would zero the minutes' intensity in
    # _process_minute_items and report a missing source as dry. pTypes below
    # places MISSING_DATA after every PRECIP_IDX type, so it sits at
    # len(PRECIP_IDX); outside radar coverage (_apply_librewxr_intensity) the
    # missing type reaches the response as -999 and the minutely summary reports
    # the source as unavailable.
    missing_type_idx = len(PRECIP_IDX)
    maxPchance = (
        np.argmax(InterTminute, axis=1)
        if not np.any(np.isnan(InterTminute))
        else np.full(len(minute_array_grib), missing_type_idx)
    )
    # Ensure text/icon/type mappings align and place MISSING_DATA as the final entry
    pTypes = [
        PRECIP_TYPES["none"],
        PRECIP_TYPES["snow"],
        PRECIP_TYPES["ice"],
        PRECIP_TYPES["sleet"],
        PRECIP_TYPES["rain"],
        PRECIP_TYPES["mixed"],
        MISSING_DATA,
    ]
    pTypesText = [
        "Clear",
        PRECIP_TYPE_DISPLAY["snow"],
        PRECIP_TYPE_DISPLAY["ice"],
        PRECIP_TYPE_DISPLAY["sleet"],
        PRECIP_TYPE_DISPLAY["rain"],
        PRECIP_TYPE_DISPLAY["mixed"],
        # The legacy summary (exclude=summary) shows this for a missing type,
        # with the "none" icon the minutely summary uses when unavailable
        "Unavailable",
    ]
    pTypesIcon = [
        "clear",
        PRECIP_TYPES["snow"],
        PRECIP_TYPES["ice"],
        PRECIP_TYPES["sleet"],
        PRECIP_TYPES["rain"],
        PRECIP_TYPES["mixed"],
        PRECIP_TYPES["none"],
    ]

    minuteType = [pTypes[maxPchance[idx]] for idx in range(61)]
    # Explicitly set dtype to handle strings up to 5 characters (length of "sleet" and "mixed")
    # This prevents truncation when assigning precipitation types later
    precipTypes = np.array(minuteType, dtype="U5")

    # Calculate Intensity (and update precipTypes for HRRR/DWD MOSMIX temperature-based fallback)
    intensity, precipTypes, refc_used = _calculate_intensity(
        source_list,
        precipTypes,
        hrrrSubHInterpolation,
        nbmMinuteInterpolation,
        dwd_mosmix_MinuteInterpolation,
        ecmwfMinuteInterpolation,
        gefsMinuteInterpolation,
        gfsMinuteInterpolation,
        gdpsMinuteInterpolation,
        repsMinuteInterpolation,
        gepsMinuteInterpolation,
        era5_MinuteInterpolation,
        lat,
        lon,
        prioritize_ai_models,
        rrfsSubHInterpolation=rrfsSubHInterpolation,
        used=used_sources,
    )
    # LibreWXR radar takes precedence over every model wherever it has coverage.
    # A point with satellite lightning but no radar also reads LibreWXR, and must
    # keep the model path (including its small-value filter) untouched.
    if (
        librewxrMinuteInterpolation is not None
        and np.isfinite(librewxrMinuteInterpolation[:, LIBREWXR["refc"]]).any()
    ):
        if used_sources is not None:
            used_sources.add("librewxr")
        temperature_c, dewpoint_c, temperature_source = _minutely_temp_and_dew(
            rrfsSubHInterpolation,
            hrrrSubHInterpolation,
            nbmMinuteInterpolation,
            dwd_mosmix_MinuteInterpolation,
            ecmwfMinuteInterpolation,
            gfsMinuteInterpolation,
            gdpsMinuteInterpolation,
        )
        intensity, precipTypes = _apply_librewxr_intensity(
            intensity,
            precipTypes,
            temperature_c,
            dewpoint_c,
            temperature_source,
            librewxrMinuteInterpolation,
            used=used_sources,
        )
        refc_used = True
    InterPminute[:, DATA_MINUTELY["intensity"]] = intensity

    # Update minuteType list from updated precipTypes array (for HRRR/DWD MOSMIX logic).
    # The U5 array holds a missing type as the string "nan"; turn it back into
    # MISSING_DATA so replace_nan writes -999 rather than "nan".
    minuteType = [
        MISSING_DATA if ptype == "nan" else ptype for ptype in precipTypes.tolist()
    ]

    # (minute-level presence flags removed — not used here; responseLocal computes
    # presence from `maxPchance` and passes compact flags into hourly builder)

    # Recalculate maxPchance from updated precipTypes to ensure type-specific intensities
    # are distributed correctly when intensity calculation updates the precipitation type
    # (e.g., for DWD MOSMIX temperature-based fallback or HRRR radar-based typing)
    #
    # This recalculation is necessary because _calculate_intensity() may update precipTypes
    # based on temperature when WMO codes indicate "none" but accumulation > 0. Without this
    # recalculation, the type-specific intensities (rain/snow/ice) would all be zero even
    # though the total precipIntensity is non-zero.
    #
    # A missing type (string "nan" in the array) keeps missing_type_idx, so the
    # legacy summary reports it as unavailable rather than clear; it matches no
    # type-specific intensity or presence flag, the same as none.
    ptype_to_idx = PRECIP_IDX.copy()  # Copy the dictionary
    ptype_to_idx["nan"] = missing_type_idx
    maxPchance = np.array([ptype_to_idx.get(ptype, 0) for ptype in precipTypes])

    # Calculate Error
    InterPminute[:, DATA_MINUTELY["error"]] = _calculate_error(
        minute_array_grib,
        source_list,
        ecmwfMinuteInterpolation,
        gefsMinuteInterpolation,
        gepsMinuteInterpolation,
        repsMinuteInterpolation,
        lat,
        lon,
        prioritize_ai_models,
        used=used_sources,
    )

    # Distribute intensity to specific types
    InterPminute[:, DATA_MINUTELY["rain_intensity"]] = 0
    InterPminute[:, DATA_MINUTELY["snow_intensity"]] = 0
    InterPminute[:, DATA_MINUTELY["ice_intensity"]] = 0

    rain_mask_min = maxPchance == PRECIP_IDX["rain"]
    InterPminute[rain_mask_min, DATA_MINUTELY["rain_intensity"]] = InterPminute[
        rain_mask_min, DATA_MINUTELY["intensity"]
    ]

    snow_mask_min = maxPchance == PRECIP_IDX["snow"]
    InterPminute[snow_mask_min, DATA_MINUTELY["snow_intensity"]] = (
        InterPminute[snow_mask_min, DATA_MINUTELY["intensity"]] * 10
    )

    sleet_mask_min = (maxPchance == PRECIP_IDX["ice"]) | (
        maxPchance == PRECIP_IDX["sleet"]
    )
    InterPminute[sleet_mask_min, DATA_MINUTELY["ice_intensity"]] = InterPminute[
        sleet_mask_min, DATA_MINUTELY["intensity"]
    ]

    # Process into output lists
    minuteItems, minuteItems_si = _process_minute_items(
        InterPminute,
        minuteType,
        prep_intensity_unit,
        refc_used,
    )

    return (
        InterPminute,
        InterTminute,
        minuteItems,
        minuteItems_si,
        maxPchance,
        pTypesText,
        pTypesIcon,
        hrrrSubHInterpolation,
        rrfsSubHInterpolation,
    )
