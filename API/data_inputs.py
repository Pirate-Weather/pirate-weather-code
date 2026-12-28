import logging

import numpy as np

from API.api_utils import (
    _lookup_precip_codes,
    _precip_code_table,
    calculate_apparent_temperature,
    estimate_cfs_gust,
    estimate_cfs_uv_index,
    estimate_cfs_visibility,
    estimate_visibility_gultepe_rh_pr_numpy,
    map_canadian_precip_type_to_ptype,
    map_ensemble_member_votes_to_ptype,
    map_wmo4677_to_ptype,
    relative_humidity_from_dewpoint_c,
    wet_bulb_snow_mask,
    wet_bulb_temperature_stull_c,
)
from API.constants.api_const import PRECIP_IDX, WET_BULB_RAIN_SNOW_THRESHOLD_C
from API.constants.aqi_const import AQ_LEAD_IN_HOURS
from API.constants.model_const import (
    CFS,
    DWD_MOSMIX,
    ECMWF,
    ERA5,
    GDPS,
    GEFS,
    GEPS,
    GFS,
    HRDPS,
    HRRR,
    NBM,
    RAQDPS,
    RDAQA,
    REPS,
    RRFS,
    RTMA,
    SILAM,
    URMA,
)
from API.constants.shared_const import ENSEMBLE_MEMBER_COUNTS
from API.forecast_sources import USED_SOURCE_COLUMN, member_mask_columns
from API.utils.geo import is_in_canada
from API.utils.source_priority import should_gfs_precede_dwd

logger = logging.getLogger(__name__)


def _stack_fields(num_hours, **arrays):
    """
    Stack the valid arrays column-wise in the order given, keyed by source name.
    If no valid arrays are provided, return a column of NaNs of length num_hours.
    Returns the stack and its columns' sources, as for ``_stack_in_order``.
    """
    return _stack_in_order(num_hours, arrays, arrays)


def _normalize_length(num_hours, values, *, label: str | None = None):
    """Pad or truncate an array-like value to the requested hour count."""
    array = np.asarray(values)

    if array.ndim == 0:
        return np.full(num_hours, array, dtype=np.result_type(array.dtype, np.float64))

    if array.shape[0] == num_hours:
        return array

    logger.warning(
        "Normalizing data input length for %s from %s to %s hours; upstream fetch should match request length.",
        label or "unnamed input",
        array.shape[0],
        num_hours,
    )

    target_shape = (num_hours, *array.shape[1:])
    result = np.full(
        target_shape, np.nan, dtype=np.result_type(array.dtype, np.float64)
    )
    copy_len = min(num_hours, array.shape[0])
    result[:copy_len] = array[:copy_len]
    return result


def _normalize_mapping_lengths(num_hours, values_by_key):
    """Normalize all non-null arrays in a mapping to the requested hour count."""
    for key, values in values_by_key.items():
        if values is not None:
            values_by_key[key] = _normalize_length(num_hours, values, label=key)


def _wind_speed(u, v):
    if u is None or v is None:
        return None
    return np.sqrt(u**2 + v**2)


def _bearing(u, v):
    if u is None or v is None:
        return None
    return np.rad2deg(np.mod(np.arctan2(u, v) + np.pi, 2 * np.pi))


# Pre-define priority orders to avoid recreating lists.
# Variables without ECMWF data reuse the same order and skip missing entries.
# Canadian models are treated as the highest forecast priority inside Canada,
# but fall below the global GFS/GEFS band in the US and outside Canada.
# CFS (future days past the GFS store only) comes last everywhere, so it only
# fills the hours no other model has.
_CANADA_PRIORITY_ORDER = [
    "hrdps",
    "reps",
    "gdps",
    "geps",
    "nbm",
    "hrrr",
    "ecmwf",
    "era5",
    "gfs",
    "gefs",
    "dwd_mosmix",
    "cfs",
]
_PRIORITY_ORDER_NA = [
    "nbm",
    "hrrr",
    "ecmwf",
    "era5",
    "gfs",
    "gefs",
    "gdps",
    "geps",
    "dwd_mosmix",
    "hrdps",
    "reps",
    "cfs",
]
_PRIORITY_ORDER_ROW = [
    "nbm",
    "hrrr",
    "dwd_mosmix",
    "ecmwf",
    "era5",
    "gfs",
    "gefs",
    "gdps",
    "geps",
    "hrdps",
    "reps",
    "cfs",
]
_PRIORITY_ORDER_AI_NA = [
    "gefs",
    "gfs",
    "gdps",
    "geps",
    "ecmwf",
    "nbm",
    "hrrr",
    "dwd_mosmix",
    "era5",
    "hrdps",
    "reps",
    "cfs",
]
_PRIORITY_ORDER_AI_ROW = [
    "ecmwf",
    "dwd_mosmix",
    "gfs",
    "gefs",
    "gdps",
    "geps",
    "nbm",
    "hrrr",
    "era5",
    "hrdps",
    "reps",
    "cfs",
]
_CANADA_PRECIP_PRIORITY_ORDER = [
    "reps",
    "geps",
    "hrdps",
    "gdps",
    "nbm",
    "hrrr",
    "ecmwf",
    "era5",
    "gefs",
    "gfs",
    "dwd_mosmix",
    "cfs",
]
_PRECIP_PRIORITY_ORDER_NA = [
    "nbm",
    "hrrr",
    "ecmwf",
    "era5",
    "gefs",
    "gfs",
    "geps",
    "gdps",
    "dwd_mosmix",
    "reps",
    "hrdps",
    "cfs",
]
_PRECIP_PRIORITY_ORDER_ROW = [
    "nbm",
    "hrrr",
    "dwd_mosmix",
    "ecmwf",
    "era5",
    "gefs",
    "gfs",
    "geps",
    "gdps",
    "reps",
    "hrdps",
    "cfs",
]
_PRECIP_PRIORITY_ORDER_AI_NA = [
    "gefs",
    "gfs",
    "geps",
    "gdps",
    "ecmwf",
    "nbm",
    "hrrr",
    "dwd_mosmix",
    "era5",
    "reps",
    "hrdps",
    "cfs",
]
_PRECIP_PRIORITY_ORDER_AI_ROW = [
    "ecmwf",
    "dwd_mosmix",
    "gefs",
    "gfs",
    "geps",
    "gdps",
    "nbm",
    "hrrr",
    "era5",
    "reps",
    "hrdps",
    "cfs",
]


def _stack_in_order(num_hours, order, source_data):
    """Stack the sources with data in ``order``, one column each.

    Returns the stack and, for each column, the source's column in the per-hour
    usage mask (``USED_SOURCE_COLUMN``), so the hourly block can record which
    source each hour's value came from (``flags.sources``). A stack with no
    sources is one all-NaN column and no sources.
    """
    arrays = []
    sources = []
    for source in order:
        data = source_data.get(source)
        if data is not None:
            arrays.append(_normalize_length(num_hours, data, label=source))
            sources.append(USED_SOURCE_COLUMN[source])

    if not arrays:
        return np.full((num_hours, 1), np.nan), ()

    return np.column_stack(arrays), tuple(sources)


def _ensemble_vote_precip_type(merged, index_map, model):
    """GEPS or REPS precipitation type: by member vote, or by the type means
    where the store has no votes (see map_ensemble_member_votes_to_ptype)."""
    return map_ensemble_member_votes_to_ptype(
        rain=merged[:, index_map["rain"]],
        ice=merged[:, index_map["ice"]],
        freezing_rain=merged[:, index_map["freezing_rain"]],
        snow=merged[:, index_map["snow"]],
        rain_votes=merged[:, index_map["rain_votes"]],
        ice_votes=merged[:, index_map["ice_votes"]],
        freezing_rain_votes=merged[:, index_map["freezing_rain_votes"]],
        snow_votes=merged[:, index_map["snow_votes"]],
        member_count=ENSEMBLE_MEMBER_COUNTS[model],
    )


def _ensemble_component_rates(merged, index_map):
    """GEPS or REPS type mean rates (mm/h) as (hours, 4) columns in
    ENSEMBLE_COMPONENT_TYPES order: snow, ice pellets, freezing rain, rain."""
    return np.column_stack(
        [
            merged[:, index_map[component]]
            for component in ("snow", "ice", "freezing_rain", "rain")
        ]
    )


# Internal precipitation types (PRECIP_IDX): "ice" (2) is freezing rain, shown
# as "Freezing Rain", and "sleet" (3) is ice pellets, shown as "Sleet", as in
# the Canadian, GEPS and REPS mappings. A source's ice pellets (CICEP, code 8)
# go to sleet and its freezing rain (CFRZR, code 3) to ice.


def _component_precip_type(snow, ice, freezing_rain, rain):
    """Hourly type from the categorical components (CSNOW, CICEP, CFRZR,
    CRAIN, or NBM's type probabilities); ``ice`` is ice pellets."""
    if snow is None or ice is None or freezing_rain is None or rain is None:
        return None

    inter_thour = np.zeros((len(snow), 5))
    inter_thour[:, PRECIP_IDX["snow"]] = snow
    inter_thour[:, PRECIP_IDX["sleet"]] = ice
    inter_thour[:, PRECIP_IDX["ice"]] = freezing_rain
    inter_thour[:, PRECIP_IDX["rain"]] = rain
    inter_thour[inter_thour < 0.01] = 0

    component_ptype = np.argmax(inter_thour, axis=1).astype(float)
    component_ptype[np.isnan(snow)] = np.nan
    return component_ptype


# GRIB precipitation type codes (WMO table 4.201, ECMWF and ERA5 ptype) to the
# internal type: 1 rain, 2 thunderstorm, 7 rain and snow, 11 drizzle -> rain;
# 3 freezing rain, 12 freezing drizzle -> ice (freezing rain); 4 mixed/ice,
# 8 ice pellets, 10 hail -> sleet (no hail type, and hail is solid ice like
# pellets); 5 snow, 6 wet snow, 9 graupel -> snow
GRIB_PTYPE_TABLE = _precip_code_table(
    {
        PRECIP_IDX["snow"]: [5, 6, 9],
        PRECIP_IDX["sleet"]: [4, 8, 10],
        PRECIP_IDX["ice"]: [3, 12],
        PRECIP_IDX["rain"]: [1, 2, 7, 11],
    },
    13,
)


def _map_grib_precip_type(ptype_values):
    if ptype_values is None:
        return None

    ptype_vals = np.round(np.asarray(ptype_values))
    ptype_nan_mask = np.isnan(ptype_vals)
    ptype_hour = np.zeros_like(ptype_vals, dtype=int)
    ptype_hour[~ptype_nan_mask] = ptype_vals[~ptype_nan_mask].astype(int)
    mapped_ptype = _lookup_precip_codes(ptype_hour, GRIB_PTYPE_TABLE)
    mapped_ptype[ptype_nan_mask] = np.nan
    return mapped_ptype


def _precip_priority_order(lat, lon, *, prioritize_ai_models=False, has_rrfs=False):
    """The source order for the precipitation elements at this location."""
    if is_in_canada(lat, lon) and not prioritize_ai_models:
        order = _CANADA_PRECIP_PRIORITY_ORDER
    else:
        gfs_before_dwd = should_gfs_precede_dwd(lat, lon)

        if prioritize_ai_models and gfs_before_dwd:
            order = _PRECIP_PRIORITY_ORDER_AI_NA
        elif prioritize_ai_models and not gfs_before_dwd:
            order = _PRECIP_PRIORITY_ORDER_AI_ROW
        elif gfs_before_dwd:
            order = _PRECIP_PRIORITY_ORDER_NA
        else:
            order = _PRECIP_PRIORITY_ORDER_ROW

    # RRFS is only present for include=rrfs, which asks for it ahead of every
    # other model
    if has_rrfs:
        order = ("rrfs", *order)
    return order


def _stack_precip_with_priority(
    num_hours, lat, lon, source_data, *, prioritize_ai_models=False
):
    order = _precip_priority_order(
        lat,
        lon,
        prioritize_ai_models=prioritize_ai_models,
        has_rrfs=source_data.get("rrfs") is not None,
    )
    # RTMA's precipitation is an analysis, so it leads every forecast (Time Machine
    # only). It is NaN outside its grid, where the next source keeps the hour.
    if source_data.get("rtma") is not None:
        order = ("rtma", *order)
    return _stack_in_order(num_hours, order, source_data)


def _collect_precip_member_masks(num_hours, order, ensemble_data):
    """The ensembles' per-hour member bitmask words, in precipitation priority
    order, for the daily probability (API/daily/builder.py). Each entry is
    ``(source, (num_hours, words) array, member_count)``; sources are kept apart
    because their member counts differ. The merge pads every model to its column
    map, so a store published before the masks gives NaN words, which the daily
    builder treats as uncovered."""
    masks = []
    for source in order:
        entry = ensemble_data.get(source)
        if entry is None:
            continue
        merged, index_map, member_count = entry
        columns = member_mask_columns(index_map)
        masks.append(
            (
                source,
                _normalize_length(num_hours, merged[:, columns], label=source),
                member_count,
            )
        )
    return masks


def _stack_with_priority(
    num_hours, lat, lon, source_data, *, prioritize_ai_models=False
):
    """
    Stack fields with priority based on location.

    Args:
        num_hours: Number of hours.
        lat: Latitude.
        lon: Longitude.
        source_data: Dict mapping source names to data arrays.
        prioritize_ai_models: Whether to prioritize AI model sources in the stacking order.

    Returns:
        Stacked array with sources ordered by priority, and its columns'
        sources (``_stack_in_order``).
    """
    if is_in_canada(lat, lon) and not prioritize_ai_models:
        order = _CANADA_PRIORITY_ORDER
    else:
        gfs_before_dwd = should_gfs_precede_dwd(lat, lon)

        # Select pre-defined order based on priority rules
        if prioritize_ai_models and gfs_before_dwd:
            order = _PRIORITY_ORDER_AI_NA
        elif prioritize_ai_models and not gfs_before_dwd:
            order = _PRIORITY_ORDER_AI_ROW
        elif gfs_before_dwd:
            # North America: ... > ECMWF > GFS > DWD > ERA5
            order = _PRIORITY_ORDER_NA
        else:
            # Rest of world: ... > DWD > ECMWF > GFS > ERA5
            order = _PRIORITY_ORDER_ROW

    if source_data.get("urma") is not None:
        order = ("urma", *order)
    # RRFS is only present for include=rrfs, which asks for it ahead of every
    # other model (URMA is Time Machine only, where RRFS is never read)
    if source_data.get("rrfs") is not None:
        order = ("rrfs", *order)
    return _stack_in_order(num_hours, order, source_data)


def prepare_data_inputs(
    source_list,
    nbm_merged,
    hrrr_merged,
    dwd_mosmix_merged,
    ecmwf_merged,
    gefs_merged,
    gfs_merged,
    era5_merged,
    extra_vars,
    num_hours,
    lat,
    lon,
    prioritize_ai_models=False,
    *,
    hrdps_merged=None,
    reps_merged=None,
    gdps_merged=None,
    geps_merged=None,
    urma_merged=None,
    rtma_merged=None,
    rrfs_merged=None,
    cfs_merged=None,
):
    """
    Prepare data inputs for the hourly block.

    Args:
        source_list: List of available data sources.
        nbm_merged: NBM merged data array.
        hrrr_merged: HRRR merged data array.
        rrfs_merged: RRFS merged data array (include=rrfs only), which leads
            every element it provides.
        cfs_merged: CFS merged data array (future days past the GFS store
            only), last in every element it provides.
        urma_merged: URMA merged data array (Time Machine only), with the hourly
            RTMA in the cells URMA lacks; leads every element it provides.
        rtma_merged: Hourly RTMA merged data array (Time Machine only). Only its
            precipitation is read here; its other fields are in urma_merged.
        dwd_mosmix_merged: DWD MOSMIX merged data array.
        ecmwf_merged: ECMWF merged data array.
        gefs_merged: GEFS merged data array.
        gfs_merged: GFS merged data array.
        era5_merged: ERA5 merged data array.
        extra_vars: List of extra variables to include.
        num_hours: Number of forecast hours.
        lat: Latitude of the forecast location.
        lon: Longitude of the forecast location.
        prioritize_ai_models: Whether to prioritize AI model sources in the stacking order.

    Returns:
        Dictionary containing prepared data inputs for hourly processing.
    """
    # Helper to check if ERA5 is valid (it uses isinstance check in original code)
    era5_valid = isinstance(era5_merged, np.ndarray)
    dwd_valid = isinstance(dwd_mosmix_merged, np.ndarray)
    urma_valid = isinstance(urma_merged, np.ndarray) and "urma" in source_list
    # mm over the hour ending at the row's time, so also its mean rate in mm/h
    rtma_precip = rtma_merged[:, RTMA["accum"]] if rtma_merged is not None else None
    # Each stack's column sources, for flags.sources (see _stack_in_order)
    input_sources = {}

    # --- InterThour_inputs ---
    inter_thour_inputs = {}
    if "nbm" in source_list and nbm_merged is not None:
        inter_thour_inputs["nbm_snow"] = nbm_merged[:, NBM["snow"]]
        inter_thour_inputs["nbm_ice"] = nbm_merged[:, NBM["ice"]]
        inter_thour_inputs["nbm_freezing_rain"] = nbm_merged[:, NBM["freezing_rain"]]
        inter_thour_inputs["nbm_rain"] = nbm_merged[:, NBM["rain"]]

    if (
        ("hrrr_0-18" in source_list)
        and ("hrrr_18-48" in source_list)
        and (hrrr_merged is not None)
    ):
        inter_thour_inputs["hrrr_snow"] = hrrr_merged[:, HRRR["snow"]]
        inter_thour_inputs["hrrr_ice"] = hrrr_merged[:, HRRR["ice"]]
        inter_thour_inputs["hrrr_freezing_rain"] = hrrr_merged[:, HRRR["freezing_rain"]]
        inter_thour_inputs["hrrr_rain"] = hrrr_merged[:, HRRR["rain"]]

    if "ecmwf_ifs" in source_list and ecmwf_merged is not None:
        inter_thour_inputs["ecmwf_ptype"] = ecmwf_merged[:, ECMWF["ptype"]]

    # DWD MOSMIX precipitation type (WMO code)
    if "dwd_mosmix" in source_list and dwd_valid:
        inter_thour_inputs["dwd_mosmix_ptype"] = dwd_mosmix_merged[
            :, DWD_MOSMIX["ptype"]
        ]

    if "gefs" in source_list and gefs_merged is not None:
        inter_thour_inputs["gefs_snow"] = gefs_merged[:, GEFS["snow"]]
        inter_thour_inputs["gefs_ice"] = gefs_merged[:, GEFS["ice"]]
        inter_thour_inputs["gefs_freezing_rain"] = gefs_merged[:, GEFS["freezing_rain"]]
        inter_thour_inputs["gefs_rain"] = gefs_merged[:, GEFS["rain"]]
    elif "gfs" in source_list and gfs_merged is not None:
        inter_thour_inputs["gefs_snow"] = gfs_merged[:, GFS["snow"]]
        inter_thour_inputs["gefs_ice"] = gfs_merged[:, GFS["ice"]]
        inter_thour_inputs["gefs_freezing_rain"] = gfs_merged[:, GFS["freezing_rain"]]
        inter_thour_inputs["gefs_rain"] = gfs_merged[:, GFS["rain"]]

    if "era5" in source_list and era5_valid:
        inter_thour_inputs["era5_ptype"] = era5_merged[:, ERA5["precipitation_type"]]

    _normalize_mapping_lengths(num_hours, inter_thour_inputs)

    # --- prcipIntensity_inputs ---
    prcip_intensity_source_data = {
        "rtma": rtma_precip,
        "rrfs": rrfs_merged[:, RRFS["intensity"]] * 3600
        if rrfs_merged is not None
        else None,
        "nbm": nbm_merged[:, NBM["intensity"]] if nbm_merged is not None else None,
        "hrrr": hrrr_merged[:, HRRR["intensity"]] * 3600
        if (
            ("hrrr_0-18" in source_list)
            and ("hrrr_18-48" in source_list)
            and (hrrr_merged is not None)
        )
        else None,
        "hrdps": hrdps_merged[:, HRDPS["intensity"]] * 3600
        if "hrdps" in source_list and hrdps_merged is not None
        else None,
        "gdps": gdps_merged[:, GDPS["intensity"]] * 3600
        if "gdps" in source_list and gdps_merged is not None
        else None,
        "dwd_mosmix": dwd_mosmix_merged[:, DWD_MOSMIX["accum"]]
        if "dwd_mosmix" in source_list and dwd_valid
        else None,
        "ecmwf": ecmwf_merged[:, ECMWF["accum_mean"]] * 1000
        if "ecmwf_ifs" in source_list and ecmwf_merged is not None
        else None,
        "gefs": gefs_merged[:, GEFS["accum"]]
        if "gefs" in source_list and gefs_merged is not None
        else None,
        "gfs": gfs_merged[:, GFS["intensity"]] * 3600
        if "gfs" in source_list and gfs_merged is not None
        else None,
        "reps": (
            reps_merged[:, REPS["rain"]]
            + reps_merged[:, REPS["snow"]]
            + reps_merged[:, REPS["ice"]]
            + reps_merged[:, REPS["freezing_rain"]]
        )
        if "reps" in source_list and reps_merged is not None
        else None,
        "geps": (
            geps_merged[:, GEPS["rain"]]
            + geps_merged[:, GEPS["snow"]]
            + geps_merged[:, GEPS["ice"]]
            + geps_merged[:, GEPS["freezing_rain"]]
        )
        if "geps" in source_list and geps_merged is not None
        else None,
        # The CFS ingest stores mm/h already (PRATE x 3600)
        "cfs": cfs_merged[:, CFS["intensity"]] if cfs_merged is not None else None,
    }

    era5_rain_intensity = None
    era5_snow_water_equivalent = None

    if "era5" in source_list and era5_valid:
        prcip_intensity_source_data["era5"] = (
            era5_merged[:, ERA5["large_scale_rain_rate"]]
            + era5_merged[:, ERA5["convective_rain_rate"]]
            + era5_merged[:, ERA5["large_scale_snowfall_rate_water_equivalent"]]
            + era5_merged[:, ERA5["convective_snowfall_rate_water_equivalent"]]
        ) * 3600
        era5_rain_intensity = (
            era5_merged[:, ERA5["large_scale_rain_rate"]]
            + era5_merged[:, ERA5["convective_rain_rate"]]
        ) * 3600
        era5_snow_water_equivalent = (
            era5_merged[:, ERA5["large_scale_snowfall_rate_water_equivalent"]]
            + era5_merged[:, ERA5["convective_snowfall_rate_water_equivalent"]]
        ) * 3600

    prcip_intensity_inputs, input_sources["prcipIntensity_inputs"] = (
        _stack_precip_with_priority(
            num_hours,
            lat,
            lon,
            prcip_intensity_source_data,
            prioritize_ai_models=prioritize_ai_models,
        )
    )

    # --- ensemble_precip_rates (mixed GEPS/REPS hours) ---
    # A GEPS or REPS hour typed mixed has one accumulation and intensity for
    # several types. The hourly block splits them by the type means of the model
    # that supplied the hour's intensity, which also supplied its type (the type
    # stack has the same columns). NaN for hours from any other source.
    ensemble_precip_rates = np.full((num_hours, 4), np.nan)
    intensity_sources = input_sources["prcipIntensity_inputs"]
    if intensity_sources:
        hour_source = np.asarray(intensity_sources)[
            np.argmin(np.isnan(prcip_intensity_inputs), axis=1)
        ]
        for source, merged, index_map in (
            ("geps", geps_merged, GEPS),
            ("reps", reps_merged, REPS),
        ):
            if prcip_intensity_source_data.get(source) is None:
                continue
            rows = hour_source == USED_SOURCE_COLUMN[source]
            if rows.any():
                ensemble_precip_rates[rows] = _normalize_length(
                    num_hours,
                    _ensemble_component_rates(merged, index_map),
                    label=source,
                )[rows]

    era5_rain_intensity = (
        _normalize_length(num_hours, era5_rain_intensity)
        if era5_rain_intensity is not None
        else None
    )
    era5_snow_water_equivalent = (
        _normalize_length(num_hours, era5_snow_water_equivalent)
        if era5_snow_water_equivalent is not None
        else None
    )

    # --- prcipProbability_inputs ---
    prcip_probability_inputs, input_sources["prcipProbability_inputs"] = (
        _stack_precip_with_priority(
            num_hours,
            lat,
            lon,
            source_data={
                "nbm": nbm_merged[:, NBM["prob"]] * 0.01
                if nbm_merged is not None
                else None,
                "ecmwf": ecmwf_merged[:, ECMWF["prob"]]
                if "ecmwf_ifs" in source_list and ecmwf_merged is not None
                else None,
                "geps": geps_merged[:, GEPS["prob"]]
                if "geps" in source_list and geps_merged is not None
                else None,
                "reps": reps_merged[:, REPS["prob"]]
                if "reps" in source_list and reps_merged is not None
                else None,
                "gefs": gefs_merged[:, GEFS["prob"]]
                if "gefs" in source_list and gefs_merged is not None
                else None,
                "era5": era5_merged[:, ERA5["prob"]] * 0.01
                if "era5" in source_list and era5_valid
                else None,
                # 0-1 from the 4 members; NaN after the store's ensemble_end
                # (member 01 alone), so those hours have no probability
                "cfs": cfs_merged[:, CFS["prob"]] if cfs_merged is not None else None,
            },
            prioritize_ai_models=prioritize_ai_models,
        )
    )

    # --- precip member masks (daily probability from members) ---
    # Under include=aimodels the AIGEFS / AIFS words were copied into the GEFS /
    # ECMWF columns (forecast_sources), with equal member counts
    precip_member_masks = _collect_precip_member_masks(
        num_hours,
        _precip_priority_order(lat, lon, prioritize_ai_models=prioritize_ai_models),
        {
            "ecmwf": (ecmwf_merged, ECMWF, ENSEMBLE_MEMBER_COUNTS["ECMWF_IFS"])
            if "ecmwf_ifs" in source_list and ecmwf_merged is not None
            else None,
            "geps": (geps_merged, GEPS, ENSEMBLE_MEMBER_COUNTS["GEPS"])
            if "geps" in source_list and geps_merged is not None
            else None,
            "reps": (reps_merged, REPS, ENSEMBLE_MEMBER_COUNTS["REPS"])
            if "reps" in source_list and reps_merged is not None
            else None,
            "gefs": (gefs_merged, GEFS, ENSEMBLE_MEMBER_COUNTS["GEFS"])
            if "gefs" in source_list and gefs_merged is not None
            else None,
            "cfs": (cfs_merged, CFS, ENSEMBLE_MEMBER_COUNTS["CFS"])
            if cfs_merged is not None
            else None,
        },
    )

    # CFS has no categorical precipitation type, so its hours are typed rain or
    # snow by 2 m wet-bulb temperature, which follows the observed rain/snow
    # split much better than air temperature. A single threshold, not a mixed
    # band: the hourly block counts sleet and mixed accumulation as ice, and
    # freezing rain or sleet need a warm layer aloft CFS does not supply here.
    cfs_precip_type = None
    cfs_snow_hours = None
    if cfs_merged is not None:
        cfs_intensity = cfs_merged[:, CFS["intensity"]]
        cfs_wet_bulb_c = wet_bulb_temperature_stull_c(
            cfs_merged[:, CFS["temp"]], cfs_merged[:, CFS["humidity"]]
        )
        cfs_snow_hours = cfs_wet_bulb_c < WET_BULB_RAIN_SNOW_THRESHOLD_C
        # Present exactly when its intensity is, so the type stack lines up
        # with the intensity stack. Dry hours stay "none", and so do wet hours
        # without a wet-bulb (missing temperature or humidity): the hourly
        # block's air-temperature fallback types those instead of them being
        # called rain, which it would turn to freezing rain at or below -1 C.
        cfs_precip_type = np.where(
            np.isnan(cfs_intensity),
            np.nan,
            np.where(
                (cfs_intensity > 0) & np.isfinite(cfs_wet_bulb_c),
                np.where(cfs_snow_hours, PRECIP_IDX["snow"], PRECIP_IDX["rain"]),
                PRECIP_IDX["none"],
            ),
        )

    # --- prcipType_inputs ---
    gfs_precip_type = (
        _component_precip_type(
            gfs_merged[:, GFS["snow"]],
            gfs_merged[:, GFS["ice"]],
            gfs_merged[:, GFS["freezing_rain"]],
            gfs_merged[:, GFS["rain"]],
        )
        if "gfs" in source_list and gfs_merged is not None
        else None
    )
    prcip_type_inputs, input_sources["prcipType_inputs"] = _stack_precip_with_priority(
        num_hours,
        lat,
        lon,
        source_data={
            "rrfs": _component_precip_type(
                rrfs_merged[:, RRFS["snow"]],
                rrfs_merged[:, RRFS["ice"]],
                rrfs_merged[:, RRFS["freezing_rain"]],
                rrfs_merged[:, RRFS["rain"]],
            )
            if rrfs_merged is not None
            else None,
            "nbm": _component_precip_type(
                nbm_merged[:, NBM["snow"]] if nbm_merged is not None else None,
                nbm_merged[:, NBM["ice"]] if nbm_merged is not None else None,
                nbm_merged[:, NBM["freezing_rain"]] if nbm_merged is not None else None,
                nbm_merged[:, NBM["rain"]] if nbm_merged is not None else None,
            )
            if "nbm" in source_list
            else None,
            "hrrr": _component_precip_type(
                hrrr_merged[:, HRRR["snow"]] if hrrr_merged is not None else None,
                hrrr_merged[:, HRRR["ice"]] if hrrr_merged is not None else None,
                hrrr_merged[:, HRRR["freezing_rain"]]
                if hrrr_merged is not None
                else None,
                hrrr_merged[:, HRRR["rain"]] if hrrr_merged is not None else None,
            )
            if (
                ("hrrr_0-18" in source_list)
                and ("hrrr_18-48" in source_list)
                and (hrrr_merged is not None)
            )
            else None,
            "hrdps": map_canadian_precip_type_to_ptype(
                np.round(hrdps_merged[:, HRDPS["ptype"]]),
            )
            if "hrdps" in source_list and hrdps_merged is not None
            else None,
            "gdps": map_canadian_precip_type_to_ptype(
                np.round(gdps_merged[:, GDPS["type"]]),
            )
            if "gdps" in source_list and gdps_merged is not None
            else None,
            "dwd_mosmix": map_wmo4677_to_ptype(
                np.round(dwd_mosmix_merged[:, DWD_MOSMIX["ptype"]]),
                temperature_c=dwd_mosmix_merged[:, DWD_MOSMIX["temp"]],
            )
            if "dwd_mosmix" in source_list and dwd_valid
            else None,
            "ecmwf": _map_grib_precip_type(
                ecmwf_merged[:, ECMWF["ptype"]] if ecmwf_merged is not None else None
            )
            if "ecmwf_ifs" in source_list
            else None,
            "geps": _ensemble_vote_precip_type(geps_merged, GEPS, "GEPS")
            if "geps" in source_list and geps_merged is not None
            else None,
            "reps": _ensemble_vote_precip_type(reps_merged, REPS, "REPS")
            if "reps" in source_list and reps_merged is not None
            else None,
            "gefs": _component_precip_type(
                gefs_merged[:, GEFS["snow"]] if gefs_merged is not None else None,
                gefs_merged[:, GEFS["ice"]] if gefs_merged is not None else None,
                gefs_merged[:, GEFS["freezing_rain"]]
                if gefs_merged is not None
                else None,
                gefs_merged[:, GEFS["rain"]] if gefs_merged is not None else None,
            )
            if "gefs" in source_list and gefs_merged is not None
            else None,
            "gfs": gfs_precip_type,
            "era5": _map_grib_precip_type(
                era5_merged[:, ERA5["precipitation_type"]] if era5_valid else None
            )
            if "era5" in source_list and era5_valid
            else None,
            "cfs": cfs_precip_type,
        },
        prioritize_ai_models=prioritize_ai_models,
    )
    if rtma_precip is not None:
        # RTMA analyses the amount, not the type, so its wet hours are typed here:
        # 1. GFS's type, whichever model leads the type stack: GFS keeps history for
        #    all of RTMA's hours, and can say freezing rain or sleet, which surface
        #    data cannot show.
        # 2. But rain where GFS says snow, sleet or freezing rain and the analysed
        #    wet bulb is too warm for snow (wet_bulb_snow_mask).
        # 3. Where GFS has no type (excluded, missing, or dry there), rain or snow by
        #    the analysed wet bulb.
        # Against 26,790 station reports from last winter this is right 94.8% of the
        # time; without step 2 it is 93.3% (docs/forecast-source-selection).
        # Step 3 is done here because the hourly block's own wet-bulb fallback skips
        # an hour whose model probability is 0 %, which would drop its amount from the
        # rain and snow totals. Without an analysed temperature or dew point, GFS's
        # type stands, and the block types an hour GFS has none for. That relies on
        # these hours having no probability at all: in Time Machine only ERA5 has one,
        # and it ends days before RTMA's 48 hours.
        gfs_type = (
            gfs_precip_type
            if gfs_precip_type is not None
            else np.full(num_hours, np.nan)
        )
        analysed_temp = urma_merged[:, URMA["temp"]]
        analysed_dew = urma_merged[:, URMA["dew"]]
        analysed = np.isfinite(analysed_temp) & np.isfinite(analysed_dew)
        cold_enough = wet_bulb_snow_mask(analysed_temp, analysed_dew)
        rtma_precip_type = np.select(
            [
                np.isnan(rtma_precip),
                rtma_precip <= 0,
                analysed & ~cold_enough,
                gfs_type > PRECIP_IDX["none"],
                analysed & cold_enough,
            ],
            [
                np.nan,
                PRECIP_IDX["none"],
                PRECIP_IDX["rain"],
                gfs_type,
                PRECIP_IDX["snow"],
            ],
            default=PRECIP_IDX["none"],
        )
        # First, as in the intensity stack, whose columns this stack must match
        prcip_type_inputs = np.column_stack((rtma_precip_type, prcip_type_inputs))
        input_sources["prcipType_inputs"] = (
            USED_SOURCE_COLUMN["rtma"],
            *input_sources["prcipType_inputs"],
        )

    # --- temperature_inputs ---
    temperature_inputs, input_sources["temperature_inputs"] = _stack_with_priority(
        num_hours,
        lat,
        lon,
        source_data={
            "urma": urma_merged[:, URMA["temp"]] if urma_valid else None,
            "nbm": nbm_merged[:, NBM["temp"]] if nbm_merged is not None else None,
            "rrfs": rrfs_merged[:, RRFS["temp"]] if rrfs_merged is not None else None,
            "hrrr": hrrr_merged[:, HRRR["temp"]] if hrrr_merged is not None else None,
            "hrdps": hrdps_merged[:, HRDPS["temp"]]
            if hrdps_merged is not None
            else None,
            "gdps": gdps_merged[:, GDPS["temp"]] if gdps_merged is not None else None,
            "dwd_mosmix": dwd_mosmix_merged[:, DWD_MOSMIX["temp"]]
            if dwd_valid
            else None,
            "ecmwf": ecmwf_merged[:, ECMWF["temp"]]
            if ecmwf_merged is not None
            else None,
            "gfs": gfs_merged[:, GFS["temp"]] if gfs_merged is not None else None,
            "era5": era5_merged[:, ERA5["2m_temperature"]] if era5_valid else None,
            "cfs": cfs_merged[:, CFS["temp"]] if cfs_merged is not None else None,
        },
        prioritize_ai_models=prioritize_ai_models,
    )

    # --- dew_inputs ---
    dew_inputs, input_sources["dew_inputs"] = _stack_with_priority(
        num_hours,
        lat,
        lon,
        source_data={
            "urma": urma_merged[:, URMA["dew"]] if urma_valid else None,
            "nbm": nbm_merged[:, NBM["dew"]] if nbm_merged is not None else None,
            "rrfs": rrfs_merged[:, RRFS["dew"]] if rrfs_merged is not None else None,
            "hrrr": hrrr_merged[:, HRRR["dew"]] if hrrr_merged is not None else None,
            "hrdps": hrdps_merged[:, HRDPS["dew"]]
            if hrdps_merged is not None
            else None,
            "gdps": gdps_merged[:, GDPS["dew"]] if gdps_merged is not None else None,
            "dwd_mosmix": dwd_mosmix_merged[:, DWD_MOSMIX["dew"]]
            if dwd_valid
            else None,
            "ecmwf": ecmwf_merged[:, ECMWF["dew"]]
            if ecmwf_merged is not None
            else None,
            "gfs": gfs_merged[:, GFS["dew"]] if gfs_merged is not None else None,
            "era5": era5_merged[:, ERA5["2m_dewpoint_temperature"]]
            if era5_valid
            else None,
            "cfs": cfs_merged[:, CFS["dew"]] if cfs_merged is not None else None,
        },
        prioritize_ai_models=prioritize_ai_models,
    )

    # --- humidity_inputs ---
    # In North America, DWD MOSMIX should be below GFS for this variable
    era5_humidity = None
    if era5_valid:
        era5_humidity = (
            relative_humidity_from_dewpoint_c(
                era5_merged[:, ERA5["2m_temperature"]],
                era5_merged[:, ERA5["2m_dewpoint_temperature"]],
            )
            * 100
        )

    humidity_inputs, input_sources["humidity_inputs"] = _stack_with_priority(
        num_hours,
        lat,
        lon,
        source_data={
            "urma": urma_merged[:, URMA["humidity"]] * 100 if urma_valid else None,
            "nbm": nbm_merged[:, NBM["humidity"]] if nbm_merged is not None else None,
            "rrfs": rrfs_merged[:, RRFS["humidity"]]
            if rrfs_merged is not None
            else None,
            "hrrr": hrrr_merged[:, HRRR["humidity"]]
            if hrrr_merged is not None
            else None,
            "hrdps": hrdps_merged[:, HRDPS["rh"]] if hrdps_merged is not None else None,
            "gdps": gdps_merged[:, GDPS["rh"]] if gdps_merged is not None else None,
            "dwd_mosmix": dwd_mosmix_merged[:, DWD_MOSMIX["humidity"]]
            if dwd_valid
            else None,
            "ecmwf": ecmwf_merged[:, ECMWF["humidity"]]
            if ecmwf_merged is not None
            else None,
            "gfs": gfs_merged[:, GFS["humidity"]] if gfs_merged is not None else None,
            "era5": era5_humidity,
            "cfs": cfs_merged[:, CFS["humidity"]] if cfs_merged is not None else None,
        },
        prioritize_ai_models=prioritize_ai_models,
    )

    # --- pressure_inputs ---
    pressure_inputs, input_sources["pressure_inputs"] = _stack_with_priority(
        num_hours,
        lat,
        lon,
        source_data={
            "rrfs": rrfs_merged[:, RRFS["pressure"]]
            if rrfs_merged is not None
            else None,
            "hrrr": hrrr_merged[:, HRRR["pressure"]]
            if hrrr_merged is not None
            else None,
            "hrdps": hrdps_merged[:, HRDPS["pressure"]]
            if hrdps_merged is not None
            else None,
            "gdps": gdps_merged[:, GDPS["pressure"]]
            if gdps_merged is not None
            else None,
            "dwd_mosmix": dwd_mosmix_merged[:, DWD_MOSMIX["pressure"]]
            if dwd_valid
            else None,
            "ecmwf": ecmwf_merged[:, ECMWF["pressure"]]
            if ecmwf_merged is not None
            else None,
            "gfs": gfs_merged[:, GFS["pressure"]] if gfs_merged is not None else None,
            "era5": era5_merged[:, ERA5["mean_sea_level_pressure"]]
            if era5_valid
            else None,
            "cfs": cfs_merged[:, CFS["pressure"]] if cfs_merged is not None else None,
        },
        prioritize_ai_models=prioritize_ai_models,
    )

    # --- wind inputs ---
    wind_inputs, input_sources["wind_inputs"] = _stack_with_priority(
        num_hours,
        lat,
        lon,
        source_data={
            "urma": _wind_speed(
                urma_merged[:, URMA["wind_u"]], urma_merged[:, URMA["wind_v"]]
            )
            if urma_valid
            else None,
            "nbm": nbm_merged[:, NBM["wind"]] if nbm_merged is not None else None,
            "rrfs": _wind_speed(
                rrfs_merged[:, RRFS["wind_u"]], rrfs_merged[:, RRFS["wind_v"]]
            )
            if rrfs_merged is not None
            else None,
            "hrrr": _wind_speed(
                hrrr_merged[:, HRRR["wind_u"]], hrrr_merged[:, HRRR["wind_v"]]
            )
            if hrrr_merged is not None
            else None,
            "hrdps": hrdps_merged[:, HRDPS["wind"]]
            if hrdps_merged is not None
            else None,
            "gdps": gdps_merged[:, GDPS["wind"]] if gdps_merged is not None else None,
            "dwd_mosmix": _wind_speed(
                dwd_mosmix_merged[:, DWD_MOSMIX["wind_u"]],
                dwd_mosmix_merged[:, DWD_MOSMIX["wind_v"]],
            )
            if dwd_valid
            else None,
            "ecmwf": _wind_speed(
                ecmwf_merged[:, ECMWF["wind_u"]], ecmwf_merged[:, ECMWF["wind_v"]]
            )
            if ecmwf_merged is not None
            else None,
            "gfs": _wind_speed(
                gfs_merged[:, GFS["wind_u"]], gfs_merged[:, GFS["wind_v"]]
            )
            if gfs_merged is not None
            else None,
            "era5": _wind_speed(
                era5_merged[:, ERA5["10m_u_component_of_wind"]],
                era5_merged[:, ERA5["10m_v_component_of_wind"]],
            )
            if era5_valid
            else None,
            "cfs": _wind_speed(
                cfs_merged[:, CFS["wind_u"]], cfs_merged[:, CFS["wind_v"]]
            )
            if cfs_merged is not None
            else None,
        },
        prioritize_ai_models=prioritize_ai_models,
    )

    # --- gust_inputs ---
    gust_inputs, input_sources["gust_inputs"] = _stack_with_priority(
        num_hours,
        lat,
        lon,
        source_data={
            "urma": urma_merged[:, URMA["gust"]] if urma_valid else None,
            "nbm": nbm_merged[:, NBM["gust"]] if nbm_merged is not None else None,
            "rrfs": rrfs_merged[:, RRFS["gust"]] if rrfs_merged is not None else None,
            "hrrr": hrrr_merged[:, HRRR["gust"]] if hrrr_merged is not None else None,
            "hrdps": hrdps_merged[:, HRDPS["gust"]]
            if hrdps_merged is not None
            else None,
            "gdps": gdps_merged[:, GDPS["gust"]] if gdps_merged is not None else None,
            "dwd_mosmix": dwd_mosmix_merged[:, DWD_MOSMIX["gust"]]
            if dwd_valid
            else None,
            "gfs": gfs_merged[:, GFS["gust"]] if gfs_merged is not None else None,
            "era5": era5_merged[:, ERA5["instantaneous_10m_wind_gust"]]
            if era5_valid
            else None,
            # CFS has no gust field: estimated from its 10 m wind rather than
            # the hourly block's fallback of the wind speed itself
            "cfs": estimate_cfs_gust(
                _wind_speed(cfs_merged[:, CFS["wind_u"]], cfs_merged[:, CFS["wind_v"]])
            )
            if cfs_merged is not None
            else None,
        },
        prioritize_ai_models=prioritize_ai_models,
    )

    # --- bearing_inputs ---
    bearing_inputs, input_sources["bearing_inputs"] = _stack_with_priority(
        num_hours,
        lat,
        lon,
        source_data={
            "urma": _bearing(
                urma_merged[:, URMA["wind_u"]], urma_merged[:, URMA["wind_v"]]
            )
            if urma_valid
            else None,
            "nbm": nbm_merged[:, NBM["bearing"]] if nbm_merged is not None else None,
            "rrfs": _bearing(
                rrfs_merged[:, RRFS["wind_u"]], rrfs_merged[:, RRFS["wind_v"]]
            )
            if rrfs_merged is not None
            else None,
            "hrrr": _bearing(
                hrrr_merged[:, HRRR["wind_u"]], hrrr_merged[:, HRRR["wind_v"]]
            )
            if hrrr_merged is not None
            else None,
            "hrdps": hrdps_merged[:, HRDPS["wind_dir"]]
            if hrdps_merged is not None
            else None,
            "gdps": gdps_merged[:, GDPS["wind_dir"]]
            if gdps_merged is not None
            else None,
            "dwd_mosmix": _bearing(
                dwd_mosmix_merged[:, DWD_MOSMIX["wind_u"]],
                dwd_mosmix_merged[:, DWD_MOSMIX["wind_v"]],
            )
            if dwd_valid
            else None,
            "ecmwf": _bearing(
                ecmwf_merged[:, ECMWF["wind_u"]], ecmwf_merged[:, ECMWF["wind_v"]]
            )
            if ecmwf_merged is not None
            else None,
            "gfs": _bearing(gfs_merged[:, GFS["wind_u"]], gfs_merged[:, GFS["wind_v"]])
            if gfs_merged is not None
            else None,
            "era5": _bearing(
                era5_merged[:, ERA5["10m_u_component_of_wind"]],
                era5_merged[:, ERA5["10m_v_component_of_wind"]],
            )
            if era5_valid
            else None,
            "cfs": _bearing(cfs_merged[:, CFS["wind_u"]], cfs_merged[:, CFS["wind_v"]])
            if cfs_merged is not None
            else None,
        },
        prioritize_ai_models=prioritize_ai_models,
    )

    # --- cloud_inputs ---
    cloud_inputs, input_sources["cloud_inputs"] = _stack_with_priority(
        num_hours,
        lat,
        lon,
        source_data={
            "urma": urma_merged[:, URMA["cloud"]] * 0.01 if urma_valid else None,
            "nbm": nbm_merged[:, NBM["cloud"]] * 0.01
            if nbm_merged is not None
            else None,
            "rrfs": rrfs_merged[:, RRFS["cloud"]] * 0.01
            if rrfs_merged is not None
            else None,
            "hrrr": hrrr_merged[:, HRRR["cloud"]] * 0.01
            if hrrr_merged is not None
            else None,
            "hrdps": hrdps_merged[:, HRDPS["cloud"]] * 0.01
            if hrdps_merged is not None
            else None,
            "gdps": gdps_merged[:, GDPS["cloud"]] * 0.01
            if gdps_merged is not None
            else None,
            "dwd_mosmix": dwd_mosmix_merged[:, DWD_MOSMIX["cloud"]] * 0.01
            if dwd_valid
            else None,
            "ecmwf": ecmwf_merged[:, ECMWF["cloud"]] * 0.01
            if ecmwf_merged is not None
            else None,
            "gfs": gfs_merged[:, GFS["cloud"]] * 0.01
            if gfs_merged is not None
            else None,
            "era5": era5_merged[:, ERA5["total_cloud_cover"]] if era5_valid else None,
            "cfs": cfs_merged[:, CFS["cloud"]] * 0.01
            if cfs_merged is not None
            else None,
        },
        prioritize_ai_models=prioritize_ai_models,
    )

    # --- uv_inputs ---
    uv_inputs, input_sources["uv_inputs"] = _stack_with_priority(
        num_hours,
        lat,
        lon,
        source_data={
            "hrdps": hrdps_merged[:, HRDPS["uv"]] if hrdps_merged is not None else None,
            "gdps": gdps_merged[:, GDPS["uv"]] if gdps_merged is not None else None,
            "gfs": (gfs_merged[:, GFS["uv"]] * 18.9 * 0.025)
            if gfs_merged is not None
            else None,
            "era5": (
                era5_merged[:, ERA5["downward_uv_radiation_at_the_surface"]]
                / 3600
                * 40
                * 0.0025
            )
            if era5_valid
            else None,
            # CFS has no UV field: estimated from the sun's height at each
            # hour's valid time (column 0) and its cloud cover (%)
            "cfs": estimate_cfs_uv_index(
                lat, lon, cfs_merged[:, 0], cfs_merged[:, CFS["cloud"]] * 0.01
            )
            if cfs_merged is not None
            else None,
        },
        prioritize_ai_models=prioritize_ai_models,
    )

    # --- vis_inputs ---
    vis_inputs, input_sources["vis_inputs"] = _stack_with_priority(
        num_hours,
        lat,
        lon,
        source_data={
            "urma": urma_merged[:, URMA["vis"]] if urma_valid else None,
            "nbm": nbm_merged[:, NBM["vis"]] if nbm_merged is not None else None,
            "rrfs": rrfs_merged[:, RRFS["vis"]] if rrfs_merged is not None else None,
            "hrrr": hrrr_merged[:, HRRR["vis"]] if hrrr_merged is not None else None,
            "dwd_mosmix": dwd_mosmix_merged[:, DWD_MOSMIX["vis"]]
            if dwd_valid
            else None,
            "gfs": gfs_merged[:, GFS["vis"]] if gfs_merged is not None else None,
            "era5": estimate_visibility_gultepe_rh_pr_numpy(
                era5_merged, var_index=ERA5, var_axis=1
            )
            if era5_valid
            else None,
            # CFS has no visibility field: estimated from its 2 m temperature,
            # humidity (%), precipitation rate (mm/h) and 10 m wind
            "cfs": estimate_cfs_visibility(
                cfs_merged[:, CFS["temp"]],
                cfs_merged[:, CFS["humidity"]],
                cfs_merged[:, CFS["intensity"]],
                _wind_speed(cfs_merged[:, CFS["wind_u"]], cfs_merged[:, CFS["wind_v"]]),
            )
            if cfs_merged is not None
            else None,
        },
        prioritize_ai_models=prioritize_ai_models,
    )

    # --- ozone_inputs ---
    ozone_inputs, input_sources["ozone_inputs"] = _stack_with_priority(
        num_hours,
        lat,
        lon,
        source_data={
            "gdps": gdps_merged[:, GDPS["ozone"]] if gdps_merged is not None else None,
            "gfs": gfs_merged[:, GFS["ozone"]] if gfs_merged is not None else None,
            "era5": era5_merged[:, ERA5["total_column_ozone"]] * 46696
            if era5_valid
            else None,
        },
        prioritize_ai_models=prioritize_ai_models,
    )

    # --- smoke_inputs ---
    smoke_inputs, input_sources["smoke_inputs"] = _stack_fields(
        num_hours,
        rrfs=rrfs_merged[:, RRFS["smoke"]] if rrfs_merged is not None else None,
        hrrr=hrrr_merged[:, HRRR["smoke"]] if hrrr_merged is not None else None,
    )

    # --- accum_inputs ---
    accum_inputs, input_sources["accum_inputs"] = _stack_precip_with_priority(
        num_hours,
        lat,
        lon,
        source_data={
            "rtma": rtma_precip,
            "nbm": nbm_merged[:, NBM["accum"]] if nbm_merged is not None else None,
            "rrfs": rrfs_merged[:, RRFS["accum"]] if rrfs_merged is not None else None,
            "hrrr": hrrr_merged[:, HRRR["accum"]] if hrrr_merged is not None else None,
            "hrdps": hrdps_merged[:, HRDPS["accum"]]
            if hrdps_merged is not None
            else None,
            "gdps": gdps_merged[:, GDPS["accum"]] if gdps_merged is not None else None,
            "dwd_mosmix": dwd_mosmix_merged[:, DWD_MOSMIX["accum"]]
            if dwd_valid
            else None,  # kg/m^2 = mm
            "ecmwf": ecmwf_merged[:, ECMWF["accum_mean"]] * 1000
            if ecmwf_merged is not None
            else None,
            "gefs": gefs_merged[:, GEFS["accum"]] if gefs_merged is not None else None,
            "geps": geps_merged[:, GEPS["accum"]] if geps_merged is not None else None,
            "reps": reps_merged[:, REPS["accum"]] if reps_merged is not None else None,
            "gfs": gfs_merged[:, GFS["accum"]] if gfs_merged is not None else None,
            "era5": era5_merged[:, ERA5["total_precipitation"]] * 1000
            if era5_valid
            else None,
            # An hourly mean rate in mm/h is that hour's accumulation in mm
            "cfs": cfs_merged[:, CFS["intensity"]] if cfs_merged is not None else None,
        },
        prioritize_ai_models=prioritize_ai_models,
    )

    # --- nearstorm_inputs ---
    nearstorm_dist, input_sources["nearstorm_dist"] = _stack_fields(
        num_hours,
        gfs=np.maximum(gfs_merged[:, GFS["storm_dist"]], 0)
        if gfs_merged is not None
        else None,
    )
    nearstorm_dir, input_sources["nearstorm_dir"] = _stack_fields(
        num_hours,
        gfs=gfs_merged[:, GFS["storm_dir"]] if gfs_merged is not None else None,
    )
    nearstorm_inputs = {"dist": nearstorm_dist, "dir": nearstorm_dir}

    # --- station_pressure_inputs ---
    station_pressure_inputs = None
    if "stationPressure" in extra_vars:
        station_pressure_inputs, input_sources["station_pressure_inputs"] = (
            _stack_fields(
                num_hours,
                urma=urma_merged[:, URMA["pressure"]] if urma_valid else None,
                era5=era5_merged[:, ERA5["surface_pressure"]] if era5_valid else None,
                gfs=gfs_merged[:, GFS["station_pressure"]]
                if gfs_merged is not None
                else None,
                hrdps=hrdps_merged[:, HRDPS["station_pressure"]]
                if hrdps_merged is not None
                else None,
                gdps=gdps_merged[:, GDPS["station_pressure"]]
                if gdps_merged is not None
                else None,
                cfs=cfs_merged[:, CFS["station_pressure"]]
                if cfs_merged is not None
                else None,
            )
        )

    # --- fire_inputs ---
    fire_inputs = np.full((num_hours, 1), np.nan)
    input_sources["fire_inputs"] = ()

    # --- feels_like_inputs ---
    gfs_apparent = gfs_merged[:, GFS["apparent"]] if gfs_merged is not None else None
    if gfs_apparent is not None and era5_valid:
        # Time machine with ERA5 and GFS: where ERA5 has the hour, feels-like is
        # computed from ERA5's temperature, wind and humidity (as for an ERA5-only
        # request) rather than taken from GFS's apparent temperature.
        era5_temp = _normalize_length(
            num_hours, era5_merged[:, ERA5["2m_temperature"]], label="era5"
        )
        gfs_apparent = np.where(
            np.isfinite(era5_temp),
            np.nan,
            _normalize_length(num_hours, gfs_apparent, label="gfs"),
        )
    # CFS has no apparent temperature: on its hours feels-like is computed from
    # its temperature (C by now), humidity (% to fraction), wind and solar
    # radiation, with the formula the hourly block uses for apparentTemperature.
    cfs_apparent = None
    if cfs_merged is not None:
        cfs_apparent = calculate_apparent_temperature(
            cfs_merged[:, CFS["temp"]],
            cfs_merged[:, CFS["humidity"]] * 0.01,
            _wind_speed(cfs_merged[:, CFS["wind_u"]], cfs_merged[:, CFS["wind_v"]]),
            solar=cfs_merged[:, CFS["solar"]],
        )
    feels_like_inputs, input_sources["feels_like_inputs"] = _stack_fields(
        num_hours,
        nbm=nbm_merged[:, NBM["apparent"]] if nbm_merged is not None else None,
        gfs=gfs_apparent,
        cfs=cfs_apparent,
    )

    # --- solar_inputs ---
    solar_inputs, input_sources["solar_inputs"] = _stack_with_priority(
        num_hours,
        lat,
        lon,
        source_data={
            "nbm": nbm_merged[:, NBM["solar"]] if nbm_merged is not None else None,
            "rrfs": rrfs_merged[:, RRFS["solar"]] if rrfs_merged is not None else None,
            "hrrr": hrrr_merged[:, HRRR["solar"]] if hrrr_merged is not None else None,
            "hrdps": hrdps_merged[:, HRDPS["solar"]]
            if hrdps_merged is not None
            else None,
            "gdps": gdps_merged[:, GDPS["solar"]] if gdps_merged is not None else None,
            "dwd_mosmix": dwd_mosmix_merged[:, DWD_MOSMIX["solar"]]
            if dwd_valid
            else None,
            "gfs": gfs_merged[:, GFS["solar"]] if gfs_merged is not None else None,
            "era5": era5_merged[:, ERA5["surface_solar_radiation_downwards"]] / 3600
            if era5_valid
            else None,
            "cfs": cfs_merged[:, CFS["solar"]] if cfs_merged is not None else None,
        },
        prioritize_ai_models=prioritize_ai_models,
    )

    # --- cape_inputs ---
    cape_inputs, input_sources["cape_inputs"] = _stack_fields(
        num_hours,
        rrfs=rrfs_merged[:, RRFS["cape"]] if rrfs_merged is not None else None,
        nbm=nbm_merged[:, NBM["cape"]] if nbm_merged is not None else None,
        hrrr=hrrr_merged[:, HRRR["cape"]] if hrrr_merged is not None else None,
        hrdps=hrdps_merged[:, HRDPS["cape"]] if hrdps_merged is not None else None,
        gdps=gdps_merged[:, GDPS["cape"]] if gdps_merged is not None else None,
        era5=era5_merged[:, ERA5["convective_available_potential_energy"]]
        if era5_valid
        else None,
        gfs=gfs_merged[:, GFS["cape"]] if gfs_merged is not None else None,
    )

    # --- lifted_index_inputs ---
    # The thunderstorm indices use the usual regional priority: the Canadian
    # models first in Canada, GFS ahead of GDPS elsewhere. HRDPS stores the
    # surface-parcel LFTX, while GDPS (MU-VT) and GFS (4LFTX) store a
    # most-unstable / best-layer lifted index. RRFS (include=rrfs) stores the
    # 500-1000 mb layer lifted index.
    lifted_index_inputs, input_sources["lifted_index_inputs"] = _stack_with_priority(
        num_hours,
        lat,
        lon,
        source_data={
            "rrfs": rrfs_merged[:, RRFS["lifted_index"]]
            if rrfs_merged is not None
            else None,
            "hrdps": hrdps_merged[:, HRDPS["lifted_index"]]
            if hrdps_merged is not None
            else None,
            "gdps": gdps_merged[:, GDPS["lifted_index"]]
            if gdps_merged is not None
            else None,
            "gfs": gfs_merged[:, GFS["lifted_index"]]
            if gfs_merged is not None
            else None,
        },
        prioritize_ai_models=prioritize_ai_models,
    )

    # --- vertical_velocity_inputs ---
    # 500 hPa omega (Pa/s) from every source
    vertical_velocity_inputs, input_sources["vertical_velocity_inputs"] = (
        _stack_with_priority(
            num_hours,
            lat,
            lon,
            source_data={
                "hrdps": hrdps_merged[:, HRDPS["vertical_velocity"]]
                if hrdps_merged is not None
                else None,
                "gdps": gdps_merged[:, GDPS["vertical_velocity"]]
                if gdps_merged is not None
                else None,
                "gfs": gfs_merged[:, GFS["vertical_velocity"]]
                if gfs_merged is not None
                else None,
            },
            prioritize_ai_models=prioritize_ai_models,
        )
    )

    # --- convective_inhibition_inputs ---
    convective_inhibition_inputs, input_sources["convective_inhibition_inputs"] = (
        _stack_with_priority(
            num_hours,
            lat,
            lon,
            source_data={
                "rrfs": rrfs_merged[:, RRFS["cin"]]
                if rrfs_merged is not None
                else None,
                "gdps": gdps_merged[:, GDPS["cin"]]
                if gdps_merged is not None
                else None,
                "gfs": gfs_merged[:, GFS["cin"]] if gfs_merged is not None else None,
            },
            prioritize_ai_models=prioritize_ai_models,
        )
    )

    # --- k_index_inputs ---
    k_index_inputs, input_sources["k_index_inputs"] = _stack_fields(
        num_hours,
        gdps=gdps_merged[:, GDPS["k_index"]] if gdps_merged is not None else None,
    )

    # --- error_inputs ---
    error_inputs, input_sources["error_inputs"] = _stack_fields(
        num_hours,
        ecmwf=ecmwf_merged[:, ECMWF["accum_stddev"]] * 1000
        if ecmwf_merged is not None
        else None,
        gefs=gefs_merged[:, GEFS["error"]] if gefs_merged is not None else None,
        geps=geps_merged[:, GEPS["error"]] if geps_merged is not None else None,
        reps=reps_merged[:, REPS["error"]] if reps_merged is not None else None,
        cfs=cfs_merged[:, CFS["error"]] if cfs_merged is not None else None,
    )

    return {
        "InterThour_inputs": inter_thour_inputs,
        "prcipIntensity_inputs": prcip_intensity_inputs,
        "prcipProbability_inputs": prcip_probability_inputs,
        "precip_member_masks": precip_member_masks,
        "prcipType_inputs": prcip_type_inputs,
        "ensemble_precip_rates": ensemble_precip_rates,
        "temperature_inputs": temperature_inputs,
        "dew_inputs": dew_inputs,
        "humidity_inputs": humidity_inputs,
        "pressure_inputs": pressure_inputs,
        "wind_inputs": wind_inputs,
        "gust_inputs": gust_inputs,
        "bearing_inputs": bearing_inputs,
        "cloud_inputs": cloud_inputs,
        "uv_inputs": uv_inputs,
        "vis_inputs": vis_inputs,
        "ozone_inputs": ozone_inputs,
        "smoke_inputs": smoke_inputs,
        "accum_inputs": accum_inputs,
        "nearstorm_inputs": nearstorm_inputs,
        "station_pressure_inputs": station_pressure_inputs,
        "era5_rain_intensity": era5_rain_intensity,
        "era5_snow_water_equivalent": era5_snow_water_equivalent,
        "fire_inputs": fire_inputs,
        "feels_like_inputs": feels_like_inputs,
        "solar_inputs": solar_inputs,
        "cape_inputs": cape_inputs,
        "error_inputs": error_inputs,
        "lifted_index_inputs": lifted_index_inputs,
        "vertical_velocity_inputs": vertical_velocity_inputs,
        "convective_inhibition_inputs": convective_inhibition_inputs,
        "k_index_inputs": k_index_inputs,
        "input_sources": input_sources,
    }


def prepare_aq_inputs(
    num_hours,
    dataOut_raqdps,
    dataOut_silam,
    hour_array_grib,
    *,
    with_hour_sources=False,
    dataOut_rdaqa=None,
):
    """Prepare air-quality concentration arrays aligned to the request hour grid.

    Returns a dict with keys: pm25, pm10, o3, no2, so2, co, smoke_frp, lead_in.
    Each value but lead_in is a 1-D numpy array of length ``num_hours`` in the model's
    native units (µg/m³ for PM; ppb for gases).  Missing values are NaN.

    ``lead_in`` holds the same pollutants for the AQ_LEAD_IN_HOURS before the grid
    starts at local midnight, already in memory because the stores are read whole.
    The AQI's averaging windows need them, or they are short for most of today.

    Priority per pollutant and hour: RDAQA > RAQDPS > SILAM.
    RDAQA (ECCC's hourly analysis: RAQDPS pulled toward AirNow and Canadian
    monitor observations) only holds past hours, up to its newest analysis, so
    it gives the past hours and the averaging windows' lead-in, and RAQDPS the
    forecast. Neither has CO; it comes from SILAM unconditionally.
    ``rdaqa_times`` is the RDAQA analysis time behind each lead-in hour, then
    each grid hour (``AQ_LEAD_IN_HOURS + num_hours`` values, NaN where RDAQA
    supplied no pollutant). It is the analysis's own time, not the hour it was
    matched to (they differ by 30 min at fractional UTC offsets); the currently
    block takes the newest one at or before the requested time (see
    ``RDAQA_CURRENT_MAX_AGE_HOURS``).
    ``smoke_frp`` is SILAM PM_FRP_column divided by BLH to convert from the
    stored column-burden units (µg/m²) to a near-surface concentration (µg/m³).
    It is used as a lower-priority smoke source after HRRR.

    With ``with_hour_sources``, ``hour_sources`` maps "rdaqa", "raqdps" and
    "silam" to the hours each supplied a returned concentration (flags.sources),
    and ``lead_hour_sources`` does the same for the lead-in hours.
    """
    nan_row = np.full(num_hours, np.nan)

    def _match_hours(data, request_times):
        """For each requested hour, the row of ``data`` nearest in time, and
        whether it is close enough to use."""
        # Time column is column 0 (unix seconds); match to hour_array_grib.
        # SILAM timestamps are stored as float32 (±64 s rounding at ~1.75e9).
        # Locations in fractional UTC-offset timezones (e.g. UTC±3:30, UTC+5:30)
        # produce request timestamps that are exactly 1800 s from the nearest
        # SILAM hour.  Float32 rounding can push the stored SILAM timestamp
        # ~64 s away, making diff > 1800 for ~44 % of hours.
        # Using a tolerance of one full SILAM time-step (3600 s) ensures the
        # nearest available hour is always matched while still rejecting gaps
        # larger than one hour.
        # A row with no data has a NaN time. argmin stops at the first NaN, which
        # would unmatch every hour and lose the model, so those rows can't match.
        time_col = data[:, 0].astype(float)
        time_col[np.isnan(time_col)] = np.inf
        request_hours = np.asarray(request_times, dtype=float)
        diff = np.abs(time_col[np.newaxis, :] - request_hours[:, np.newaxis])
        best = np.argmin(diff, axis=1)
        matched = diff[np.arange(len(best)), best] < 3600  # within one SILAM time-step
        return best, matched

    # The time matching is the same for every variable of a model, so do it once
    raqdps_match = (
        _match_hours(dataOut_raqdps, hour_array_grib)
        if isinstance(dataOut_raqdps, np.ndarray)
        else None
    )
    silam_match = (
        _match_hours(dataOut_silam, hour_array_grib)
        if isinstance(dataOut_silam, np.ndarray)
        else None
    )
    rdaqa_match = (
        _match_hours(dataOut_rdaqa, hour_array_grib)
        if isinstance(dataOut_rdaqa, np.ndarray)
        else None
    )

    def _extract(data, match, var_idx):
        """Extract ``var_idx`` column from a zarr read result, aligned to ``hour_array_grib``."""
        if match is None:
            return None
        best, matched = match
        try:
            col = data[:, var_idx].astype(float)
        except IndexError:
            return None
        out = np.full(len(best), np.nan)
        out[matched] = col[best[matched]]
        return out

    raqdps_pm25 = _extract(dataOut_raqdps, raqdps_match, RAQDPS["pm25"])
    raqdps_pm10 = _extract(dataOut_raqdps, raqdps_match, RAQDPS["pm10"])
    raqdps_no2 = _extract(dataOut_raqdps, raqdps_match, RAQDPS["no2"])
    raqdps_o3 = _extract(dataOut_raqdps, raqdps_match, RAQDPS["o3"])
    raqdps_so2 = _extract(dataOut_raqdps, raqdps_match, RAQDPS["so2"])

    rdaqa_pm25 = _extract(dataOut_rdaqa, rdaqa_match, RDAQA["pm25"])
    rdaqa_pm10 = _extract(dataOut_rdaqa, rdaqa_match, RDAQA["pm10"])
    rdaqa_no2 = _extract(dataOut_rdaqa, rdaqa_match, RDAQA["no2"])
    rdaqa_o3 = _extract(dataOut_rdaqa, rdaqa_match, RDAQA["o3"])
    rdaqa_so2 = _extract(dataOut_rdaqa, rdaqa_match, RDAQA["so2"])

    silam_pm25 = _extract(dataOut_silam, silam_match, SILAM["pm25"])
    silam_pm10 = _extract(dataOut_silam, silam_match, SILAM["pm10"])
    silam_no2 = _extract(dataOut_silam, silam_match, SILAM["no2"])
    silam_o3 = _extract(dataOut_silam, silam_match, SILAM["o3"])
    silam_so2 = _extract(dataOut_silam, silam_match, SILAM["so2"])
    silam_co = _extract(dataOut_silam, silam_match, SILAM["co"])
    silam_smoke_frp = _extract(dataOut_silam, silam_match, SILAM["pm_frp_column"])
    silam_blh = _extract(dataOut_silam, silam_match, SILAM["blh"])

    def _prefer(primary, fallback):
        """Return primary where not-NaN, else fallback."""
        if primary is None and fallback is None:
            return nan_row.copy()
        if primary is None:
            return fallback.copy() if fallback is not None else nan_row.copy()
        if fallback is None:
            return primary.copy()
        out = primary.copy()
        nan_mask = np.isnan(out)
        out[nan_mask] = fallback[nan_mask]
        return out

    def _rdaqa_then_raqdps(rdaqa_values, raqdps_values):
        """RDAQA where it has values, else RAQDPS; None if neither was read, so
        the result still falls back to SILAM at its own length (the lead-in's
        is AQ_LEAD_IN_HOURS, not num_hours)."""
        if rdaqa_values is None and raqdps_values is None:
            return None
        return _prefer(rdaqa_values, raqdps_values)

    # Estimate near-surface smoke concentration from SILAM PM_FRP column.
    #
    # PM_FRP_column is a vertically integrated fire PM burden (µg/m²), not a
    # surface concentration. Since the vertical distribution is unavailable in
    # the surface product, we approximate a surface concentration by:
    #
    #   1. Dividing by an effective plume depth (rather than BLH alone).
    #   2. Scaling according to the modeled surface PM2.5.
    #   3. Capping the result relative to PM2.5 to avoid unrealistic cases where
    #      estimated smoke greatly exceeds the total surface particulate mass.
    #
    # This is an empirical approximation intended to produce a stable "surface
    # smoke" field comparable to HRRR, not a physically exact conversion.

    if silam_smoke_frp is not None:
        # --- Effective plume depth ---------------------------------------------
        if silam_blh is not None:
            effective_depth = np.where(
                np.isnan(silam_blh),
                3000.0,
                np.clip(silam_blh * 3.0, 2000.0, 6000.0),
            )
        else:
            effective_depth = np.full(num_hours, 3000.0)

        raw_smoke = silam_smoke_frp / effective_depth

        # --- Weight using surface PM2.5 ----------------------------------------
        if silam_pm25 is not None:
            has_pm25 = np.isfinite(silam_pm25)
            weight = np.clip(silam_pm25 / 25.0, 0.10, 1.0)
            weighted_smoke = raw_smoke * weight

            # --- Final cap -----------------------------------------------------
            max_factor = np.where(
                silam_pm25 < 5.0,
                2.0,
                np.where(
                    silam_pm25 < 15.0,
                    3.0,
                    np.where(
                        silam_pm25 < 35.0,
                        4.0,
                        5.0,
                    ),
                ),
            )

            capped_smoke = np.minimum(
                weighted_smoke,
                np.maximum(silam_pm25 * max_factor, 10.0),
            )
            smoke = np.where(has_pm25, capped_smoke, raw_smoke)

        else:
            smoke = raw_smoke

        smoke_frp_m3 = smoke

    else:
        smoke_frp_m3 = nan_row.copy()

    # The hours before the grid. RDAQA keeps HISTORY_PERIODS["RDAQA"] hours,
    # which covers them; where it has none (outside its domain, or a missing
    # hour) RAQDPS reaches back to its latest run and SILAM before that, as for
    # any other hour.
    lead_in = {}
    rdaqa_lead = {}
    # Each lead-in pollutant's (RDAQA, RAQDPS, SILAM) values, for flags.sources
    lead_parts = {}
    rdaqa_lead_match = None
    if len(hour_array_grib):
        lead_in_times = (
            np.asarray(hour_array_grib, dtype=float)[0]
            - np.arange(AQ_LEAD_IN_HOURS, 0, -1) * 3600.0
        )
        raqdps_lead_match = (
            _match_hours(dataOut_raqdps, lead_in_times)
            if raqdps_match is not None
            else None
        )
        rdaqa_lead_match = (
            _match_hours(dataOut_rdaqa, lead_in_times)
            if rdaqa_match is not None
            else None
        )
        silam_lead_match = (
            _match_hours(dataOut_silam, lead_in_times)
            if silam_match is not None
            else None
        )
        for pollutant in ("pm25", "pm10", "o3", "no2", "so2", "co"):
            # RDAQA and RAQDPS have no CO; SILAM only
            rdaqa_values = (
                _extract(dataOut_rdaqa, rdaqa_lead_match, RDAQA[pollutant])
                if pollutant != "co"
                else None
            )
            raqdps_values = (
                _extract(dataOut_raqdps, raqdps_lead_match, RAQDPS[pollutant])
                if pollutant != "co"
                else None
            )
            silam_values = _extract(dataOut_silam, silam_lead_match, SILAM[pollutant])
            rdaqa_lead[pollutant] = rdaqa_values
            lead_parts[pollutant] = (rdaqa_values, raqdps_values, silam_values)
            if rdaqa_values is None and raqdps_values is None and silam_values is None:
                lead_in[pollutant] = np.full(AQ_LEAD_IN_HOURS, np.nan)
            else:
                lead_in[pollutant] = _prefer(
                    _rdaqa_then_raqdps(rdaqa_values, raqdps_values), silam_values
                )

    aq_inputs = {
        "lead_in": lead_in,
        "pm25": _prefer(_rdaqa_then_raqdps(rdaqa_pm25, raqdps_pm25), silam_pm25),
        "pm10": _prefer(_rdaqa_then_raqdps(rdaqa_pm10, raqdps_pm10), silam_pm10),
        "o3": _prefer(_rdaqa_then_raqdps(rdaqa_o3, raqdps_o3), silam_o3),
        "no2": _prefer(_rdaqa_then_raqdps(rdaqa_no2, raqdps_no2), silam_no2),
        "so2": _prefer(_rdaqa_then_raqdps(rdaqa_so2, raqdps_so2), silam_so2),
        "co": _prefer(None, silam_co),  # RDAQA and RAQDPS have no CO; SILAM only
        "smoke_frp": smoke_frp_m3,
    }

    def _rdaqa_times(match, rdaqa_values, length):
        """The RDAQA analysis time behind each row, NaN where it gave no pollutant."""
        times = np.full(length, np.nan)
        if match is None:
            return times
        best, matched = match
        supplied = np.zeros(length, dtype=bool)
        for values in rdaqa_values:
            if values is not None:
                supplied |= np.isfinite(values)
        used = matched & supplied
        times[used] = dataOut_rdaqa[best[used], 0]
        return times

    # The analysis times behind the lead-in and the grid hours, so currently can
    # take the newest recent analysis, including one from before local midnight
    rdaqa_grid_times = _rdaqa_times(
        rdaqa_match,
        (rdaqa_pm25, rdaqa_pm10, rdaqa_o3, rdaqa_no2, rdaqa_so2),
        num_hours,
    )
    aq_inputs["rdaqa_times"] = np.concatenate(
        (
            _rdaqa_times(
                rdaqa_lead_match,
                tuple(rdaqa_lead.get(p) for p in ("pm25", "pm10", "o3", "no2", "so2")),
                AQ_LEAD_IN_HOURS,
            ),
            rdaqa_grid_times,
        )
    )

    if with_hour_sources:

        def _source_hours(parts, silam_co_values, length):
            """Per hour, whether each model supplied any returned concentration:
            RDAQA wherever it has a pollutant, RAQDPS where it fills one RDAQA
            lacks, SILAM where it fills one both lack, or gives CO."""
            no_hours = np.zeros(length, dtype=bool)
            rdaqa_hours = no_hours.copy()
            raqdps_hours = no_hours.copy()
            silam_hours = (
                np.isfinite(silam_co_values)
                if silam_co_values is not None
                else no_hours.copy()
            )
            for rdaqa_values, raqdps_values, silam_values in parts:
                rdaqa_has = (
                    no_hours if rdaqa_values is None else np.isfinite(rdaqa_values)
                )
                raqdps_has = (
                    no_hours if raqdps_values is None else np.isfinite(raqdps_values)
                ) & ~rdaqa_has
                rdaqa_hours |= rdaqa_has
                raqdps_hours |= raqdps_has
                if silam_values is not None:
                    silam_hours |= np.isfinite(silam_values) & ~rdaqa_has & ~raqdps_has
            return {"rdaqa": rdaqa_hours, "raqdps": raqdps_hours, "silam": silam_hours}

        aq_inputs["hour_sources"] = _source_hours(
            (
                (rdaqa_pm25, raqdps_pm25, silam_pm25),
                (rdaqa_pm10, raqdps_pm10, silam_pm10),
                (rdaqa_o3, raqdps_o3, silam_o3),
                (rdaqa_no2, raqdps_no2, silam_no2),
                (rdaqa_so2, raqdps_so2, silam_so2),
            ),
            silam_co,
            num_hours,
        )
        # The same for the lead-in, where currently can take the previous
        # evening's RDAQA analysis just after local midnight
        if lead_parts:
            aq_inputs["lead_hour_sources"] = _source_hours(
                tuple(lead_parts[p] for p in ("pm25", "pm10", "o3", "no2", "so2")),
                lead_parts["co"][2],
                AQ_LEAD_IN_HOURS,
            )

    return aq_inputs
