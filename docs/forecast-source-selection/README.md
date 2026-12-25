# Forecast Source Selection

This document describes the forecast-source selection implemented by the API. It
is intended as a companion or replacement section for the public
`Forecast Element Sources` documentation.

The API does not select one model for an entire response. It selects the first
valid source for each forecast element and timestamp. A response can therefore
combine models: for example, HRDPS temperature, REPS precipitation probability,
and NBM precipitation intensity can all appear in the same Canadian forecast.

## Selection model

Source selection follows this process:

1. Read sources that have not been excluded, cover the requested location, and
   pass their freshness checks.
2. Interpolate their data to the API's minute or hourly time grid.
3. Build an ordered, element-specific list of compatible sources.
4. Select the first non-missing value at each timestamp.

In version 2 responses, `flags.sources` and `flags.sourceTimes` list the
models that supplied at least one returned value: each selection records the
model it took (per hour for the hourly elements), and a model counts when its
values reach a returned block. The hourly block counts its returned hours
(48, or 168 with `extend=hourly`); the daily and day/night blocks count every
hour, since each feeds a day's aggregate, plus the ensembles whose member share
became a day's precipitation probability; `currently` counts its own
selections and the minutely ones (its precipitation is the first minute's).
ETOPO1 is always listed, for the elevation. Under `include=aimodels` the AI
model and the conventional model it is merged into are each listed only for
the hours they supplied. `flags.sourceIDX` still describes every model read,
and version 1 responses keep listing every available model. The flags are not
a per-element record of the model that produced each value.

Version 2 forecast responses also carry `flags.nextUpdate`: when the data
behind the response should next refresh, as an integer unix timestamp (UTC
seconds). It is the earliest expected publish of a new run among the sources in
`flags.sources`, from each source's run time (`flags.sourceTimes`) plus its
cycle interval and usual publish delay (`PUBLISH_SCHEDULE_HOURS` in
`API/constants/shared_const.py`, taken from the ingest schedules). A source
whose next run is overdue rolls forward to its following scheduled publish, so
the value is never in the past. The rapid-update sources count too, so where
RTMA-RU, HRRR or RRFS sub-hourly, or LibreWXR are used it is often minutes
away. It is an estimate: an upstream delay can make a run later. It is omitted
for time machine requests and when no used source has a schedule (for example
ETOPO1 and ERA5 only), and in version 1.

Daily and day/night values aggregate the selected hourly values. They do not
perform a separate model-selection pass.

## Regions

The API uses three source-priority regions:

| Region | Definition |
| --- | --- |
| Canada | Inside Canada, including its waters: the point's time zone is one of Canada's (`CANADA_TIMEZONES` in `API/utils/geo.py`), so the choice follows the border. Open water takes the country of the nearest city. |
| North America outside Canada | North American coverage outside that box. |
| Global / standard | All other locations. |

Models without coverage at the requested point are omitted before priorities are
evaluated. NBM, HRRR, RTMA-RU, and HRRR SubH consequently do not become global
fallbacks merely because they appear in a generic ordering.

## Excluding sources and enabling AI models

The `exclude` parameter can remove either the entire CMC group or individual
CMC models:

```text
exclude=cmc
exclude=cmcmodels
exclude=hrdps,gdps,geps,reps
```

`include=aimodels` is an explicit priority mode. When it is present:

- CMC sources (HRDPS, GDPS, GEPS, and REPS) are excluded before their grids are
  read.
- AI output is preferred for every supported element, including `currently`,
  `minutely`, `hourly`, `daily`, and day/night output.
- In North America, AIGFS and AIGEFS are represented through the GFS and GEFS
  data schemas respectively.
- Outside North America, ECMWF AIFS is represented through the ECMWF IFS data
  schema.
- Conventional model values fill only missing or unsupported AI values.

This means AI precedence does not require each API field to have a separately
named AI source. The AI data is merged into its compatible conventional schema,
then selected first.

## Enabling RRFS

`include=rrfs` is a second explicit priority mode for NOAA's Rapid Refresh
Forecast System (RRFS), the planned HRRR replacement. Without it RRFS is never
read. When it is present:

- RRFS is read wherever it covers the request: the 3 km CONUS stores (the HRRR
  grid, 0-83 h, plus 15-minute output to 5 h) inside the HRRR domain, and the
  13 km North American stores (0-83 h, no sub-hourly output) elsewhere in
  their domain.
- RRFS leads every element it supplies, in every region and also ahead of
  `include=aimodels` output: `currently`, `minutely`, `hourly`, `daily`, and
  day/night. In `currently`, RRFS sub-hourly (or, without it, hourly RRFS
  interpolated to the minute) comes first, then hourly RRFS.
- The LibreWXR radar composite still replaces minutely intensity wherever it
  has coverage, because it is an observation rather than a model.
- RRFS provides no precipitation probability or error, so those keep their
  usual sources.
- `flags.sources` lists `rrfs_0-18` / `rrfs_18-83` (CONUS) or `rrfs_na_0-18` /
  `rrfs_na_18-83` (North America), and `rrfssubh`. The two hourly stores are
  merged, so both are listed whenever hourly RRFS supplied a value.

Time Machine requests never read RRFS, which keeps no history.

## Conventional hourly priority

For most hourly weather elements, source stacks begin with the following
regional order. The element's supported-source set filters this order; for
example, REPS and GEPS are skipped for temperature because they provide
ensemble-precipitation fields rather than temperature fields.

| Region | Priority |
| --- | --- |
| Canada | HRDPS → REPS → GDPS → GEPS → NBM → HRRR → ECMWF IFS → ERA5 → GFS → GEFS → DWD MOSMIX → CFS |
| North America outside Canada | NBM → HRRR → ECMWF IFS → ERA5 → GFS → GEFS → GDPS → GEPS → DWD MOSMIX → HRDPS → REPS → CFS |
| Global / standard | NBM → HRRR → DWD MOSMIX → ECMWF IFS → ERA5 → GFS → GEFS → GDPS → GEPS → HRDPS → REPS → CFS |

ERA5 is read only for Time Machine requests (and requests more than ten days
old). There it leads GFS, and GFS's history fills the hours ERA5 does not have
yet, so ERA5's place in these orders does not affect forecasts.

Time Machine requests on the URMA grid (the contiguous US and nearby Canada and
Mexico) put analyses ahead of these orders for recent hours, per hour and per field:

- Temperature, dew point, humidity, wind, gust, cloud cover, visibility and station
  pressure come from URMA (last 10 days, about 7 hours behind), then the hourly RTMA
  (last 48 hours, 1 to 2 hours behind), then the usual order. Feels-like is computed
  from them.
- Precipitation amounts come from the hourly RTMA for the 48 hours it covers, then the
  usual order where it has none (its precipitation grid stops near 52 N). RTMA has no
  precipitation type; see below. The probability is unchanged.

`exclude=urma` and `exclude=rtma` switch each off; `exclude=rtma_ru` is the separate
15-minute RTMA-RU. Forecast requests read neither URMA nor the hourly RTMA.

#### Precipitation type of RTMA hours

RTMA analyses how much fell, not what. An hour with RTMA precipitation is typed in this
order (`prepare_data_inputs` in `API/data_inputs.py`):

1. **Too warm for anything frozen:** rain, whatever GFS says. Too warm is an analysed 2 m
   wet bulb of 1 C or more (`WET_BULB_RAIN_SNOW_THRESHOLD_C`), from URMA's or RTMA's
   temperature and dew point.
2. **Otherwise GFS's type**, if it has one: rain, snow, sleet or freezing rain.
3. **Otherwise snow.** GFS is dry there, missing, or excluded, and it is cold enough.

Without an analysed temperature or dew point, step 1 is skipped, and an hour GFS has no
type for is rain or snow by the wet bulb of whichever source gave its temperature and dew
point (`API/hourly/block.py`). As for every source, rain at or below -1 C is then reported
as freezing rain.

GFS is used because it keeps past hours for all of RTMA's window; NBM and GEFS do not.
Checked against 26,790 reports of rain, snow or ice from weather stations on 28 days from
November 2025 to April 2026, every second hour:

| Type from | All | Rain | Snow | Freezing rain | Sleet |
|---|---|---|---|---|---|
| **This rule** | 94.8% | 95.1% | 95.9% | 43% | 13% |
| GFS, wet bulb only where GFS has no type | 93.3% | 92.5% | 96.1% | 43% | 13% |
| Wet bulb only | 93.4% | 91.5% | 99.2% | 0% | 0% |
| This rule with NBM's type instead of GFS's | 90.6% | 96.3% | 83.1% | 34% | 0% |

- **Freezing rain is the weak spot,** because it depends on warm air aloft. More than half of
  it is missed, and when the rule says freezing rain it is right about a third of the time
  (113 of 352; most of the rest was rain or snow). There were 263 reports of it, and only 23
  of sleet, so treat those columns as a rough guide.
- **How it was scored:** GFS's type is from its 1 to 6 hour forecast, as in the store, and the
  wet bulb from RTMA at the station's own grid cell, where the analysis is at its best. The
  121 reports of mixed types count as right if the type is one of them; the columns by type
  leave them out.
- GFS has no precipitation in about a quarter of the hours RTMA does, so step 3 and the
  wet bulb matter.
- GEFS scored 95.3% against GFS's 94.8% on a smaller sample (00, 06, 12 and 18 UTC), but
  the stores keep none of its past hours.

When `include=aimodels` is enabled, the CMC sources are excluded and the order
changes so the AI-backed schemas come first. Canada uses the North America
order in this mode.

| Region | Priority with `include=aimodels` |
| --- | --- |
| North America (including Canada) | GEFS (AIGEFS) → GFS (AIGFS) → ECMWF IFS → NBM → HRRR → DWD MOSMIX → ERA5 → CFS |
| Global / standard | ECMWF IFS (AIFS) → DWD MOSMIX → GFS → GEFS → NBM → HRRR → ERA5 → CFS |

In North America, AIGEFS leads ensemble precipitation fields and AIGFS leads
deterministic GFS-compatible fields. Globally, ECMWF AIFS leads
ECMWF-compatible fields.

## Currently

Current conditions use a dedicated source selector. For most surface elements,
it applies the regional order below and skips sources that do not supply the
requested field.

| Region | Priority for compatible surface elements |
| --- | --- |
| Canada | RTMA-RU → HRRR SubH → HRDPS → GDPS → NBM → HRRR → ECMWF IFS → ERA5 → GFS → DWD MOSMIX → CFS |
| North America outside Canada | RTMA-RU → HRRR SubH → NBM → HRRR → ECMWF IFS → ERA5 → GFS → GDPS → DWD MOSMIX → HRDPS → CFS |
| Global / standard | RTMA-RU → HRRR SubH → NBM → HRRR → DWD MOSMIX → ECMWF IFS → ERA5 → GFS → GDPS → HRDPS → CFS |

With AI models enabled, the CMC sources are excluded and the AI-backed schemas
lead. In North America (including Canada) ECMWF IFS then comes second, ahead of
RTMA-RU:

| Region | Priority with `include=aimodels` |
| --- | --- |
| North America (including Canada) | GFS (AIGFS) → ECMWF IFS → RTMA-RU → HRRR SubH → NBM → HRRR → DWD MOSMIX → ERA5 → CFS |
| Global / standard | ECMWF IFS (AIFS) → RTMA-RU → HRRR SubH → NBM → HRRR → DWD MOSMIX → GFS → ERA5 → CFS |

Current precipitation fields (`precipIntensity`, `precipProbability`,
`precipIntensityError`, `precipType` and the rain, snow and ice intensities)
are copied from the first minute of the minutely block and therefore use the
minutely rules below, except on a future day, where they are the hourly item of
the requested hour (see Future days and CFS).

In version 2, a satellite lightning strike within 15 km of a point with current
precipitation makes the `currently` summary and icon a thunderstorm, whatever
the models' stability indices say. `currently.lightningCount` (version 2) is the
number of those recent strikes within 15 km, and is missing outside satellite
coverage.

Some current elements have intentionally narrower source sets:

| Element | Source logic |
| --- | --- |
| UV index | Canada: HRDPS → GDPS → GFS-compatible source → CFS (estimated). Elsewhere: GFS-compatible source → GDPS → HRDPS → CFS (estimated). In Time Machine, ERA5 comes just before the GFS-compatible source. |
| Ozone | Canada: GDPS → GFS-compatible source. Elsewhere: GFS-compatible source → GDPS. In Time Machine, ERA5 comes just before the GFS-compatible source. |
| Visibility | The `currently` order filtered to RTMA-RU, HRRR SubH, NBM, HRRR, DWD MOSMIX, GFS-compatible source and CFS (estimated) |
| Nearest storm | LibreWXR satellite lightning (nearest strike in the last 15 min of each satellite's data, within 300 km) → GFS-compatible source, floored at 300 km where satellites see no strike that close |
| Smoke | HRRR → SILAM |
| Feels-like temperature | NBM → GFS-compatible source → CFS (computed from its temperature, humidity, wind and solar radiation) |

## Minutely

Minutely output contains precipitation intensity, probability, error, and type.
It is the most specialized selector in the API.

### AI mode

When `include=aimodels` is set, AI models are preferred for every minutely
element they support:

| Region | Intensity and type | Probability and error |
| --- | --- | --- |
| North America | AIGEFS → AIGFS → conventional fallback | AIGEFS → ECMWF IFS → NBM → conventional fallback |
| Global / standard | ECMWF AIFS → conventional fallback | ECMWF AIFS → conventional fallback |

This precedence is deliberate: AI mode overrides HRRR SubH and NBM for
minutely intensity and type as well as probability and error. CMC sources are
not eligible in AI mode.

### Conventional mode in Canada

| Element | Priority |
| --- | --- |
| Precipitation intensity | HRRR SubH → NBM → DWD MOSMIX → ECMWF IFS → GEFS → GFS → GDPS → GEPS → ERA5 |
| Precipitation type | HRRR SubH → NBM → ECMWF IFS → GFS → DWD MOSMIX → GEFS → GDPS → GEPS → ERA5 |
| Precipitation probability | REPS → GEPS → NBM → ECMWF IFS → GEFS → ERA5 |
| Precipitation intensity error | REPS → ECMWF IFS → GEFS → GEPS |

The HRRR SubH priority applies whenever its data is available and AI mode is not
enabled. NBM is the next conventional intensity/type source. REPS is the
primary Canadian probability and error source; HRDPS and GDPS do not provide a
precipitation-probability field.

### Conventional mode outside Canada

| Element | North America | Global / standard |
| --- | --- | --- |
| Precipitation intensity | HRRR SubH → NBM → DWD MOSMIX → ECMWF IFS → GEFS → GFS → GDPS → GEPS → ERA5 | HRRR SubH → NBM → DWD MOSMIX → ECMWF IFS → GEFS → GFS → GDPS → GEPS → ERA5 |
| Precipitation type | HRRR SubH → NBM → ECMWF IFS → GFS → DWD MOSMIX → GEFS → GDPS → GEPS → ERA5 | HRRR SubH → NBM → DWD MOSMIX → ECMWF IFS → GFS → GEFS → GDPS → GEPS → ERA5 |
| Precipitation probability | NBM → ECMWF IFS → GEFS → GEPS → ERA5 | NBM → ECMWF IFS → GEFS → GEPS → ERA5 |
| Precipitation intensity error | ECMWF IFS → GEFS → GEPS | ECMWF IFS → GEFS → GEPS |

GDPS and GEPS are deliberately late minutely fallbacks outside Canada,
after the GFS/GEFS family. CFS is not a minutely source: it is only read for
future days, which return no minutely block and take `currently`
precipitation from the hourly row instead (see Future days and CFS).

## Hourly, daily, and day/night precipitation

Hourly precipitation uses separate source stacks because intensity,
probability, type, accumulation, and error have different source coverage.
Daily and day/night outputs aggregate these hourly results.

### Daily and day/night precipitation probability

The daily, 6am-to-6am (icon and summary) and day/night probabilities are not
the maximum of the hourly probabilities, which understates rain whose timing
the models disagree on: hourly 10/10/10/0/10/40/10 % can be most ensemble
members wet at some hour. The ensemble ingests (GEFS, GEPS, REPS, ECMWF IFS,
and AIGEFS/AIFS in AI mode) store which members exceed the precipitation
threshold at each hour, and the API reports the share of members with
precipitation at any hour of the window, in the location's local time. For
today only the hours still ahead count, as for the hourly probability.

The ensemble is chosen per window in the precipitation-probability order
above (REPS → GEPS → ECMWF IFS → GEFS in Canada, ECMWF IFS → GEFS elsewhere):
the first ensemble covering every hour of the window, else the one covering
the most hours. Ensembles are never combined, as their member counts differ.
The result is never below the window's highest hourly probability, so where
the hourly probability comes from NBM the daily value is at least NBM's
maximum. Time Machine requests and stores published before the member masks
fall back to the hourly maximum.

### Canada, conventional mode

| Element | Effective priority |
| --- | --- |
| Precipitation intensity | HRDPS → GDPS → NBM → HRRR → ECMWF IFS → GEFS → GFS → DWD MOSMIX → ERA5 → CFS |
| Precipitation probability | REPS → GEPS → NBM → ECMWF IFS → GEFS → ERA5 → CFS |
| Precipitation type | REPS → GEPS → HRDPS → GDPS → NBM → HRRR → ECMWF IFS → GEFS → GFS → DWD MOSMIX → ERA5 → CFS |
| Precipitation accumulation | HRDPS → REPS → GDPS → GEPS → NBM → HRRR → ECMWF IFS → GFS → GEFS → DWD MOSMIX → ERA5 → CFS |
| Precipitation error | ECMWF IFS → GEFS → GEPS → REPS → CFS |

### Outside the Canada, conventional mode

For North America, NBM and HRRR remain ahead of ECMWF IFS, GFS/GEFS, GDPS/GEPS,
and global fallbacks. For global locations, DWD MOSMIX is considered before
ECMWF IFS when a valid station forecast is available. GDPS and GEPS are placed
after GFS/GEFS and before the lower-priority fallback sources they support.
CFS is last in every one of these stacks (see below).

## Element-coverage exceptions

The generic regional stack is not used when only a small set of models provides
an element:

| Element family | Available sources, in its dedicated order |
| --- | --- |
| UV index | Regional stack filtered to HRDPS, GDPS, GFS-compatible source, ERA5 and CFS (estimated): HRDPS → GDPS → GFS in Canada, GFS → GDPS → HRDPS elsewhere |
| Ozone | Regional stack filtered to GDPS, GFS-compatible source and ERA5: GDPS → GFS in Canada, GFS → GDPS elsewhere |
| Visibility | Regional stack filtered to NBM, HRRR, DWD MOSMIX, GFS-compatible source, ERA5 and CFS (estimated) |
| Nearest storm | GFS-compatible source only (`currently` uses LibreWXR satellite lightning first; see Currently) |
| Feels-like temperature | NBM → GFS-compatible source → CFS (computed from its temperature, humidity, wind and solar radiation) |
| CAPE | NBM → HRRR → HRDPS → GDPS → GFS-compatible source → ERA5 |
| Smoke | HRRR, with SILAM used for air-quality detail where applicable |
| Air quality | RDAQA (hours it has analysed, and `currently` when its newest hour is at most 3 h old) → RAQDPS → SILAM; carbon monoxide uses SILAM |

## Future days and CFS

A request for a future `time` (more than an hour ahead) returns that local day
in Time Machine shape: `currently` at the requested time, hourly from local
midnight to the next, one daily point, no minutely or alerts. The day must end
within 218 h of now (`FUTURE_FORECAST_MAX_HOURS`, the 240 h GFS/GEFS stores
allowing a ~22 h old run), or, while the CFS store is loaded and its run is at
most 3 days old (`CFS_MAX_RUN_AGE_HOURS`), within the CFS store's last hour
(about 6 months). A later day is a 400 that states the limit that applied.
`exclude=cfs`, a missing CFS store or a stale one restore the 218 h limit. Time
Machine never reads CFS.

CFS (CFSv2, T126 Gaussian grid, ~0.94°, 00Z run once a day) is read only for a
future day whose last hour is after the GFS store's last hour, and then only
that day's hours, so forecast requests and the days GFS covers read nothing
more. It is last in every hourly, daily and `currently` priority order, for
every element it has, so a day that straddles the end of GFS takes GFS (and
any other model still running) first and CFS for the remaining hours. Like
every source, it is in version 2 `flags.sources` and `flags.sourceTimes` only
when it supplied a returned value, and in `sourceIDX` whenever it was read. Its
`flags.nextUpdate` schedule is the daily 00Z run published near 12:33 UTC.

On a future day `currently`'s precipitation (`precipIntensity`,
`precipProbability`, `precipIntensityError`, `precipType`, and the rain, snow
and ice intensities, with the summary and icon they drive) is the hourly item
of the hour holding the requested time, not the first minute. The minutely
block picks one source per element for its whole 61-minute window, while the
hourly rows fall back source by source per hour, so on the day the
shorter-range models (ECMWF, GFS, GEFS) end the two disagreed; and a future
day returns no minutely block that could explain the difference. Version 2
`flags.sources` then counts the sources of that hourly row's precipitation in
place of the minutely selections. The other `currently` fields are still
interpolated to the requested time.

- **Elements:** temperature, dew point, humidity, sea-level and station
  pressure, wind speed and bearing, cloud cover, solar radiation, precipitation
  intensity and accumulation, probability and intensity error.
- **Precipitation type:** CFS has no categorical type; its hours are typed rain
  or snow by 2 m wet bulb (`WET_BULB_RAIN_SNOW_THRESHOLD_C`), the same split as
  every other untyped hour, minute and radar echo (`wet_bulb_snow_mask`).
- **Ensemble hand-over:** while all four members of the run exist (about 110
  days from the 00Z run; the store's `ensemble_end` attribute) values are the
  4-member mean, probability and error come from the members, and the daily
  probability is the share of the 4 members wet at any hour (so 0, 0.25, 0.5,
  0.75 or 1). After that member 01 runs alone: state variables and intensity
  continue, but hourly and daily `precipProbability` and `precipIntensityError`
  are missing (-999).
- **Estimated:** CFS has no gust, visibility or UV fields, so they are
  estimated: gust from the 10 m wind and a typical gust factor, visibility from
  temperature, humidity, precipitation rate and wind, and UV index from the
  sun's height and cloud cover at a typical ozone.
- **Missing:** ozone, CAPE and the other thunderstorm indices, smoke, and
  nearest storm come back missing (-999) for hours only CFS covers.
- **Feels-like:** CFS has no apparent temperature, so on its hours feels-like
  is computed from its temperature, humidity, wind and solar radiation, as
  `apparentTemperature` is.
- **Minutely:** CFS is not a minutely source; `currently` precipitation
  comes from the hourly rows, as above.

## Fallback behavior

Priority is not a guarantee that one source supplies every time step. If the
preferred source has a missing value, the API falls through to the next source
for that timestamp and element. This also applies to AI models: AI output wins
where it exists, while conventional output fills gaps or fields that the AI
model does not provide.

Time-machine requests use their historical-source path and do not enable the
real-time CMC, NBM, HRRR, or AI precedence described above.
