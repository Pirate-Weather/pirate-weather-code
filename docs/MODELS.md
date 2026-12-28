# Integrating a New Weather Model

To integrate a new weather model into the Pirate Weather code, you'll primarily work with the data ingestion scripts and the main API response logic. This process involves setting up data retrieval, processing the data into a usable format, and then integrating it into the API's forecasting logic.

An important high level note: One of the key goals of this API is to be efficient and provide fast retrievals, which might explain some of the design choices here (ex. combining all the variables within one chunk, using Dask for many things). The goal is for processing to fit within 16 GB of RAM, and to keep response times under 50 ms.  

**Note:** The Pirate Weather codebase has been refactored into a modular structure. The API response generation is now split across multiple modules:

**Core Orchestration:**
- `API/responseLocal.py` - Main orchestration, FastAPI endpoints, and request handling

**Forecast Generation Modules:**
- `API/hourly/block.py` & `API/hourly/builder.py` - Hourly forecast generation and vectorized conversions
- `API/daily/builder.py` - Daily forecast aggregation with min/max/mean calculations
- `API/current/metrics.py` - Current conditions section
- `API/minutely/builder.py` - Minutely precipitation forecasts

**Data Processing:**
- `API/forecast_sources.py` - Model merging and source priority logic
- `API/data_inputs.py` - Data preparation and input organization with priority stacking
- `API/io/store_reader.py` - Opening the stores (tensorstore), swapping in new versions, and point reads
- `API/store_sync.py` - Copies new store versions from S3 to the API's local disk
- `API/request/preprocess.py` - Request validation and parameter parsing
- `API/request/grid_indexing.py` - Grid point calculation for different projections

**Configuration & Constants:**
- `API/constants/forecast_const.py` - Data array indices (DATA_HOURLY, DATA_CURRENT, etc.)
- `API/constants/model_const.py` - Model identifiers
- `API/constants/api_const.py` - Conversion factors, rounding rules, coordinate constants
- `API/constants/clip_const.py` - Value clipping ranges for data validation
- `API/constants/grid_const.py` - Grid parameters for different models

**Utilities:**
- `API/utils/time_indexing.py` - Time array calculations and day/night indexing
- `API/utils/solar.py` - Sunrise/sunset calculations
- `API/utils/geo.py` - Geographic calculations (haversine distance, etc.)
- `API/utils/source_priority.py` - Model priority logic based on location
- `API/api_utils.py` - General utilities (clipping, apparent temperature, etc.)

**Text Generation:**
- `API/PirateText.py` - Hourly/current summary text
- `API/PirateDailyText.py` - Daily summary text
- `API/PirateMinutelyText.py` - Minutely summary text
- `API/PirateWeeklyText.py` - Weekly summary text
- `API/PirateTextHelper.py` - Shared text generation utilities
- `API/legacy/summary.py` - Summary coordination functions

**Important:** The codebase makes extensive use of [NumPy](https://numpy.org/) for efficient array operations. If you're unfamiliar with NumPy, see the [NumPy Guide](NUMPY_GUIDE.md) for common patterns used in Pirate Weather.

Here's a general outline for integrating a new model:


### Phase 1: Data Ingestion

This phase focuses on retrieving the raw model data, processing it, and saving it in a format optimized for the API ([Zarr](https://zarr.readthedocs.io/en/stable/)).

* **Identify Data Source and Retrieval Method**:

  * Determine where the new model's data is hosted (e.g., NOAA NCEP, ECMWF).

  * Choose an appropriate data retrieval library. Existing ingest scripts heavily use [Herbie](https://github.com/blaylockbk/Herbie). If Herbie supports your model, it's the preferred choice, since it makes future maintenance easier.

  * If Herbie isn't suitable, the ingest containers do have internet access, so any download client should work.

* **Create a New Ingestion Script**:

  * Working off existing scripts like `ingest/HRRR_Local_Ingest.py`, create a new Python script (e.g., `ingest/YOUR_MODEL_Local_Ingest.py`). Every model has its own quirks, but HRRR provides a good starting point with a minimum of weirdness.

  * This script should, while staying within 16 GB of RAM:
 
    * Define the model name and relevant parameters (e.g., `model_name`, `product`, `model_type`).
  
    * Use `Herbie` (or your chosen method) to download GRIB2 (or other format) files for specific forecast hours and variables.
  
    * Select the necessary meteorological variables (e.g., temperature, precipitation, wind components) and map them to consistent internal names. Refer to `API/constants/forecast_const.py` to see which variables are used in the API response. It isn't necessary for a model to cover everything, but ideally it should have enough to be consistent for a forecast.
 
    * Process the GRIB2 data using tools like `cfgrib` (often used implicitly by `xarray` with GRIB engines) or `wgrib2` for specific operations if needed. CFGRIB is preferred, but most of the models use `wgrib2` at the moment since it is so efficient. The key processing steps are:
    
		1.  Merge all the time step files into a single NetCDF or Zarr file ([Example](https://github.com/Pirate-Weather/pirate-weather-code/blob/aeef857c7c6133ccef2f439efe5c718c75813caf/API/HRRR_Local_Ingest.py#L191)) 
		2.  Ensure that winds are earth centred ([Example](https://github.com/Pirate-Weather/pirate-weather-code/blob/aeef857c7c6133ccef2f439efe5c718c75813caf/API/HRRR_Local_Ingest.py#L215)) 
		3.  De-accumulate any variables that need it, notably precipitation ([Example](https://github.com/Pirate-Weather/pirate-weather-code/blob/aeef857c7c6133ccef2f439efe5c718c75813caf/API/HRRR_Local_Ingest.py#L262)). Notably, the API uses trailing precipitation accumulations, so precipitation between 0H and 1H is saved in the 1H slot. This might change someday, but will be on the response side, not the ingest.
		4.  De-average any variables that need it (such as UV) ([Example](https://github.com/Pirate-Weather/pirate-weather-code/blob/aeef857c7c6133ccef2f439efe5c718c75813caf/API/GFS_Local_Ingest.py#L417)) 
		5.  Save the Zarr archives locally in the `/mnt/nvme/` directory, which is typically mounted from a Docker volume. The `save_path` and `save_type` environment variables control this, compressed and chunked along the time dimension ([Example](https://github.com/Pirate-Weather/pirate-weather-code/blob/aeef857c7c6133ccef2f439efe5c718c75813caf/API/HRRR_Local_Ingest.py#L282)) 

    * Most model stores hold forecast hours only, starting at the first forecast lead. Short-term history ("observed" hours before the run) is only kept for GFS, ECMWF, REPS, URMA, RTMA and FMI SILAM; the API places every store by valid time and fills hours a model doesn't cover from the next source in priority order. A new model should normally be forecast-only and listed in `FIRST_FORECAST_LEAD_HOURS` (`API/constants/shared_const.py`).

    * Merge variables together along an axis to create a 4D array (parameter, time, Y, X) without a time variable, and write it with `write_final_zarr` (`API/ingest_utils.py`): all variables and all times share one small inner chunk (`FINAL_CHUNK_SIZES`), chunks are grouped into shards (`FINAL_SHARD_SIZES`, under ~150 MB uncompressed), and the valid times go in the array's `time` attribute. The API reader rebuilds them as column 0, so `zarr_vars[i]` is column `i + 1` of the model's index map. This step might have to be done in Dask to reduce memory requirements.
   
    * Publish with `publish_ingest_run`, which uploads a new version (`<MODEL>/<stamp>.zarr`) and then moves the `<MODEL>.current.json` pointer.

* **Update Docker Configuration**:

  * If your ingestion script requires new Python libraries, add them to `Docker/requirements-ingest.txt`
 
  * Ensure your Docker Compose setup (`docker-compose_oph`) includes the necessary volume mounts for the new model's data, similar to how existing models are handled.

### Phase 2: API Integration

This phase involves modifying the API's core logic to load the new model's data and incorporate its forecasts into the API responses.

* **Add Model Constant**:

  * In `API/constants/model_const.py`, add a constant identifier for your new model following the existing pattern.
  
  * **Example**:
    ```python
    # In API/constants/model_const.py
    YOUR_MODEL = "your_model_name"
    ```

* **Open the New Store**:

  * Add `YOUR_MODEL_Zarr` to the `ZarrStores` dataclass and `("YOUR_MODEL_Zarr", "YOUR_MODEL")` to `FORECAST_STORES` in `API/io/store_reader.py`. Every API worker then opens it with tensorstore at startup and swaps in new versions as `API/store_sync.py` copies them; the sync picks up the same list.

  * Pass `stores.YOUR_MODEL_Zarr` into `ZarrSources` in `API/responseLocal.py` and read it with `weather.zarr_read` in `API/request/grid_indexing.py`.

* **Integrate into `PW_Forecast` Endpoint**:

  * **Request Preprocessing**: In `API/request/preprocess.py`, the `prepare_initial_request()` function handles initial request validation and parameter parsing. No changes are typically needed here unless your model requires special request handling.

  * **Grid Indexing**: In `API/request/grid_indexing.py`, the `calculate_grid_indexing()` function determines which grid points to read from each model and returns a `GridIndexingResult` object containing the necessary indices.
  
    * If your model uses a different grid than existing ones (e.g., a new projection or resolution), you may need to:
      1. Add grid constants to `API/constants/grid_const.py`
      2. Add a new grid matching function in `API/request/grid_indexing.py` (similar to `lambertGridMatch` for Lambert Conformal grids)
      3. Update the `ZarrSources` dataclass to include your model
    
    * The grid matching should be fast and not rely on reading the entire grid file. Pre-compute coordinate lookups if needed.

  * **Zarr Data Reading**: In `API/responseLocal.py`, within the `PW_Forecast()` function:
    
    * Add your model to the `ZarrSources` object instantiation, which groups all zarr stores for grid indexing
    * The actual zarr data is read asynchronously after grid indices are calculated
    
    * **Example**:
      ```python
      # In PW_Forecast function
      zarr_sources = ZarrSources(
          gfs=GFS_Zarr if not readGFS else None,
          hrrr=HRRR_Zarr if not readHRRR else None,
          # ... other models ...
          your_model=YOUR_MODEL_Zarr if not readYOUR_MODEL else None,
      )
      
      # Grid indexing determines what to read
      grid_result = calculate_grid_indexing(...)
      
      # Data is then read using the calculated indices
      ```

  * **Source List and Metadata**: Update the source list logic in `API/forecast_sources.py`:
    
    * Add your model to `build_source_metadata()` to track which models are available and their forecast times
    * This function returns a `SourceMetadata` object with source lists, times, and indices

  * **Data Merging and Interpolation**: This is a critical step.

    * **Determine Model Hierarchy**: Decide where your model fits in the priority hierarchy:
      * Short-term high-resolution (like HRRR): 0-18 hours
      * Medium-term regional (like NBM): 18-240 hours  
      * Global long-term (like GFS/GEFS): beyond 240 hours
      * Specialty models (like DWD MOSMIX for Europe, ECMWF for global high-quality)

    * **Update Model Merging**: In `API/forecast_sources.py`, the `merge_hourly_models()` function handles combining multiple model sources with priority logic:
      
      ```python
      # In merge_hourly_models() function
      # Add your model to the appropriate priority tier
      # This is a simplified example - actual implementation uses
      # priority stacking in data_inputs.py with multiple models

      # Example for a high-resolution short-term model:
      if "your_model" in source_list:
          # Temperature merge example using priority fallback
          # Priority order: HRRR -> Your Model -> GFS
          merged_temp = np.choose(
              np.argmin(
                  [np.isnan(hrrr_temp), np.isnan(your_model_temp), np.isnan(gfs_temp)], axis=0
              ),
              [hrrr_temp, your_model_temp, gfs_temp],
          )
      ```
      
      **Note**: The actual merging is more complex and handled through the `_stack_with_priority()` function in `API/data_inputs.py`, which considers geographic location and model availability to determine the optimal source hierarchy.

    * **Update Data Inputs**: In `API/data_inputs.py`, the `prepare_data_inputs()` function organizes raw model data into structured inputs for the forecast builders:
      
      ```python
      # In prepare_data_inputs() function
      # Model constants (GFS, HRRR, etc.) are defined in API/constants/model_const.py
      temperature_inputs = {
          "gfs": gfs_merged[:, GFS["temp"]] if "gfs" in source_list else None,
          "hrrr": hrrr_merged[:, HRRR["temp"]] if "hrrr" in source_list else None,
          "your_model": your_model_merged[:, YOUR_MODEL["temp"]]
          if "your_model" in source_list
          else None,
          # ... other models
      }
      ```
      
      **Note**: Add your model's variable indices to `API/constants/model_const.py` following the existing pattern (e.g., `YOUR_MODEL = {"temp": 1, "dew": 2, ...}`)
    
    * **Variable Mapping**: Map your model's raw variable names to the standardized names used in `DATA_HOURLY`, `DATA_CURRENT`, etc. (defined in `API/constants/forecast_const.py`)

    * **Unit Conversions**: Apply necessary unit conversions. Conversion factors are defined in `API/constants/api_const.py` (e.g., `CONVERSION_FACTORS`)

    * **Clipping and Validation**: Use utility functions from `API/api_utils.py` for data validation:
      * `clipLog()` - Log and clip values to valid ranges
      * Clipping constants are in `API/constants/clip_const.py`

  * **Summary and Icon Generation**: If your model provides unique insights relevant to the `summary` and `icon` fields, integrate its data into the text generation functions:
    
    * `API/PirateText.py` - `calculate_text()` for hourly/current summaries
    * `API/PirateMinutelyText.py` - `calculate_minutely_text()` for minutely summaries
    * `API/PirateDailyText.py` - `calculate_day_text()` for daily summaries
    * `API/PirateWeeklyText.py` - `calculate_weekly_text()` for weekly summaries
    * `API/PirateTextHelper.py` - Helper functions for text generation

* **Testing**:

  * Add new tests in the `tests/` directory to verify that your model's data is correctly ingested, loaded, and contributes accurately to the API responses.
  
  * Existing test files that can serve as templates:
    * `tests/api/test_s3_live.py` - Integration tests with live data
    * `tests/api/test_compare_production.py` - Production comparison tests
  
  * Run linting and formatting:
    ```bash
    scripts/lint
    scripts/format
    ```
  
  * Run the test suite:
    ```bash
    pytest
    ```

This overview provides a roadmap for integrating a new model. Be prepared for iterative testing and debugging, as weather data processing can be complex due to varying grids, units, and data formats.
---

## Air Quality Models

### RAQDPS (Regional Air Quality Deterministic Prediction System)

**Coverage**: Canada and contiguous United States (regional, ~10 km resolution).

**Variables provided** (in native zarr output order):

| Index | Variable | Unit |
|-------|----------|------|
| 0 | time (Unix epoch) | s |
| 1 | PM2.5 | µg/m³ |
| 2 | PM10 | µg/m³ |
| 3 | NO2 | ppb |
| 4 | O3 | ppb |
| 5 | SO2 | ppb |

**Grid**: Rotated lat-lon 2-D grid. Nearest-neighbour lookup uses `RAQDPS.lat_lon.pickle` (keys: `latitude`, `longitude`, both 2-D arrays; optional `shape`).

**Exclude flag**: `exclude=raqdps`

**Priority**: Preferred over SILAM when available for the requested location. For past hours that RDAQA has analysed, RDAQA is used instead.

---

### RDAQA (Regional Deterministic Air Quality Analysis)

**Coverage**: The RAQDPS domain (Canada and contiguous United States), on the RAQDPS grid. Past hours only: the store holds the latest 48 hourly analyses.

**What it is**: ECCC's hourly objective analysis of surface pollutants, which adjusts RAQDPS towards hourly observations from AirNow and the Canadian monitoring networks (no satellite or low-cost sensor data). Pirate Weather ingests the preliminary analysis, posted about 40 minutes after each hour. Close to a monitor it follows the monitor; between monitors it falls back towards RAQDPS.

**Variables provided**: The same as RAQDPS, in the same order and units (PM2.5, PM10, NO2, O3, SO2). An hour the Datamart did not post is stored as missing and filled by RAQDPS or SILAM.

**Grid**: The RAQDPS grid, located with `RAQDPS.lat_lon.pickle`. The value is read from the nearest cell (RAQDPS and SILAM take the maximum of a 3 x 3 square).

**Exclude flag**: `exclude=rdaqa`

**Priority**: Preferred over RAQDPS and SILAM for the hours it covers: the past hours of the hourly block, the hours before local midnight that the AQI averages look back on, and `currently`, which reports the newest analysis hour when it is at most 3 hours old (otherwise the forecast around the current time, as before).

---

### SILAM (System for Integrated modeLling of Atmospheric coMposition)

**Coverage**: Global.

**Variables provided** (in native zarr output order):

| Index | Variable | Unit |
|-------|----------|------|
| 0 | time (Unix epoch) | s |
| 1 | PM2.5 (`cnc_PM2_5`) | µg/m³ |
| 2 | PM10 (`cnc_PM10`) | µg/m³ |
| 3 | PM_FRP_column | – |
| 4 | BLH | m |
| 5 | O3 (`cnc_O3`) | ppb |
| 6 | NO2 (`cnc_NO2`) | ppb |
| 7 | SO2 (`cnc_SO2`) | ppb |
| 8 | CO (`cnc_CO`) | ppb |

**Grid**: Regular lat/lon 1-D grid. Nearest-neighbour lookup uses `SILAM.lat_lon.pickle` (keys: `latitude`, `longitude`, both 1-D arrays).

**Exclude flag**: `exclude=silam`

**Priority**: Global fallback when RDAQA and RAQDPS do not cover the location or hour.

**Note**: SILAM is the only source for CO (`coConcentration`). RAQDPS and RDAQA do not publish CO.

---

### AQI Calculation

Air quality index values are computed at response time from pollutant concentrations. The index system depends on the `units` query parameter:

| `units` value | AQI system |
|---------------|-----------|
| `us` (default) | US EPA AQI (0–500+ scale) |
| `ca` | Canadian AQHI (1–10+ scale, uses PM2.5 / O3 / NO2) |
| `uk` or `si` | EU CAQI (0–100+ scale) |

Gas concentrations stored internally in **ppb** are converted to µg/m³ before applying EPA / CAQI breakpoints.

---

### Request Parameters

| Parameter | Description |
|-----------|-------------|
| `exclude=rdaqa` | Skip RDAQA; past hours and `currently` come from RAQDPS (SILAM as fallback) |
| `exclude=raqdps` | Skip RAQDPS; SILAM will be used as fallback (RDAQA still gives the past hours) |
| `exclude=silam` | Skip SILAM |
| `exclude=rdaqa,raqdps,silam` | Exclude all AQ models; no AQ fields in response |
| `include=airqualitydetails` | Add per-pollutant concentration fields (PM2.5, PM10, O3, NO2, SO2, CO) to the response |

> **Behaviour change (RDAQA):** before RDAQA was added, `exclude=raqdps,silam` removed every air-quality field. It now still returns RDAQA's values for past hours and `currently`. Add `rdaqa` (`exclude=rdaqa,raqdps,silam`) to remove them all.
