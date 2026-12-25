# Ingest scripts

How the scheduled ingests work and where their time and memory go. It is written for
someone about to optimize them. Also read:

- [`AGENTS.md`](../AGENTS.md): the rules for this repository. "Store layout contract" and
  "Performance lessons from the end-to-end runs" matter most here.
- [`TODO.md`](../TODO.md), "Done": what was already tried, with measurements.
- [`Notes/STORAGE_AND_READ_BENCHMARKS.md`](../Notes/STORAGE_AND_READ_BENCHMARKS.md): why
  the stores look the way they do.
- [`API/README.md`](../API/README.md): the code that reads these stores.

## What must not change

1. **The published data.** A speed or memory change should give a byte-identical final
   store. Where it can't, show which values differ and by how much.
2. **The store layout.** One chunk holds every variable and time step for a small square
   of cells, so the API reads a point in one chunk. Don't trade read speed for ingest speed.
3. **`zarr_vars` order.** `zarr_vars[i]` is column `i + 1` of the model's map in
   `API/constants/model_const.py`.
4. **Publish order.** Store, then the `<MODEL>.current.json` pointer, then
   `<MODEL>.time.pickle`. A failed run must leave the previous one being served.
5. **Failing loudly.** Missing files, wrong valid times or bad GRIB statistics stop the run.

## Where they run

Each script is its own process, started by a Kubernetes CronJob from the image built by
`Docker/pirate-ingest-dockerfile`. `pirate-compose_oph.local.yml` holds the same schedules
for a local stack.

- **Nodes:** OVH `b3-16` (4 vCPU, 16 GB, 13.45 GiB usable), normally two, shared by all the
  jobs. ERA5 daily runs on a `b3-32`. Every job may use up to 4 CPUs, but usually has
  neighbours.
- **What costs money:** nodes, not jobs. Lower peak memory lets jobs pack onto fewer nodes.
  Shorter runs give fresher forecasts.
- **Scratch:** node-local disk, wiped at the start and end of each run.
- **Input:** NOAA files come from AWS, ECMWF's from AWS or Google, Canadian ones from the
  MSC Datamart, and AIGEFS from NOMADS, which is rate-limited. The nodes are in France.
- **Output:** OVH object storage in the same region. A GET takes 100–400 ms, so use many
  requests at once or fewer, larger objects.
- **Checks with nothing new:** a script exits in about 6 seconds when its newest cycle is
  already published. Exclude those runs from timings.
- **Memory limits count page cache.** The limit applies to the container, so files the run
  has just written count too. GEFS was OOM-killed at 11 GiB while its process used 6.

## The common pipeline

`HRRR_Local_Ingest.py` is the clearest example. Most model ingests follow it:

| Step | What happens | Shared code |
|---|---|---|
| 1. Find the run | Newest cycle whose last lead exists; stop if already published | Herbie, `read_published_run_time` |
| 2. Download | GRIB subsets by byte range, with retries and `wgrib2 -stats` validation | `download_and_validate_subset`, `download_fields_concurrently` (Canadian) |
| 3. Convert | wgrib2 to NetCDF (merge, rotate winds), or cfgrib straight to xarray | `run_checked`, `convert_fields_to_netcdf` |
| 4. Correct | De-accumulate, mask, derive fields | the script itself |
| 5. Process zarr | Write in processing tiles (`CHUNK_SIZES`) | dask, `to_zarr` |
| 6. Stack | `(variable, time, y, x)` written to disk as `_stack.zarr` | `mask_invalid_data` |
| 7. Final store | Interpolate to hourly, round, compress, write shards | `interp_time_take_blend`, `write_final_zarr` |
| 8. Publish | Upload a new version, move the pointer, delete old versions | `publish_ingest_run` |

So the data is written to local disk two to four times: NetCDF, process zarr, stack, final
store. Each copy exists because doing the steps in one dask graph used too much memory.
Fewer copies are worth looking for, but measure peak memory.

**History models** (GFS, ECMWF, SILAM, URMA, RTMA, RDAQA) also keep recent hours. Most
archive each earlier run as its own store, then download and merge all of them on every
run.

**URMA rolls its published store forward** instead. Its store is 283 hourly rows, and the
store published an hour earlier already holds 282 of them, rounded. A run downloads that
store, drops its oldest hours and reads only the new ones from the hourly stores
(`reusable_hours`, `write_merged_store`). Rounding a rounded value changes nothing, so the
result is the same store a full merge gives. It merges every hourly store instead when:

- its newest analysis hour is the first of a UTC day that the published store reaches
  (about 07 UTC, as URMA arrives 7 h late), so a wrong value in a published store lasts
  a day at most. The rule compares the previous store's newest hour with this run's, so
  it needs no record of the last rebuild, and a skipped or failed run only moves the
  rebuild to the next run;
- there is no previous store, or it is not what this code would write: other variables,
  precision (`KEEPBITS`), chunks, shards, grid or hours, or more than six hours behind;
- a shard of the previous store is missing or fails to read, or an hour it covers had to
  be archived again by this run.

The log says which path ran and why. A hand-rebuilt hourly store reaches the published
store at the next full merge, not the next run.

Shared code is in `API/ingest_utils.py` (stores, publishing, history, interpolation) and
`API/ingest_grib_utils.py` (downloads, wgrib2).

## Baselines

RBX cluster, 21 to 24 December 2026. Time is the median from the scheduled start, leaving
out checks that found nothing new, so it includes a few seconds of pod start. Peak is the
highest container memory in one-minute samples, page cache included. Shorter spikes are
missed.

| Script | Runs a day | Median time | Peak GiB | Limit GiB | Core-hours a day |
|---|---|---|---|---|---|
| `URMA_Local_Ingest.py` | 24 | 856 s | 6.9 | 11 | 9.1 |
| `NBM_Local_Ingest.py` | 24 | 1,156 s | 7.3 | 10 | 5.1 |
| `DWD_Mosmix_Local_Ingest.py` | 24 | 442 s | 6.2 | 11 | 3.8 |
| `ECMWF_Local_Ingest.py` | 2 | 4,006 s | 10.7 | 13 | 2.5 |
| `GFS_Local_Ingest.py` | 4 | 1,211 s | 8.8 | 11 | 2.3 |
| `GDPS_Local_Ingest.py` | 2 | 1,880 s | 3.9 | 6 | 1.8 |
| `GEFS_Local_Ingest.py` | 4 | 909 s | 2.3 | 14 | 1.7 |
| `RTMA_Local_Ingest.py` | 24 | 219 s | 5.4 | 6 | 1.5 |
| `HRDPS_Local_Ingest.py` | 4 | 624 s | 3.2 | 4 | 1.1 |
| `SubH_Local_Ingest.py` | 24 | 140 s | 0.9 | 3 | 1.0 |
| `HRRR_Local_Ingest.py` | 24 | 112 s | 1.2 | 3 | 0.9 |
| `RRFS_SubH_Local_Ingest.py` | hourly checks | 139 s | 1.9 | 4 | 0.9 |
| `ECMWF_AIFS_Local_Ingest.py` | 4 | 994 s | 8.0 | 10 | 0.8 |
| `RRFS_6H_Local_Ingest.py` | hourly checks | 398 s | 1.9 | 3 | 0.8 |
| `REPS_Local_Ingest.py` | 4 | 398 s | 5.1 | 6 | 0.7 |
| `GEPS_Local_Ingest.py` | 2 | 529 s | 5.3 | 7 | 0.6 |
| `WMO_Alerts_Local.py` | 24 | 105 s | 6.9 | 10 | 0.4 |
| `AIGEFS_Local_Ingest.py` | 4 | 1,368 s | 2.2 | 5 | 0.4 |
| `RRFS_Local_Ingest.py` | hourly checks | 149 s | 1.3 | 3 | 0.4 |
| `HRRR_6H_Local_Ingest.py` | 4 | 154 s | 1.3 | 3 | 0.3 |
| `RRFS_NA_6H_Local_Ingest.py` | hourly checks | 227 s | 1.5 | 6 | 0.3 |
| `AIGFS_Local_Ingest.py` | 4 | 322 s | 1.7 | 3 | 0.2 |
| `NWS_Alerts_Local.py` | 144 | 38 s | 1.7 | 5 | 0.1 |
| `FMI_Silam_Local_Ingest.py` | 1 | 478 s | 2.2 | 7 | 0.1 |
| `CFS_Local_Ingest.py` | 1 | 208 s | 1.8 | 7 | 0.1 |
| `RRFS_NA_Local_Ingest.py` | hourly checks | 115 s | 0.8 | 3 | 0.1 |
| `RTMA-RU_Local_Ingest.py` | 96 | 48 s | 1.3 | 2 | 0.1 |
| `RAQDPS_Local_Ingest.py` | 2 | 728 s | 1.5 | 3 | < 0.1 |
| `RDAQA_Local_Ingest.py` | 24 | under 40 s | 1.3 | 3 | < 0.1 |

- **NWS alerts** is measured after its memory fix (#886), from one run. Before it, the peak
  was 9.8 GiB. **World alerts** is measured before the matching fix (#889).
- **RTMA** isn't read by the API yet. It stays, for the hours before URMA arrives (#883).
- `LibreWXR_Local_Ingest.py` runs inside the radar pipeline container after each nowcast,
  not as a CronJob.

## Where the time goes

Single production runs on 24 December, from their logs. Download speed varies a lot.
The URMA and MOSMIX rows are from before #892 and #891.

| Ingest | Stages |
|---|---|
| **URMA**, 870 s | New hour 19 s, download 283 history stores 55 s, **stack 9 variables 567 s**, write and publish the final store 193 s |
| **NBM**, 1,142 s | **Main download 281 s**, validate 47 s, wgrib2 150 s, variables to zarr 127 s, stack 59 s, **interpolate and write 392 s**, publish 21 s |
| **MOSMIX**, 408 s | Parse 30 s, **gap filling and station matching 191 s**, write 12 variables 13 s, fill short gaps, stack, write and publish 171 s |
| **ECMWF**, 3,096 s | **Ensemble download and validation 854 s, ensemble statistics 636 s**, deterministic download 170 s, convert 350 s, history 125 s, **merge, stack, write and publish 960 s** |
| **ECMWF AIFS**, 977 s | **Ensemble download and validation 646 s**, the rest of the conversion 177 s, stack, write and publish 137 s |
| **GDPS**, 1,477 s | **Download 598 s**, wgrib2 253 s, **process, write and publish 622 s** |
| **GEFS**, 1,004 s | **30 members one after another, about 29 s each** (13 s download, 15 s convert), then about 130 s |
| **RTMA**, 222 s | Download 48 history stores 10 s, **merge, write and publish 192 s** |
| **HRRR**, 131 s | Download 15 s, wgrib2 26 s, **zarr, stack, write and publish 88 s** |

## Leads

Unproven ideas, roughly in order of likely value. Measure before building any of them.

1. **RTMA rebuilds its 48 hours every hour.** URMA no longer does (see "The common
   pipeline"): it rolls the previous published store forward. RTMA could do the same, for
   a smaller gain.
2. **MOSMIX** was about five times slower before #891, which rewrote its gap filling and station
   matching. Profile it again before spending more time there.
3. **ECMWF works in sequence**: download all the ensemble files, then reduce them one lead
   at a time, then the deterministic fields. Reducing leads while others download would
   overlap the two longest stages.
4. **GEFS handles one member at a time**, although downloading waits on the network and
   converting uses the CPU. Its 14 GiB limit is also far above its 2.3 GiB peak.
5. **NBM's final write** is the longest NBM stage. Check how much is interpolation, how much
   rounding and how much compression.
6. **The intermediate copies** (see "The common pipeline") cost every model CPU and disk.
7. **GRIB validation** runs `wgrib2 -stats`, which decodes every field that the conversion
   then decodes again.
8. **`import metpy`** builds a matplotlib font cache at every pod start (seconds, visible in
   the logs as "generated new fontManager"). It adds up in the short, frequent jobs.

## Already settled

- **More CPU:** going from 2 to 4 cores saved 0–15% on MOSMIX, GFS, NBM and ECMWF.
- **Processing tiles must divide final shards** (`CHUNK_SIZES` into `FINAL_SHARD_SIZES`).
  Otherwise tiles stay in memory waiting for their neighbours. A test pins this.
- **Don't default threads to the node's core count.** Peak memory grows with threads.
- **Compression:** Blosc zstd level 3 with byte shuffle beat the alternatives. Level 9 was
  7% smaller and 9 times slower.
- **Time interpolation is one task per block** (`interp_time_take_blend`). An earlier graph
  used up to 13.7 GiB in about a third of processes, depending on Python's hash seed. Repeat
  a memory test under several `PYTHONHASHSEED` values.
- **Uploads** are capped by bytes in flight as well as by count. 256 large shards at once
  timed out.
- **Opening a NetCDF with `chunks={}`** makes each variable one chunk, which held whole
  fields in memory.

## Measuring a change

Set up with `scripts/setup_ingest_test_env`, or use the ingest image. Then run old and new
code on the same cycle, each publishing to its own empty local directory:

```bash
.venvs/ingest-test/bin/activate-pirate-ingest      # opens a shell with everything set
export save_type=Download zarr_store_workers=2
export forecast_process_dir=/scratch/HRRR          # wiped by every run
export forecast_path=/data/bench/old/HRRR          # use .../new/HRRR for the new code
export historic_path=/data/bench/history/HRRR      # history models only
/usr/bin/time -v python ingest/HRRR_Local_Ingest.py
```

Use the `zarr_store_workers` production uses: 4 for GFS, NBM, ECMWF and SILAM, 8 for RTMA and
URMA, 2 for the rest.

- **Cycles move on.** Start both runs close together and check they logged the same run
  time. Better, save the downloads and time only the stage you're changing.
- **Match production limits.** `docker run --cpus 4 --memory 11g` includes page cache in the
  limit, as the cluster does. Record both the process peak (`time -v`) and the container peak
  (`/sys/fs/cgroup/memory.peak`).
- **History models run cold the first time** and rebuild every history store, which takes
  far longer. Time the second run, with a fresh `forecast_path` and the same `historic_path`.
- **Compare the outputs.** Every file should match:

```bash
cd /data/bench/old/HRRR/v32/HRRR/*.zarr && find . -type f | sort | xargs sha256sum > /tmp/old
cd /data/bench/new/HRRR/v32/HRRR/*.zarr && find . -type f | sort | xargs sha256sum > /tmp/new
diff /tmp/old /tmp/new && echo identical
```

- **Report** per-stage time, peak memory, CPU time and scratch size, before and after, and
  add them to `TODO.md`.
- **Tests:** `python -m pytest tests/ingest`. `test_final_store_contract.py` and
  `test_ingest_output_layout.py` pin the layout.
