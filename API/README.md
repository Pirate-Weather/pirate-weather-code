# The response API

How a forecast request is answered, what it runs on and where its time goes. It is written
for someone about to optimize it. Also read:

- [`AGENTS.md`](../AGENTS.md), especially "Read Performance Is the First Optimization
  Priority" and "Preserve API Compatibility".
- [`Notes/STORAGE_AND_READ_BENCHMARKS.md`](../Notes/STORAGE_AND_READ_BENCHMARKS.md): the
  measurements behind the store layout and reader.
- [`TODO.md`](../TODO.md), "Response speedups across the request path": what was already done.
- [`ingest/README.md`](../ingest/README.md): how the stores are made.

## What must not change

1. **The JSON.** Same input data and request time, same response: names, order, rounding,
   units and `-999` for missing values. Apps written for Dark Sky depend on it.
2. **Version 1 and version 2 differences.** Fields are dropped or added by `version`,
   `tmextra` and `include`.
3. **Source priority and fallback.** A model that is missing or has gaps gives way to the
   next one, hour by hour.
4. **Staying up while data changes.** Workers swap in new store versions while serving. A
   store that can't be opened leaves the previous version in use.

## One request, in order

`PW_Forecast` in `responseLocal.py` is the whole path, in numbered steps:

| Step | Code | Median ms |
|---|---|---|
| Parse the location, options, units and time zone | `request/preprocess.py` `prepare_initial_request` | 0.3 |
| Find each model's grid cell and read it | `request/grid_indexing.py` `calculate_grid_indexing` | 1.7 |
| Record run times, line models up on one hourly grid | `forecast_sources.py` | 0.3 |
| Minutely block | `minutely/builder.py` `build_minutely_block` | 1.2 |
| Local-day boundaries, sunrise and sunset | `utils/time_indexing.py`, `_solar_day_table` (cached) | 0.2 |
| One array per variable, a column per source in priority order | `data_inputs.py` `prepare_data_inputs`, `prepare_aq_inputs` | 1.1 |
| Hourly block: choose sources, derive fields, build objects | `hourly/block.py` `build_hourly_block` | 2.2 (3.2 in v2) |
| Daily block: aggregate, round, build objects and text | `daily/builder.py` `build_daily_section` | 3.0 |
| Alerts | `alerts.py` | < 0.1 |
| Current conditions | `current/metrics.py` `build_current_section` | 0.6 |
| Minutely, hourly and daily summaries | `legacy/`, `PirateText*.py` | 0.6 |
| Replace NaN, write JSON | `replace_nan`, `meteorjson` | 0.3 plus the write |

The listed steps add up to about 11.5 ms of a 12.7 ms median. The rest is glue in the
handler itself.

By type of request, in the same test:

| Request | Median ms | p95 ms | Bytes |
|---|---|---|---|
| Default | 13.0 | 16.3 | 40,000 |
| `version=2` | 14.4 | 17.1 | 66,000 |
| `extend=hourly` | 15.3 | 18.3 | 96,000 |
| `exclude=summary` | 11.5 | 14.7 | 39,000 |
| `exclude=minutely,hourly,daily,alerts` | 11.0 | 13.9 | 1,200 |

North America is slowest (Toronto 15.0, New York 15.6, Nairobi 11.2) because more models
cover it.

**How it was measured:** 24 December 2026, current `dev` image, one process on a production
node, live stores on local disk, five cities, 75 requests per type after a warm-up.

## How data gets there

1. An ingest publishes `<MODEL>/<stamp>.zarr` to object storage and moves its pointer,
   `<MODEL>.current.json`.
2. `store_sync.py`, a sidecar container, checks the pointers every 60 s and copies new
   versions to the node's local NVMe disk.
3. Each worker's `watch_stores` (`io/store_reader.py`) re-reads the pointers every 10 s,
   opens new versions and swaps them in. Requests already running keep the old ones.
4. Workers write heartbeat files naming the versions they hold. The sync deletes an old
   version only when no live heartbeat lists it.

**Reads.** Each store is `(variable, time, y, x)`, with every variable and hour of a small
square of cells in one chunk. A forecast reads one chunk from each of roughly 10 to 20
stores through tensorstore. All of a request's reads are issued together and awaited as one
batch in a worker thread. Alerts are string arrays, read by a small custom reader
(`AlertShardReader`).

**Time machine** requests older than the local history read ERA5 from remote storage, which
takes tens to hundreds of milliseconds. They are served by a separate container.

## Infrastructure

Two regions, RBX (France) and BHS (Canada), each run one `response` pod. DNS sends a client
to the closer one. The path is load balancer → Kong (keys and quotas) → uvicorn.

- **Node:** one 8 vCPU, 16 GB OVH node with local NVMe per region. A rollout briefly adds a
  second.
- **Everything below shares that node:**

| Container | What it does | CPU request / limit | Memory request / limit GiB | Average / peak GiB |
|---|---|---|---|---|
| `prod` | Forecasts, 4 uvicorn workers, `STAGE=PROD` | 2 / 6 | 5 / 7 | 3.4–4.3 / 3.9–4.9 |
| `historic` | Time machine, 2 workers, `STAGE=TIMEMACHINE` | 1 / 4 | 2 / 6 | 0.6–1.0 / 1.3 |
| `kong` | API gateway | 0.5 / 2 | 2 / 5 | 1.7 / 3.5 |
| `sync` | Copies stores, syncs quotas | 0.25 / 2 | 1 / 3 to 5 | 1.0 / 2.5 |

- **CPU isn't the constraint.** `prod` averages about 0.45 cores and peaks near 0.55, about
  20 ms of CPU a request with the background polling included. **Memory sets the node
  size**, and free memory is what caches the stores.
- **Latency measured at Kong**, for the forecast service over a day: median 14 ms in BHS and
  19 ms in RBX, p95 39 and 47 ms, p99 68 and 88 ms. The gap from the handler's own time
  is worth explaining, especially at p95 and above.
- **Workers are recycled** after 10,000 requests (plus up to 2,000 at random) because their
  memory grows with use. The cause isn't known. `historic` grew from 0.8 to 5.8 GiB over 12
  days before recycling was added.
- **The image** is built by `Docker/pirate-api-dockerfile`: Python 3.14, uvicorn and FastAPI.

Settings that affect performance:

| Variable | Default | Effect |
|---|---|---|
| `TS_CACHE_BYTES` | 256 MiB | Tensorstore cache of each worker |
| `STORE_POLL_SECONDS` | 10 | How often each worker checks for new stores |
| `SYNC_INTERVAL` | 300 (60 in production) | How often the sync checks for new stores |
| `STAGE` | `PROD` | Which stores are opened, and from where |
| `TIMING` | off | Prints a timestamp at each step |

## Leads

Unproven ideas, roughly in order of likely value. Measure before building any of them.

1. **Excluded blocks are still built.** Asking for `currently` alone takes 11 of the usual
   13 ms. Hourly rows feed the daily and current blocks, so not everything can be skipped,
   but the daily block, its text and the minutely block often could be. Check first how many
   real requests use `exclude` or `blocks`.
2. **Building the hourly and daily blocks** is about 40% of a request, mostly many small
   NumPy operations on short arrays and one Python dictionary per hour or day.
3. **The slow tail.** Handlers share one event loop per worker and run for 10 ms or more
   without yielding, so requests queue behind each other. Opening new store versions,
   polling and worker restarts also happen there.
4. **Worker memory.** Find out what grows. It would allow a smaller memory request, more
   page cache or fewer workers.
5. **The tensorstore cache** was sized from one model's benchmark, never from real request
   locations. With four workers it is held four times.
6. **Building every column, then choosing.** `prepare_data_inputs` lines up every source for
   every variable, although most hours use the first.

## Already settled

- **tensorstore instead of zarr-python:** 5 to 6 times the throughput. Don't add layers to
  the read path.
- **Awaiting reads as one batch:** awaiting each separately cost 1.7 ms for 0.5 ms of reads.
- **Serving from object storage** is too slow: 100–400 ms for a GET.
- **Sunrise and sunset are cached** per location and day. Clients ask for the same places
  all day.
- **meteorjson** writes the JSON at about a third of the default serializer's cost. It is
  only maintained until 31 May 2027.
- **Half-day and hourly display values** are only computed when they are returned.

## Measuring a change

You need the API requirements (`Docker/requirements-api.txt`) and a set of stores. Either:

- **Local stores (use this for timing).** Run `python -m API.store_sync` with `BASE_DIR`,
  `REMOTE_PATH` and read credentials for the bucket. A full set is about 80 GB. Then use
  `STAGE=PROD` and `save_dir=<BASE_DIR>`.
- **Stores in object storage (fine for comparing output).** `STAGE=TESTING` with
  `save_type=S3`, as in the main README. Nearly all of the time is then the network.

Stop the sync while comparing, so old and new code read the same data.

```python
"""Save responses and time them: python bench.py old, then python bench.py new."""

import json
import os
import statistics
import sys

os.environ.setdefault("STAGE", "PROD")
os.environ.setdefault("SKIP_ERA5", "1")

from fastapi.testclient import TestClient

import API.responseLocal as response

PLACES = ["43.65,-79.38", "40.71,-74.01", "52.52,13.40", "-33.87,151.21", "-1.29,36.82"]
QUERIES = [
    "",
    "version=2",
    "extend=hourly",
    "exclude=summary",
    "units=si&lang=fr",
    "version=2&include=day_night_forecast",
]
saved = {}
with TestClient(response.app) as client:
    for query in QUERIES:
        times = []
        for repeat in range(20):
            for place in PLACES:
                reply = client.get(f"/forecast/bench/{place}?{query}")
                reply.raise_for_status()
                if repeat >= 5:  # the first rounds warm the caches
                    times.append(float(reply.headers["X-Handler-Time"]))
                body = reply.json()
                body.get("flags", {}).pop("processTime", None)
                saved[f"{place}?{query}"] = body
        times.sort()
        print(
            f"{query or 'default':40} median {statistics.median(times):5.1f} ms"
            f"  p95 {times[int(0.95 * len(times))]:5.1f} ms"
        )
with open(f"bench-{sys.argv[1]}.json", "w") as handle:
    json.dump(saved, handle, sort_keys=True, indent=1)
```

- **Comparing:** `diff bench-old.json bench-new.json`. The request time is "now", so values
  interpolated to the current minute differ between runs. Set `force_now` to one Unix time inside
  the stores' range for both: `force_now=1798113600 python bench.py old`. With the same stores and
  time, two runs of the same code give identical files.
- **Cover the edge cases:** time zones that aren't whole hours, polar day and night, daylight
  saving changes, places outside every regional model, excluded models, and time machine.
- **Under load:** run `uvicorn API.responseLocal:app --workers 4` on 8 cores and drive it
  from another machine. One process at a time shows neither queueing nor memory growth.
- **Profiling:** `cProfile` around the client loop works, because the handler runs in this
  process.
- **Tests:** `python -m pytest tests/api`.
- **Response headers:** `X-Handler-Time` is the handler, `X-Server-Time` the whole
  application, both in milliseconds.
