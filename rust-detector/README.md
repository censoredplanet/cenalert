# CenAlert detector and publisher

## Build

Install Rust using the version in `rust-toolchain.toml`, and Python 3.10 or newer.
Linux builds also require a C compiler and libclang development libraries
(`build-essential libclang-dev` on Debian/Ubuntu); the Docker build installs them.
From this directory:

```sh
cargo build --release --locked
python3 -m venv .venv-runtime
.venv-runtime/bin/python -m pip install -r requirements-runtime.txt
```

`target/release/cenalert-detector --help` lists the detection, tuning, selection,
filtering, cross-country grouping, and series reconstruction commands.

## Hourly collection

Use the Python environment above; collection does not require a Rust build.
From this directory, run locally or on the server with external key/data paths:

```sh
.venv-runtime/bin/python scripts/collect_samples.py \
  --countries-file ../deploy/countries.txt \
  --api-key-file /private/path/trends-key.txt \
  --output-root /absolute/path/to/samples
```

Add `--plan` to check configuration without requests. A successful run exits 0
and writes `"status": "complete"` in `YYYY-MM-DD/HH00/collection.json` (UTC).
Each country has raw `daily.json` and `coarse.json` responses: plain `vpn` over
the latest eight months and since 2011, respectively (142 requests for 71
countries, before retries). Raw responses include the incomplete current day.
Hourly JSON aggregation is not yet connected to daily publication.

For deployment, first verify a manual run, then edit the absolute paths in
[`deploy/collection.crontab`](../deploy/collection.crontab) and add its entry
using `crontab -e`, preserving existing jobs. The cron user needs a readable
key file (`chmod 600`) and writable data/log directories; create those before
scheduling. Check that a new complete manifest appears the following hour.
Failed requests are recorded in the manifest and cause a nonzero exit;
concurrent runs are rejected and existing hourly batches are not overwritten.

## Trending Now collection

This separate archive provides local news/search context; it does not change
VPN collection, detections, or alerts. Install the optional browser dependency:

```sh
.venv-runtime/bin/python -m pip install playwright==1.56.0
.venv-runtime/bin/python -m playwright install chromium
# Linux system libraries: .venv-runtime/bin/python -m playwright install-deps chromium
.venv-runtime/bin/python scripts/collect_trending.py \
  --countries IN PK GB --output-root /absolute/path/to/trending-now
```

Omit `--countries` to collect the 57 monitored countries listed in
[`deploy/trending-countries.json`](../deploy/trending-countries.json), based on
[GoogleTrendArchive's location list](https://huggingface.co/datasets/aurman/GoogleTrendArchive/blob/main/Trends_LocationList.csv)
(CC BY 4.0). The collector uses the public CSV export, as in their
[collection code](https://github.com/aurman21/googletrendarchive), with no API key.
It saves the original six fields (trend, volume bucket, start/end, related queries,
Explore link) and a collection manifest under `YYYY-MM-DD/`, using UTC.
Timeouts are retried twice after the other countries. Reruns skip successful exports.
Run once before enabling the daily entry in `deploy/collection.crontab`.

## Daily updates

Prepare a labels JSON array and one saved parameter JSON file per country
(`<CC>.json`). The default algorithm is `ensemble`. Keep these inputs and
published data outside the repository.

To publish existing series, supply `<CC>.json`, `<CC>.csv`, or
`<CC>_stitched.csv` files. CSVs contain `date,value`; JSON rows contain
`date,rate,country,topic`.

```sh
.venv-runtime/bin/python scripts/run_daily.py \
  --series-directory /absolute/path/to/series \
  --parameters-directory /absolute/path/to/parameters \
  --labels /absolute/path/to/labels.json \
  --countries RU ID \
  --through-date YYYY-MM-DD \
  --output-root /absolute/path/to/daily
```

For parameters selected with a fixed normalization cutoff, also pass
`--reference-end YYYY-MM-DD` on every update and include that history in the
input. Otherwise normalization uses the full series maximum.

For ongoing collection, use the [hourly collector](#hourly-collection).
To download and publish in a single manual run, use `--download` and a key file
instead of `--series-directory`. Collection starts in January 2011 unless
`--start-month YYYY-MM` is given. `--sample-count` controls the number of
requests per country and window (default: 45, also used for archived batches).
These requests run back-to-back, not at hourly intervals.

```sh
.venv-runtime/bin/python scripts/run_daily.py \
  --download --api-key-file /private/path/trends-key.txt \
  --sample-count 1 \
  --parameters-directory /absolute/path/to/parameters \
  --labels /absolute/path/to/labels.json \
  --countries RU ID \
  --output-root /absolute/path/to/daily
```

For subsequent downloads, add
`--previous-stitched /absolute/path/to/daily/current/stitched` to reuse history.
This requires both normal and coarse stitched CSVs produced from raw samples;
a dashboard JSON export alone does not provide coarse history.
To replay archived samples, use `--samples-directory /path/to/batch`, containing
`sample0/<CC>/`, `sample1/<CC>/`, etc., instead of `--download`.

`--through-date` defaults to yesterday in UTC. Missing dates or stale inputs
stop publication. A failed run leaves the previous snapshot active and keeps
partial files in a `failed-*` directory for inspection. Concurrent publishers
using the same output directory are rejected. `--plan` validates paths and JSON
without executing the pipeline. `--plots` adds charts to notification previews.

Each successful run publishes:

```text
current -> run-<timestamp>/
  cenalert.sqlite
  stitched/
  detection/
  preview/
  parameters/
  labels.json
  run.json
```

Point Docker Compose's `CENALERT_DATA_ROOT` at the output root. Schedule the
publisher separately after collection is available. Keep the API key outside
Git; `GOOGLE_TRENDS_API_KEY` is also supported.

## Parameter tuning

Tuning is run explicitly, not as part of daily updates. For one country:

```sh
target/release/cenalert-detector tune \
  --algorithm ensemble --input /path/to/CC.json \
  --labels /path/to/labels.json --proximity-days 3 \
  --evaluations 5000 --population-size 100 \
  --output /path/to/front.json
target/release/cenalert-detector select \
  --algorithm ensemble --input /path/to/front.json \
  --output /path/to/parameters/CC.json
```

The input series determines the tuning period. Selection uses the Pareto knee
with a leftmost fallback. `detect --help`, `tune --help`, and `select --help`
describe parameter formats and options. Labels use country or global scope;
global date matching is capped at one day, and country matching defaults to
three days in the publisher.

## Tests

```sh
cargo test --locked
.venv-runtime/bin/python -m unittest discover -s scripts -p 'test_*.py'
```

The Python tests cover snapshots, API filters, notification previews, label
matching, and daily publication. They do not download live data.
