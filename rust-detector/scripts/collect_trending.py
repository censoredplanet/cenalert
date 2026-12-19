#!/usr/bin/env python3
"""Archive Google Trending Now's past-24-hour CSV exports by country and UTC day."""

import argparse
import csv
import fcntl
import json
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlparse

MAX_ATTEMPTS = 3


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--locations", type=Path, default=Path(__file__).resolve().parents[2]
                        / "deploy/trending-countries.json")
    parser.add_argument("--countries", nargs="+")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    args.locations = json.loads(args.locations.read_text())
    args.countries = args.countries or sorted(args.locations)
    if len(set(args.countries)) != len(args.countries) or any(
            country not in args.locations for country in args.countries):
        parser.error("countries must be unique codes from --locations")
    return args


def validate_csv(path, country):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        expected = {"Trends", "Search volume", "Started", "Ended", "Trend breakdown", "Explore link"}
        if set(reader.fieldnames or []) != expected:
            raise ValueError(f"unexpected CSV columns: {reader.fieldnames}")
        rows = list(reader)
    for row in rows:
        geo = parse_qs(urlparse(row["Explore link"]).query).get("geo")
        if geo != [country] or not row["Trends"] or not row["Started"]:
            raise ValueError("missing trend fields or mismatched country in CSV")
    return len(rows)


def collect(args):
    if args.plan:
        print(json.dumps({"countries": args.countries, "hours": 24, "timezone": "UTC"}))
        return 0
    from playwright.sync_api import TimeoutError as PlaywrightTimeout, sync_playwright

    args.output_root.mkdir(parents=True, exist_ok=True)
    with (args.output_root / ".collect.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Trending Now collection already running", flush=True)
            return 1
        now = datetime.now(timezone.utc)
        batch = args.output_root / now.strftime("%Y-%m-%d")
        batch.mkdir(exist_ok=True)
        manifest_path = batch / "collection.json"
        manifest = (json.loads(manifest_path.read_text()) if manifest_path.exists() else
                    {"started_at_utc": now.isoformat(), "hours": 24,
                     "timezone": "UTC", "responses": {}})
        manifest.update(status="running", countries=sorted(set(args.countries)
                        | set(manifest.get("countries", []))))
        save(manifest_path, manifest)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            context = browser.new_context(locale="en-US", timezone_id="UTC", accept_downloads=True)
            pending_countries = deque((country, 1) for country in args.countries)
            while pending_countries:
                country, attempt = pending_countries.popleft()
                if manifest["responses"].get(country, {}).get("status") == "complete":
                    print(f"{country}: already collected", flush=True)
                    continue
                url = f"https://trends.google.com/trending?geo={country}&hours=24&hl=en-US"
                record = {"requested_at_utc": datetime.now(timezone.utc).isoformat(),
                          "url": url, "attempts": attempt}
                page = context.new_page()
                page.set_default_timeout(30000)
                try:
                    response = page.goto(url, wait_until="domcontentloaded", timeout=60000)
                    if response is None or not response.ok:
                        raise ValueError(f"page HTTP status: {response.status if response else None}")
                    location = page.locator("button").filter(has_text="location_on")
                    name = location.inner_text().replace("location_on", "").strip()
                    record["location"] = name
                    if name != args.locations[country]:
                        raise ValueError(f"requested {args.locations[country]}, page shows {name}")
                    page.get_by_role("button", name="Export", exact=True).click()
                    with page.expect_download() as pending:
                        page.get_by_role("menuitem", name="Download CSV").click()
                    download = pending.value
                    raw = batch / f"{country}.csv"
                    temporary = raw.with_suffix(".csv.tmp")
                    download.save_as(temporary)
                    count = validate_csv(temporary, country)
                    temporary.replace(raw)
                    record.update(status="complete", rows=count, file=raw.name,
                                  export_filename=download.suggested_filename)
                except Exception as error:
                    record.update(status="failed", error=f"{type(error).__name__}: {error}")
                    if isinstance(error, PlaywrightTimeout) and attempt < MAX_ATTEMPTS:
                        pending_countries.append((country, attempt + 1))
                        record["status"] = "retrying"
                finally:
                    page.close()
                record["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
                manifest["responses"][country] = record
                manifest["status"] = "running"
                save(manifest_path, manifest)
                print(f"{country}: {record['status']} ({record.get('rows', 0)} trends)", flush=True)
            browser.close()
        failed = any(manifest["responses"].get(country, {}).get("status") != "complete"
                     for country in manifest["countries"])
        manifest.update(status="partial" if failed else "complete",
                        finished_at_utc=datetime.now(timezone.utc).isoformat())
        save(manifest_path, manifest)
        return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(collect(arguments()))
