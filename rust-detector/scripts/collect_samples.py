#!/usr/bin/env python3
"""Archive one Google Trends sample per country and UTC hour."""

import argparse
import fcntl
import json
import math
import os
import sys
from datetime import date, datetime, timezone
from pathlib import Path

from dateutil.relativedelta import relativedelta

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from lib.google_trends_utils import DISCOVERY_URL


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    countries = parser.add_mutually_exclusive_group(required=True)
    countries.add_argument("--countries", nargs="+")
    countries.add_argument("--countries-file", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--api-key-file", type=Path)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args(argv)
    if args.countries_file:
        args.countries = args.countries_file.read_text().split()
    if (not args.countries or len(set(args.countries)) != len(args.countries)
            or any(len(c) != 2 or not c.isascii() or not c.isalpha()
                   or not c.isupper() for c in args.countries)):
        parser.error("countries must be unique two-letter uppercase codes")
    return args


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def validate(response):
    lines = [line for line in response.get("lines", []) if line.get("term") == "vpn"]
    if len(lines) != 1 or not lines[0].get("points"):
        raise ValueError("missing vpn time series")
    days = []
    for point in lines[0]["points"]:
        days.append(date.fromisoformat(point["date"]))
        value = float(point["value"])
        if not math.isfinite(value) or value < 0:
            raise ValueError("invalid value")
    if days != sorted(set(days)):
        raise ValueError("unordered or duplicate dates")
    return {"points": len(days), "first_date": str(days[0]), "last_date": str(days[-1])}


def collect(args, now=None):
    now = now or datetime.now(timezone.utc)
    end = now.strftime("%Y-%m")
    windows = {"daily": (now - relativedelta(months=7)).strftime("%Y-%m"),
               "coarse": "2011-01"}
    if args.plan:
        print(json.dumps({"countries": args.countries, "terms": ["vpn"],
                          "start_months": windows, "end_month": end,
                          "requests": 2 * len(args.countries)}, indent=2))
        return 0
    key = (args.api_key_file.read_text().strip() if args.api_key_file
           else os.environ.get("GOOGLE_TRENDS_API_KEY", "").strip())
    if not key:
        raise ValueError("supply --api-key-file or GOOGLE_TRENDS_API_KEY")
    args.output_root.mkdir(parents=True, exist_ok=True)
    with (args.output_root / ".collect.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Collection already running", flush=True)
            return 1
        batch = args.output_root / now.strftime("%Y-%m-%d/%H00")
        if batch.exists():
            print(f"UTC hour already collected: {batch}", flush=True)
            return 0 if json.loads((batch / "collection.json").read_text())["status"] == "complete" else 1
        from googleapiclient.discovery import build
        import httplib2
        service = build("trends", "v1beta", developerKey=key,
                        discoveryServiceUrl=DISCOVERY_URL, cache_discovery=False,
                        http=httplib2.Http(timeout=60))
        batch.mkdir(parents=True)
        manifest = {"started_at_utc": now.isoformat(), "terms": ["vpn"],
                    "start_months": windows, "end_month": end,
                    "countries": args.countries, "status": "running", "responses": {}}
        save(batch / "collection.json", manifest)
        failed = False
        try:
            for country in args.countries:
                destination = batch / country
                destination.mkdir()
                for kind, start in windows.items():
                    record = {"requested_at_utc": datetime.now(timezone.utc).isoformat()}
                    try:
                        response = service.getGraph(terms=["vpn"], restrictions_geo=country,
                            restrictions_startDate=start, restrictions_endDate=end).execute(num_retries=2)
                        save(destination / f"{kind}.json", response)
                        record.update(validate(response))
                        record["status"] = "complete"
                    except Exception as error:
                        failed = True
                        # HTTP exception messages can contain the API key in their URL.
                        record.update(status="failed", error=type(error).__name__,
                            http_status=getattr(getattr(error, "resp", None), "status", None))
                    manifest["responses"][f"{country}/{kind}"] = record
                    save(batch / "collection.json", manifest)
                    print(f"{country} {kind}: {record['status']}", flush=True)
        finally:
            service.close()
        manifest.update(finished_at_utc=datetime.now(timezone.utc).isoformat(),
                        status="partial" if failed else "complete")
        save(batch / "collection.json", manifest)
        print(f"{manifest['status']}: {batch}", flush=True)
        return 1 if failed else 0


if __name__ == "__main__":
    args = arguments()
    try:
        code = collect(args)
    except Exception as error:
        print(f"Collection failed ({type(error).__name__}); check configuration and output directory", file=sys.stderr)
        code = 1
    sys.exit(code)
