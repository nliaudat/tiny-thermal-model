#!/usr/bin/env python3
"""Export the heating history from InfluxDB v2 to CSV files. Read-only, standard library only.

Connection settings come from the environment, so no address or token is stored here:
    INFLUX_URL    e.g. http://localhost:8086
    INFLUX_TOKEN  a token with read access to the bucket
    INFLUX_BUCKET optional, default "home_assistant"
"""
import argparse
import csv
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ZONES = ["bathroom", "bedroom", "dining", "kitchen", "living", "office", "storage", "wc"]
VALVES = range(1, 9)
SHARED = {  # column name: entity_id
    "supply_temp": "heating_circuit_input_temp",
    "return_temp": "heating_circuit_output_temp",
    "outdoor_temp": "outdoor_temperature",
    "solar_radiation": "solar_radiation",
    "meteoswiss_temp": "meteoswiss_temperature",
    "meteoswiss_irradiation": "meteoswiss_sun_irradiation",
}


def signals():
    """(column, domain, entity_id, field, aggregate) for every exported signal."""
    for zone in ZONES:
        yield f"{zone}_temp", "climate", zone, "current_temperature", "mean"
        yield f"{zone}_target", "climate", zone, "temperature", "last"
    for n in VALVES:
        # "last": a position is written when it changes, and holds until the next one
        yield f"ch{n}_position", "sensor", f"ch{n}_position", "value", "last"
    for column, entity in SHARED.items():
        yield column, "sensor", entity, "value", "mean"


class Influx:
    def __init__(self, url, token):
        self.url = url.rstrip("/")
        self.token = token
        # A local server must not be reached through a system proxy
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(self, path, body=None, content_type=None):
        headers = {"Authorization": f"Token {self.token}",
                   "Accept": "application/csv" if body else "application/json"}
        if content_type:
            headers["Content-Type"] = content_type
        for attempt in range(3):
            try:
                req = urllib.request.Request(self.url + path, data=body, headers=headers)
                with self.opener.open(req, timeout=300) as response:
                    return response.read().decode()
            except urllib.error.HTTPError as error:
                sys.exit(f"HTTP {error.code}: {error.read().decode()[:400]}")
            except (urllib.error.URLError, TimeoutError) as error:
                if attempt == 2:
                    sys.exit(f"Cannot reach InfluxDB: {error}")
                time.sleep(5)

    def org_id(self):
        return json.loads(self.request("/api/v2/orgs"))["orgs"][0]["id"]

    def query(self, org, flux):
        text = self.request(f"/api/v2/query?orgID={org}", flux.encode(), "application/vnd.flux")
        header = None
        for row in csv.reader(io.StringIO(text)):
            if not any(row):
                header = None  # a blank line starts a new table with its own header
            elif header is None:
                header = row
            else:
                yield dict(zip(header, row))


def months(start, end):
    current = start
    while current < end:
        following = current.replace(year=current.year + current.month // 12,
                                    month=current.month % 12 + 1, day=1)
        yield current, min(following, end)
        current = following


def rfc3339(moment):
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", default="2024-04-01", help="first day, UTC (default %(default)s)")
    parser.add_argument("--every", default="5m", help="time step (default %(default)s)")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[2] / "data")
    args = parser.parse_args()

    url, token = os.environ.get("INFLUX_URL"), os.environ.get("INFLUX_TOKEN")
    if not url or not token:
        sys.exit("Set INFLUX_URL and INFLUX_TOKEN first (see README.md)")
    bucket = os.environ.get("INFLUX_BUCKET", "home_assistant")

    start = datetime.strptime(args.start, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    end = datetime.now(timezone.utc).replace(microsecond=0)
    influx = Influx(url, token)
    org = influx.org_id()

    table = {}  # time -> {column: value}
    columns, summary = [], []
    for column, domain, entity, field, aggregate in signals():
        points = {}
        for begin, stop in months(start, end):
            # No group(): a schema change leaves two series, each aggregated on its own
            flux = (f'from(bucket: "{bucket}")'
                    f' |> range(start: {rfc3339(begin)}, stop: {rfc3339(stop)})'
                    f' |> filter(fn: (r) => r.domain == "{domain}" and r.entity_id == "{entity}"'
                    f' and r._field == "{field}")'
                    f' |> aggregateWindow(every: {args.every}, fn: {aggregate},'
                    f' createEmpty: false, timeSrc: "_start")')
            for row in influx.query(org, flux):
                points.setdefault(row["_time"], []).append(float(row["_value"]))
        for moment, values in points.items():
            value = values[-1] if aggregate == "last" else sum(values) / len(values)
            table.setdefault(moment, {})[column] = round(value, 3)
        columns.append(column)
        first, last = (min(points), max(points)) if points else ("", "")
        summary.append((column, f"{domain}.{entity}", field, len(points), first, last))
        print(f"{column:24} {len(points):8} rows  {first[:10]} -> {last[:10]}", flush=True)

    if not table:
        sys.exit("No data returned")
    args.out.mkdir(parents=True, exist_ok=True)
    history = args.out / f"history_{args.every}.csv"
    with history.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time"] + columns)
        for moment in sorted(table):
            writer.writerow([moment] + [table[moment].get(c, "") for c in columns])
    with (args.out / "signals.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["column", "entity", "field", "rows", "first", "last"])
        writer.writerows(summary)
    print(f"\n{len(table)} time steps written to {history}")


if __name__ == "__main__":
    main()
