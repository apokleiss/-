"""Validate and join the Scenario 1 input series by their UTC timestamps."""

import csv
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path


START = datetime(2021, 1, 1, tzinfo=timezone.utc)
HOURS = [START + timedelta(hours=hour) for hour in range(8760)]
SITE_PARAMS = {
    "lat": "49.3184",
    "lon": "11.1601",
    "date_from": "2021-01-01",
    "date_to": "2021-12-31",
    "dataset": "merra2",
    "capacity": "1",
}


def read_hourly(rows, path, time_column, value_column, *, capacity=None):
    hourly = {}
    for row in rows:
        timestamp = datetime.fromisoformat(row[time_column])
        if capacity is not None and timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=timezone.utc)
        if timestamp.utcoffset() != timedelta(0):
            raise ValueError(f"{path.name}: expected a UTC timestamp, found {timestamp}.")
        if timestamp in hourly:
            raise ValueError(f"{path.name}: duplicate timestamp {timestamp}.")

        value = float(row[value_column])
        if not math.isfinite(value) or (
            capacity is not None and not 0 <= value <= capacity
        ):
            raise ValueError(f"{path.name}: invalid value {value} at {timestamp}.")
        hourly[timestamp] = value if capacity is None else value / capacity

    missing = set(HOURS) - hourly.keys()
    extra = hourly.keys() - set(HOURS)
    if missing or extra:
        raise ValueError(
            f"{path.name}: {len(missing)} missing and {len(extra)} unexpected UTC hours."
        )
    return hourly


def read_generation(path, equipment_params):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        metadata = {}
        line = next(stream, "")
        while line.startswith("#"):
            if line.lstrip("# ").startswith("{"):
                metadata = json.loads(line.lstrip("# "))
            line = next(stream, "")

        params = metadata.get("params", {})
        for field, expected in (SITE_PARAMS | equipment_params).items():
            if params.get(field) != expected:
                raise ValueError(
                    f"{path.name}: {field} is {params.get(field)!r}, expected {expected!r}."
                )
        units = metadata.get("units", {})
        if units.get("time") != "UTC" or units.get("electricity") != "kW":
            raise ValueError(f"{path.name}: expected UTC timestamps and output in kW.")

        columns = next(csv.reader([line]))
        return read_hourly(
            csv.DictReader(stream, fieldnames=columns),
            path,
            "time",
            "electricity",
            capacity=float(params["capacity"]),
        )


def main():
    directory = Path(__file__).resolve().parent
    renewables = directory / "raw" / "renewables_ninja"
    pv = read_generation(
        renewables / "nuremberg_pv_2021.csv",
        {"system_loss": "0.1", "tracking": "0", "tilt": "35", "azim": "180"},
    )
    wind = read_generation(
        renewables / "nuremberg_wind_2021.csv",
        {"height": "100", "turbine": "Vestas V112 3000"},
    )
    prices_path = directory / "day_ahead_prices_de_lu_2021.csv"
    with prices_path.open(encoding="utf-8-sig", newline="") as stream:
        prices = read_hourly(
            csv.DictReader(stream), prices_path, "timestamp_utc", "price_eur_per_mwh"
        )

    output = directory / "scenario1_hourly_inputs_2021.csv"
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["timestamp_utc", "pv_capacity_factor", "wind_capacity_factor", "price_eur_per_mwh"])
        writer.writerows((hour.isoformat(), pv[hour], wind[hour], prices[hour]) for hour in HOURS)


if __name__ == "__main__":
    main()
