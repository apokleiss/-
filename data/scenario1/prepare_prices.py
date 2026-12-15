"""Rebuild the Scenario 1 price CSV from the archived ENTSO-E files."""

import csv
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import duckdb


def main():
    directory = Path(__file__).resolve().parent
    raw_files = [
        str(directory / "raw" / "entsoe" / f"2021_{month:02d}_DayAheadPrices_12.1.D.csv.parquet")
        for month in range(1, 13)
    ]
    with duckdb.connect() as connection:
        connection.execute("SET TimeZone = 'UTC'")
        rows = connection.execute(
            """
            SELECT DateTime, Price
            FROM read_parquet(?)
            WHERE AreaCode = '10Y1001A1001A82H'
                AND AreaTypeCode = 'BZN'
                AND ResolutionCode = 'PT60M'
                AND Currency = 'EUR'
                AND DateTime >= TIMESTAMPTZ '2021-01-01 00:00:00+00'
                AND DateTime < TIMESTAMPTZ '2022-01-01 00:00:00+00'
            ORDER BY DateTime
            """,
            [raw_files],
        ).fetchall()

    start = datetime(2021, 1, 1, tzinfo=timezone.utc)
    if len(rows) != 8760 or any(
        timestamp != start + timedelta(hours=hour)
        or price is None
        or not math.isfinite(price)
        for hour, (timestamp, price) in enumerate(rows)
    ):
        raise ValueError("Expected one finite price per UTC hour of 2021.")

    output = directory / "day_ahead_prices_de_lu_2021.csv"
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["timestamp_utc", "price_eur_per_mwh"])
        writer.writerows((timestamp.isoformat(), price) for timestamp, price in rows)


if __name__ == "__main__":
    main()
