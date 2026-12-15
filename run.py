"""Run the Scenario 1 dispatch model and write its results."""

import argparse
import csv
import json
from dataclasses import asdict
from datetime import date
from pathlib import Path
from zoneinfo import ZoneInfo

from scenario1.dispatch import Plant, load_inputs, solve_dispatch


ROOT = Path(__file__).resolve().parent
VERIFICATION_DATE = date(2021, 3, 1)


def write_results(directory, inputs, plant, dispatch):
    directory.mkdir(parents=True, exist_ok=True)
    berlin = ZoneInfo("Europe/Berlin")
    local_times = [time.astimezone(berlin) for time in inputs.timestamps]
    revenue = float(inputs.prices @ dispatch.export_mw)
    purchases = float(inputs.prices @ dispatch.import_mw)
    degradation = float(plant.degradation_eur_per_mwh * dispatch.discharge_mw.sum())
    generation = dispatch.pv_mw + dispatch.wind_mw
    columns = {
        "price_eur_per_mwh": inputs.prices,
        "pv_available_mw": dispatch.pv_mw,
        "wind_available_mw": dispatch.wind_mw,
        "res_available_mw": generation,
        "battery_charge_mw": dispatch.charge_mw,
        "battery_discharge_mw": dispatch.discharge_mw,
        "soc_end_mwh": dispatch.soc_mwh,
        "grid_import_mw": dispatch.import_mw,
        "grid_export_mw": dispatch.export_mw,
        "curtailment_mw": dispatch.curtailment_mw,
    }
    if plant.pv_inverter_mw is not None:
        columns["pv_pre_inverter_mw"] = dispatch.pv_mw + dispatch.pv_clipping_mw
        columns["pv_inverter_clipping_mw"] = dispatch.pv_clipping_mw
    header = ["timestamp_utc", "timestamp_local", *columns]
    rows = [
        [utc.isoformat(), local.isoformat(), *(round(float(value), 9) for value in values)]
        for utc, local, values in zip(inputs.timestamps, local_times, zip(*columns.values()))
    ]
    with (directory / "dispatch_hourly.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)

    verification_rows = [
        index for index, local in enumerate(local_times) if local.date() == VERIFICATION_DATE
    ]
    if verification_rows:
        with (directory / "verification_2021-03-01.csv").open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows[index] for index in verification_rows)
            writer.writerow([
                "",
                "Daily totals (MWh for power columns)",
                *(round(float(values[verification_rows].sum()), 9) if name.endswith("_mw") else ""
                  for name, values in columns.items()),
            ])

    curtailed = float(dispatch.curtailment_mw.sum())
    available = float(generation.sum())
    summary = {
        "hours": len(rows),
        "plant": asdict(plant),
        "solver_status": dispatch.solver_status,
        "solver_message": dispatch.solver_message,
        "mip_gap": dispatch.mip_gap,
        "sales_eur": revenue,
        "purchase_cost_eur": purchases,
        "battery_degradation_cost_eur": degradation,
        "operating_margin_eur": revenue - purchases - degradation,
        "available_res_mwh": available,
        "export_mwh": float(dispatch.export_mw.sum()),
        "grid_charging_mwh": float(dispatch.import_mw.sum()),
        "curtailment_mwh": curtailed,
        "curtailment_pct_of_available_res": 100 * curtailed / available if available else None,
        "battery_charge_mwh": float(dispatch.charge_mw.sum()),
        "battery_discharge_mwh": float(dispatch.discharge_mw.sum()),
        "battery_equivalent_full_cycles": (
            float(dispatch.discharge_mw.sum()) / plant.discharge_efficiency / plant.battery_mwh
            if plant.battery_mwh else 0.0
        ),
    }
    if plant.pv_inverter_mw is not None:
        summary["pv_inverter_clipping_mwh"] = float(dispatch.pv_clipping_mw.sum())
        summary["pv_potential_pre_inverter_mwh"] = float((dispatch.pv_mw + dispatch.pv_clipping_mw).sum())
    with (directory / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return summary


def main():
    defaults = Plant()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/scenario1/scenario1_hourly_inputs_2021.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results/scenario1")
    parser.add_argument("--pv-mw", type=float, default=defaults.pv_mw)
    parser.add_argument("--wind-mw", type=float, default=defaults.wind_mw)
    parser.add_argument("--battery-mw", type=float, default=defaults.battery_mw)
    parser.add_argument("--battery-mwh", type=float, default=defaults.battery_mwh)
    parser.add_argument("--inverter-mw", type=float, default=defaults.inverter_mw)
    parser.add_argument("--pv-inverter-mw", type=float, help="PV inverter AC capacity in MW.")
    parser.add_argument("--grid-mw", type=float, default=defaults.grid_mw)
    parser.add_argument("--charge-efficiency", type=float, default=defaults.charge_efficiency)
    parser.add_argument("--discharge-efficiency", type=float, default=defaults.discharge_efficiency)
    parser.add_argument("--degradation-cost", type=float, default=defaults.degradation_eur_per_mwh)
    parser.add_argument("--no-grid-charging", action="store_true")
    parser.add_argument("--time-limit", type=float, default=120.0, help="Solver time limit in seconds.")
    args = parser.parse_args()
    plant = Plant(
        pv_mw=args.pv_mw,
        wind_mw=args.wind_mw,
        battery_mw=args.battery_mw,
        battery_mwh=args.battery_mwh,
        inverter_mw=args.inverter_mw,
        pv_inverter_mw=args.pv_inverter_mw,
        grid_mw=args.grid_mw,
        charge_efficiency=args.charge_efficiency,
        discharge_efficiency=args.discharge_efficiency,
        degradation_eur_per_mwh=args.degradation_cost,
        allow_grid_charging=not args.no_grid_charging,
    )
    inputs = load_inputs(args.input)
    dispatch = solve_dispatch(inputs, plant, time_limit=args.time_limit)
    summary = write_results(args.output, inputs, plant, dispatch)
    print(dispatch.solver_message)
    print(f"{summary['hours']} hours | MIP gap: {dispatch.mip_gap:.4%}")
    print(f"Operating margin: EUR {summary['operating_margin_eur']:,.2f}")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
