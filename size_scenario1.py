"""Grid search of Scenario 1 capacities with annual MILP dispatch per candidate."""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path

from run import ROOT, write_results
from scenario1.dispatch import Plant, load_inputs, solve_dispatch
from scenario1.economics import CashFlows, Economics, evaluate, write_project_cash_flows


@dataclass(frozen=True, order=True)
class Size:
    pv_mw: int
    wind_mw: int
    battery_mw: float
    battery_hours: float
    pv_dc_ac_ratio: float | None = None

    def plant(self, template):
        return replace(
            template, pv_mw=self.pv_mw, wind_mw=self.wind_mw,
            battery_mw=self.battery_mw, battery_mwh=self.battery_mw * self.battery_hours,
            inverter_mw=self.battery_mw,
            pv_inverter_mw=self.pv_mw / self.pv_dc_ac_ratio if self.pv_dc_ac_ratio else template.pv_inverter_mw,
        )


@dataclass(frozen=True)
class Candidate:
    size: Size
    cash: CashFlows
    annual_margin_eur_2021: float
    solver_gap: float


def grid(pv, wind, battery_power, durations, ratios=(None,)):
    batteries = {(power, duration) for power, duration in product(battery_power, durations) if power}
    if 0 in battery_power:
        batteries.add((0, 0))
    return {
        Size(a, b, power, duration, ratio)
        for a, b, (power, duration), ratio in product(pv, wind, batteries, ratios)
    }


def equipment_template(economics, allow_grid_charging):
    template = Plant(allow_grid_charging=allow_grid_charging)
    # Allocate the lifetime wear budget per delivered MWh using a 2-hour block,
    # 365 reference cycles per year and the actual usable SOC window.
    block_capex = (
        5 * economics.battery_energy_capex_eur_per_mwh
        + 2.5 * (economics.battery_power_capex_eur_per_mw + economics.inverter_capex_eur_per_mw)
    )
    reference_throughput = (
        economics.battery_replacement_year * 365 * 5
        * (template.soc_max_fraction - template.soc_min_fraction) * template.discharge_efficiency
    )
    wear_eur_2021 = (0.30 * block_capex / reference_throughput) / economics.price_conversion
    if economics.battery_replacement_fraction != 0:
        raise ValueError("The equipment grid accounts for battery renewal through its throughput cost.")
    return replace(template, degradation_eur_per_mwh=wear_eur_2021)


def equipment_refinement(center, *, storage):
    span = 25 if storage else 125
    pv = [max(25, center.pv_mw + step) for step in range(-span, span + 1, 25)]
    wind = [center.wind_mw, center.wind_mw + 3] if center.wind_mw == 3 else [
        center.wind_mw - 30, center.wind_mw, center.wind_mw + 30
    ]
    ratios = [round(center.pv_dc_ac_ratio + step, 2) for step in (-0.1, 0, 0.1)]
    powers = [0]
    if storage:
        powers = (
            [2.5, 5, 10, 25] if center.battery_mw == 2.5
            else [center.battery_mw - 2.5, center.battery_mw, center.battery_mw + 2.5, 2.5]
        )
    return grid(pv, wind, powers, [2], ratios)


def score(inputs, template, economics, size):
    plant = size.plant(template)
    dispatch = solve_dispatch(inputs, plant, mip_gap=1e-5, time_limit=180)
    if dispatch.solver_status != 0:
        raise RuntimeError(f"{size}: {dispatch.solver_message} (gap {dispatch.mip_gap:.3%})")
    margin = -dispatch.objective_eur
    return Candidate(size, evaluate(economics, plant, margin), margin, dispatch.mip_gap)


def refinement(size):
    pv = [max(0, size.pv_mw + step) for step in (-200, 0, 200)]
    wind = [max(0, size.wind_mw + step) for step in (-150, 0, 150)]
    power = [max(0, size.battery_mw + step) for step in (-50, 0, 50)]
    durations = [max(1, size.battery_hours + step) for step in (-1, 0, 1)]
    if size.battery_hours == 0:
        durations = [1, 2]
    return grid(pv, wind, power, durations)


def best(candidates):
    return min(candidates, key=lambda item: (-item.cash.npv, item.cash.initial_capex, item.size))


def run_manifest(input_path, template, economics):
    return {
        "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "dispatch": asdict(template), "economics": asdict(economics),
    }


def load_previous(directory, manifest):
    saved = json.loads((directory / "run_manifest.json").read_text(encoding="utf-8"))
    saved.setdefault("equipment_grid", False)
    saved["dispatch"].setdefault("pv_inverter_mw", None)
    saved["economics"].setdefault("pv_inverter_capex_eur_per_mw", 0.0)
    if saved != manifest:
        raise ValueError("The previous search used different input data or assumptions.")
    results = {}
    with (directory / "grid_results.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            size = Size(
                int(row["pv_mw"]), int(row["wind_mw"]),
                float(row["battery_mw"]), float(row["battery_hours"]),
                float(row["pv_dc_ac_ratio"]) if row.get("pv_dc_ac_ratio") else None,
            )
            cash = CashFlows(**{name: float(row[name]) for name in CashFlows.__annotations__})
            candidate = Candidate(size, cash, float(row["annual_margin_eur_2021"]), float(row["mip_gap"]))
            results[size] = (row["stage"], candidate)
    return results


def export_results(directory, inputs, template, economics, result, subdirectory, *, prefer_zero_price_export=False):
    plant = result.size.plant(template)
    dispatch = solve_dispatch(
        inputs, plant, mip_gap=1e-6, time_limit=180,
        prefer_zero_price_export=prefer_zero_price_export,
    )
    if dispatch.solver_status != 0:
        raise RuntimeError(f"Final dispatch {result.size}: {dispatch.solver_message}")
    path = directory / subdirectory
    summary = write_results(path, inputs, plant, dispatch)
    cash = evaluate(economics, plant, -dispatch.objective_eur)
    irr, payback = write_project_cash_flows(path / "cash_flows.csv", economics, cash)
    years = range(1, economics.lifetime_years + 1)
    annuity = sum((1 + economics.real_discount_rate) ** -year for year in years)
    discounted_cost = (
        cash.initial_capex + cash.battery_replacement
        / (1 + economics.real_discount_rate) ** economics.battery_replacement_year
        + annuity * (
            cash.annual_fixed_om + economics.price_conversion
            * (summary["purchase_cost_eur"] + summary["battery_degradation_cost_eur"])
        )
    )
    sold = summary["export_mwh"]
    return {
        "size": asdict(result.size), "plant": asdict(plant), **asdict(cash),
        "irr_real": irr, "discounted_payback_years": payback,
        "lcoe_eur_2024_per_mwh_exported": discounted_cost / (annuity * sold) if sold else None,
        "renewables_to_grid_ratio": (plant.pv_mw + plant.wind_mw) / plant.grid_mw,
        "annual_export_mwh": sold, "annual_curtailment_mwh": summary["curtailment_mwh"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/scenario1/scenario1_hourly_inputs_2021.csv")
    parser.add_argument("--economics", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true", help="Reuse a matching completed grid.")
    parser.add_argument("--no-grid-charging", action="store_true")
    parser.add_argument("--equipment-grid", action="store_true", help="Size explicit PV inverters and modular BESS.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.economics is None:
        filename = "economics_equipment.json" if args.equipment_grid else "economics.json"
        args.economics = ROOT / "scenario1" / filename
    if args.output is None:
        folder = "equipment_revision/sizing" if args.equipment_grid else "sizing"
        if args.no_grid_charging:
            folder += "_res_only"
        args.output = ROOT / "results/scenario1" / folder
    economics = Economics(**json.loads(args.economics.read_text(encoding="utf-8")))
    template = Plant(allow_grid_charging=not args.no_grid_charging)
    if args.equipment_grid:
        template = equipment_template(economics, not args.no_grid_charging)
    inputs = load_inputs(args.input)
    if len(inputs.timestamps) != 8760:
        parser.error("Sizing requires a complete 8,760-hour year.")
    args.output.mkdir(parents=True, exist_ok=True)

    coarse = (
        grid([400, 700, 1000], [3, 150, 450], [0, 2.5, 25], [2], [1.2, 1.5, 1.8, 2.1])
        if args.equipment_grid
        else grid([0, 400, 800, 1200], [0, 300, 600, 900], [0, 100, 200, 300], [1, 2, 4])
    )
    manifest = run_manifest(args.input, template, economics)
    manifest["equipment_grid"] = args.equipment_grid
    results = load_previous(args.output, manifest) if args.resume else {}
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        def run_stage(stage, sizes):
            futures = {
                executor.submit(score, inputs, template, economics, size): size
                for size in sorted(sizes - results.keys())
            }
            print(f"{stage}: {len(futures)} candidates", flush=True)
            for index, future in enumerate(as_completed(futures), start=1):
                result = future.result()
                results[result.size] = (stage, result)
                if index % 20 == 0 or index == len(futures):
                    print(f"{stage}: {index}/{len(futures)}", flush=True)

        run_stage("coarse", coarse)
        candidates = [results[size][1] for size in coarse]
        coarse_best = best(candidates)
        coarse_no_storage = best(item for item in candidates if item.size.battery_mw == 0)
        print(f"Coarse winner: {coarse_best.size}", flush=True)
        if args.equipment_grid:
            coarse_with_storage = best(item for item in candidates if item.size.battery_mw > 0)
            run_stage("renewables_refinement", equipment_refinement(coarse_no_storage.size, storage=False))
            run_stage("storage_refinement", equipment_refinement(coarse_with_storage.size, storage=True))
            # Compare modular storage also around the new no-storage optimum.
            renewable_best = best(result for _, result in results.values() if result.size.battery_mw == 0)
            if renewable_best.size.pv_mw != coarse_with_storage.size.pv_mw:
                center = replace(renewable_best.size, battery_mw=2.5, battery_hours=2)
                run_stage("storage_at_renewables_refinement", equipment_refinement(center, storage=True))
        else:
            run_legacy_refinement(run_stage, results, coarse_best, coarse_no_storage)

    candidates = [result for _, result in results.values()]
    write_sizing_outputs(args.output, inputs, template, economics, candidates, results, coarse, manifest)


def run_legacy_refinement(run_stage, results, coarse_best, coarse_no_storage):
    fine_no_storage = {
        size for size in refinement(coarse_no_storage.size) if size.battery_mw == 0
    }
    run_stage("fine", refinement(coarse_best.size) | fine_no_storage)
    candidates = [result for stage, result in results.values() if stage in ("coarse", "fine")]
    no_storage_center = best(item for item in candidates if item.size.battery_mw == 0).size
    pv_steps = [max(0, no_storage_center.pv_mw + step) for step in range(-175, 176, 25)]
    local_wind = (
        [0, 3] if no_storage_center.wind_mw == 0
        else [no_storage_center.wind_mw]
    )
    run_stage("renewables_refinement", grid(pv_steps, local_wind, [0], [1]))

    candidates = [result for stage, result in results.values() if stage != "storage_refinement"]
    local_best = best(candidates).size
    if local_best.battery_mw == 0:
        battery_power = [10, 25, 50]
        durations = [1, 1.5, 2]
    else:
        battery_power = [max(0, local_best.battery_mw + step) for step in (-25, 0, 25)]
        durations = [max(0.5, local_best.battery_hours + step) for step in (-0.5, 0, 0.5)]
    pv_steps = [max(0, local_best.pv_mw + step) for step in (-25, 0, 25)]
    local_wind = [0, 3] if local_best.wind_mw == 0 else [local_best.wind_mw]
    run_stage("storage_refinement", grid(pv_steps, local_wind, battery_power, durations))

def write_sizing_outputs(directory, inputs, template, economics, candidates, results, coarse, manifest):
    winner = best(candidates)
    no_storage = best(item for item in candidates if item.size.battery_mw == 0)
    with_storage = best(item for item in candidates if item.size.battery_mw > 0)
    full_hybrid = best(
        item for item in candidates
        if item.size.pv_mw > 0 and item.size.wind_mw > 0 and item.size.battery_mw > 0
    )
    with (directory / "grid_results.csv").open("w", newline="", encoding="utf-8") as stream:
        fieldnames = [
            "stage", *asdict(winner.size), "pv_inverter_mw", "battery_mwh", "inverter_mw",
            "annual_margin_eur_2021", "mip_gap", *asdict(winner.cash),
        ]
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for item in sorted(candidates, key=lambda item: (-item.cash.npv, item.size)):
            size = item.size
            writer.writerow({
                "stage": results[size][0], **asdict(size),
                "pv_inverter_mw": size.plant(template).pv_inverter_mw,
                "battery_mwh": size.battery_mw * size.battery_hours, "inverter_mw": size.battery_mw,
                "annual_margin_eur_2021": item.annual_margin_eur_2021,
                "mip_gap": item.solver_gap, **asdict(item.cash),
            })

    winner_summary = export_results(directory, inputs, template, economics, winner, "optimal")
    no_storage_summary = export_results(directory, inputs, template, economics, no_storage, "no_storage")
    storage_summary = (
        winner_summary if with_storage == winner
        else export_results(directory, inputs, template, economics, with_storage, "with_storage")
    )
    hybrid_summary = export_results(directory, inputs, template, economics, full_hybrid, "full_hybrid")
    summary = {
        "currency": "constant 2024 EUR",
        "coarse_candidates": len(coarse),
        "total_candidates": len(results),
        "max_candidate_mip_gap": max(item.solver_gap for item in candidates),
        "economics": asdict(economics),
        "equipment_grid": manifest["equipment_grid"],
        "optimal": winner_summary,
        "no_storage": no_storage_summary,
        "with_storage": storage_summary,
        "full_hybrid": hybrid_summary,
        "storage_added_npv": storage_summary["npv"] - no_storage_summary["npv"],
    }
    (directory / "sizing_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (directory / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Grid winner: {winner.size} | NPV EUR {winner_summary['npv']:,.2f}")


if __name__ == "__main__":
    main()
