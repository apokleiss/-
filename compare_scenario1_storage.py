"""Re-size Scenario 1 without BESS and compare it with the full hybrid."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from analyze_scenario1_dispatch import annual_analysis, read_dispatch
from analyze_scenario1_inputs import fmt, write_csv
from scenario1.dispatch import Plant, load_inputs
from scenario1.economics import Economics
from size_scenario1 import ROOT, Size, best, export_results, score


def search_without_storage(sizing, inputs, template, economics, output):
    with (sizing / "grid_results.csv").open(newline="", encoding="utf-8") as stream:
        designs = {
            Size(int(row["pv_mw"]), int(row["wind_mw"]), 0, 0,
                 float(row["pv_dc_ac_ratio"]) if row.get("pv_dc_ac_ratio") else None)
            for row in csv.DictReader(stream)
            if int(row["pv_mw"]) > 0 and int(row["wind_mw"]) > 0
        }
    candidates = [
        score(inputs, template, economics, size)
        for size in sorted(designs)
    ]
    winner = best(candidates)
    write_csv(
        output / "grid_without_bess.csv",
        ("pv_mw", "wind_mw", "pv_dc_ac_ratio", "pv_inverter_mw", "battery_mw", "battery_mwh", "npv_eur_2024",
         "initial_capex_eur_2024", "annual_operating_margin_eur_2024",
         "annual_fixed_om_eur_2024", "mip_gap", "selected"),
        ((item.size.pv_mw, item.size.wind_mw, item.size.pv_dc_ac_ratio, item.size.plant(template).pv_inverter_mw,
          0, 0, item.cash.npv, item.cash.initial_capex,
          item.cash.annual_operating_margin, item.cash.annual_fixed_om, item.solver_gap, item == winner)
         for item in sorted(candidates, key=lambda item: (-item.cash.npv, item.size))),
    )
    return winner, len(candidates)


def comparison_metrics(hybrid, without_bess, hybrid_annual, without_annual, hybrid_capture, without_capture):
    with_plant, without_plant = hybrid["plant"], without_bess["plant"]
    table = []
    for key, label, unit in (
        ("pv_mw", "Εγκατεστημένα Φ/Β", "MW"),
        ("wind_mw", "Εγκατεστημένα αιολικά", "MW"),
        ("battery_mw", "Ισχύς BESS", "MW"),
        ("battery_mwh", "Χωρητικότητα BESS", "MWh"),
    ):
        table.append((key, label, unit, with_plant[key], without_plant[key]))
    if with_plant.get("pv_inverter_mw") is not None:
        table.append(("pv_inverter_mw", "Ισχύς αντιστροφέων Φ/Β", "MW AC",
                      with_plant["pv_inverter_mw"], without_plant["pv_inverter_mw"]))
        table.append(("pv_clipping", "Απώλειες clipping Φ/Β", "MWh",
                      hybrid_annual["pv_clipping"][0], without_annual["pv_clipping"][0]))
    with_pv_share = 100 * with_plant["pv_mw"] / (with_plant["pv_mw"] + with_plant["wind_mw"])
    without_pv_share = 100 * without_plant["pv_mw"] / (without_plant["pv_mw"] + without_plant["wind_mw"])
    table.extend([
        ("pv_share", "Μερίδιο Φ/Β στην εγκατεστημένη ισχύ ΑΠΕ", "%", with_pv_share, without_pv_share),
        ("wind_share", "Μερίδιο αιολικών στην εγκατεστημένη ισχύ ΑΠΕ",
         "%", 100 - with_pv_share, 100 - without_pv_share),
    ])
    for key, label in (
        ("available_res", "Διαθέσιμη παραγωγή ΑΠΕ"),
        ("grid_export", "Εξαγωγή ενέργειας"),
        ("curtailment", "Περικοπές"),
        ("curtailment_share", "Περικοπές επί της διαθέσιμης παραγωγής"),
    ):
        table.append((key, label, hybrid_annual[key][1], hybrid_annual[key][0], without_annual[key][0]))
    for with_row, without_row in zip(hybrid_capture, without_capture, strict=True):
        labels = {"PV": "Τιμή σύλληψης Φ/Β", "wind": "Τιμή σύλληψης αιολικών", "BESS": "Τιμή σύλληψης BESS"}
        table.append((f"captured_price_{with_row[0]}", labels[with_row[0]], "€/MWh", with_row[3], without_row[3]))
    table.extend([
        ("baseload", "Μέση τιμή baseload", "€/MWh", hybrid_annual["average_baseload_price"][0],
         without_annual["average_baseload_price"][0]),
        ("npv", "Καθαρή παρούσα αξία (NPV)", "€ 2024", hybrid["npv"], without_bess["npv"]),
    ])
    return table


def write_comparison(output, table, count, hybrid, without_bess):
    def difference(with_bess, without):
        return with_bess - without if with_bess is not None and without is not None else None

    write_csv(
        output / "comparison.csv",
        ("metric", "description", "unit", "full_hybrid", "without_bess", "full_hybrid_minus_without_bess", "delta_unit"),
        ((*row, difference(row[3], row[4]), "ποσοστιαίες μονάδες" if row[2] == "%" else row[2])
         for row in table),
    )
    lines = [
        "# Σενάριο 1 · Ερώτημα 5 — Αξία της αποθήκευσης",
        "",
        f"Επανεπιλύθηκαν {count} μοναδικές διαστασιολογήσεις με θετική ισχύ Φ/Β και αιολικών "
        "και μηδενική ισχύ και χωρητικότητα BESS. Οι ισχείς ΑΠΕ και οι επιλογές αντιστροφέων "
        "προέρχονται από το πλέγμα του Ερωτήματος 4. "
        "Η αποτίμηση χρησιμοποιεί τα ίδια δεδομένα του 2021, το ίδιο όριο σύνδεσης και τις ίδιες "
        "οικονομικές παραδοχές. [Πλέγμα χωρίς BESS](grid_without_bess.csv)",
        "",
        "| Μέγεθος | Πλήρης υβριδική λύση | Χωρίς BESS | Διαφορά (με BESS − χωρίς BESS) |",
        "|---|---:|---:|---:|",
    ]
    for _, label, unit, with_bess, without in table:
        delta = difference(with_bess, without)
        with_text = f"{fmt(with_bess)} {unit}" if with_bess is not None else "—"
        without_text = f"{fmt(without)} {unit}" if without is not None else "—"
        delta_unit = "π.μ." if unit == "%" else unit
        delta_text = f"{fmt(round(delta, 2) or 0)} {delta_unit}" if delta is not None else "—"
        lines.append(f"| {label} | {with_text} | {without_text} | {delta_text} |")

    with_mix = (hybrid["plant"]["pv_mw"], hybrid["plant"]["wind_mw"])
    without_mix = (without_bess["plant"]["pv_mw"], without_bess["plant"]["wind_mw"])
    if with_mix == without_mix:
        mix_comment = (f"Και οι δύο βελτιστοποιήσεις επιλέγουν {with_mix[0]:g} MW Φ/Β "
                       f"και {with_mix[1]:g} MW αιολικών.")
    else:
        mix_comment = (f"Η λύση με BESS επιλέγει {with_mix[0]:g} MW Φ/Β και {with_mix[1]:g} MW αιολικών, "
                       f"ενώ η λύση χωρίς BESS επιλέγει {without_mix[0]:g} MW Φ/Β και {without_mix[1]:g} MW αιολικών.")
    curtailment_reduction = without_bess["annual_curtailment_mwh"] - hybrid["annual_curtailment_mwh"]
    delta_npv = hybrid["npv"] - without_bess["npv"]
    delta_margin = hybrid["annual_operating_margin"] - without_bess["annual_operating_margin"]
    delta_capex = hybrid["initial_capex"] - without_bess["initial_capex"]
    lines.extend([
        "",
        "## Ερμηνεία",
        "",
        mix_comment,
        f"Οι περικοπές χωρίς BESS μείον τις περικοπές με BESS δίνουν {fmt(curtailment_reduction)} MWh. "
        f"Η αξία της αποθήκευσης, μετρημένη ως NPV της πλήρους υβριδικής λύσης μείον την NPV χωρίς BESS, "
        f"είναι {fmt(delta_npv)} € 2024.",
        "",
        f"Η μεταβολή του ετήσιου λειτουργικού περιθωρίου με το BESS είναι {fmt(delta_margin)} € 2024/έτος "
        f"και η μεταβολή του αρχικού CAPEX είναι {fmt(delta_capex)} € 2024. Η NPV ενσωματώνει επιπλέον "
        "τη σταθερή συντήρηση και τη σύμβαση μοντελοποίησης της φθοράς.",
        "",
        "Στις ώρες μηδενικής τιμής, η λύση χωρίς BESS επιλέγει τη μέγιστη εφικτή εξαγωγή. "
        "Αυτό δίνει τις ελάχιστες περικοπές μεταξύ οικονομικά ισοδύναμων λύσεων και συμφωνεί "
        "με το σημείο αναφοράς του Ερωτήματος 3.",
        "",
        "Οι τιμές σύλληψης είναι οι σταθμισμένοι μέσοι της τιμής με βάρος την αντίστοιχη ωριαία εξαγωγή. "
        "Η εκφόρτιση αποδίδεται στο BESS. Η υπόλοιπη εξαγωγή αποδίδεται ανά ώρα σε Φ/Β και αιολικά "
        "ανάλογα με τη διαθέσιμη παραγωγή τους. Το σύμβολο «—» δηλώνει δείκτη χωρίς εφαρμογή.",
        "",
        "- [Πίνακας σύγκρισης](comparison.csv) · [Πλέγμα χωρίς BESS](grid_without_bess.csv)",
        "- [Ωριαία λειτουργία χωρίς BESS](without_bess/dispatch_hourly.csv) · "
        "[Τιμές σύλληψης χωρίς BESS](without_bess/captured_prices.csv) · "
        "[Τιμές σύλληψης πλήρους υβριδικού](full_hybrid/captured_prices.csv)",
        "- [Ταμειακές ροές χωρίς BESS](without_bess/cash_flows.csv)",
        "",
    ])
    report = "\n".join(lines)
    (output / "summary.md").write_text(report, encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizing", type=Path, default=ROOT / "results/scenario1/sizing")
    parser.add_argument("--input", type=Path, default=ROOT / "data/scenario1/scenario1_hourly_inputs_2021.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results/scenario1/storage_comparison")
    args = parser.parse_args()
    sizing_summary = json.loads((args.sizing / "sizing_summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((args.sizing / "run_manifest.json").read_text(encoding="utf-8"))
    if hashlib.sha256(args.input.read_bytes()).hexdigest() != manifest["input_sha256"]:
        parser.error("The hourly inputs differ from those of the full-hybrid grid search.")
    inputs = load_inputs(args.input)
    economics = Economics(**sizing_summary["economics"])
    hybrid = sizing_summary["full_hybrid"]
    template = Plant(**hybrid["plant"])

    args.output.mkdir(parents=True, exist_ok=True)
    winner, count = search_without_storage(args.sizing, inputs, template, economics, args.output)
    without_bess = export_results(
        args.output, inputs, template, economics, winner, "without_bess", prefer_zero_price_export=True,
    )
    hybrid_output = args.output / "full_hybrid"
    hybrid_output.mkdir(exist_ok=True)
    _, _, hybrid_data = read_dispatch(args.sizing / "full_hybrid" / "dispatch_hourly.csv")
    _, _, without_data = read_dispatch(args.output / "without_bess" / "dispatch_hourly.csv")
    hybrid_annual, hybrid_capture = annual_analysis(hybrid_output, hybrid_data, hybrid["plant"])
    without_annual, without_capture = annual_analysis(args.output / "without_bess", without_data, without_bess["plant"])
    table = comparison_metrics(hybrid, without_bess, hybrid_annual, without_annual, hybrid_capture, without_capture)
    print(write_comparison(args.output, table, count, hybrid, without_bess))
    print(f"Φάκελος αποτελεσμάτων {args.output.resolve()}")


if __name__ == "__main__":
    main()
