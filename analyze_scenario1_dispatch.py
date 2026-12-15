"""Reproduce the weekly dispatch and annual indicators for Scenario 1, Question 3."""

import argparse
import csv
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

from analyze_scenario1_inputs import SEASONS, fmt, write_csv


ROOT = Path(__file__).resolve().parent
SLUGS = ("winter", "spring", "summer", "autumn")
PRICE = "price_eur_per_mwh"
PV = "pv_available_mw"
WIND = "wind_available_mw"
CHARGE = "battery_charge_mw"
DISCHARGE = "battery_discharge_mw"
SOC = "soc_end_mwh"
IMPORT = "grid_import_mw"
EXPORT = "grid_export_mw"
CURTAILMENT = "curtailment_mw"


def read_dispatch(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    utc = [datetime.fromisoformat(row["timestamp_utc"]) for row in rows]
    start = datetime(2021, 1, 1, tzinfo=timezone.utc)
    if len(utc) != 8760 or any(time != start + timedelta(hours=i) for i, time in enumerate(utc)):
        raise ValueError("Expected 8,760 consecutive UTC hours for 2021.")
    berlin = ZoneInfo("Europe/Berlin")
    local = [time.astimezone(berlin) for time in utc]
    columns = (PRICE, PV, WIND, CHARGE, DISCHARGE, SOC, IMPORT, EXPORT, CURTAILMENT)
    if "pv_inverter_clipping_mw" in rows[0]:
        columns += ("pv_inverter_clipping_mw",)
    data = {key: np.array([float(row[key]) for row in rows]) for key in columns}
    if any(not np.all(np.isfinite(values)) for values in data.values()):
        raise ValueError("The hourly output contains non-finite values.")
    balance = data[PV] + data[WIND] + data[DISCHARGE] + data[IMPORT]
    uses = data[EXPORT] + data[CHARGE] + data[CURTAILMENT]
    if not np.allclose(balance, uses, rtol=0, atol=1e-6):
        raise ValueError("The hourly power balance does not close.")
    return rows, local, data


def representative_weeks(times, data, output):
    candidates = [[] for _ in SEASONS]
    for first, start in enumerate(times):
        if start.weekday() != 0 or start.hour != 0 or first + 168 > len(times):
            continue
        week = slice(first, first + 168)
        expected_end = start.replace(tzinfo=None) + timedelta(hours=167)
        end = times[week][-1]
        season = (start.month % 12) // 3
        if end.replace(tzinfo=None) != expected_end or (end.month % 12) // 3 != season:
            continue
        prices = data[PRICE][week].reshape(7, 24)
        features = [data[PV][week].mean(), data[WIND][week].mean(),
                    prices.mean(), np.ptp(prices, axis=1).mean()]
        candidates[season].append((week, start, end, features))

    selected, selection_rows = [], []
    for season, weeks in enumerate(candidates):
        features = np.array([week[3] for week in weeks])
        deviation = features.std(axis=0)
        normalized = np.divide(features - features.mean(axis=0), deviation,
                               out=np.zeros_like(features), where=deviation > 0)
        scores = np.linalg.norm(normalized, axis=1)
        best = int(scores.argmin())
        selected.append(weeks[best])
        for i, ((_, start, end, metrics), score) in enumerate(zip(weeks, scores)):
            selection_rows.append((SEASONS[season], start.date(), end.date(), *metrics, score, i == best))
    write_csv(output / "week_selection.csv",
              ("season", "local_monday", "local_sunday", "mean_pv_mw", "mean_wind_mw",
               "mean_price_eur_per_mwh", "mean_daily_price_range_eur_per_mwh", "distance", "selected"),
              selection_rows)
    return selected


def annual_analysis(output, data, plant):
    price, pv, wind = (data[key] for key in (PRICE, PV, WIND))
    charge, discharge, imports, exports, curtailed = (
        data[key] for key in (CHARGE, DISCHARGE, IMPORT, EXPORT, CURTAILMENT)
    )
    available = pv + wind
    direct_res_export = np.maximum(exports - discharge, 0)
    pv_share = np.divide(pv, available, out=np.zeros_like(pv), where=available > 0)
    pv_export = pv_share * direct_res_export
    wind_export = direct_res_export - pv_export
    if not np.allclose(pv_export + wind_export + discharge, exports, rtol=0, atol=1e-6):
        raise ValueError("The export attribution does not close.")
    baseload = float(price.mean())
    captures = []
    for label, flow in (("PV", pv_export), ("wind", wind_export), ("BESS", discharge)):
        energy, revenue = float(flow.sum()), float(price @ flow)
        captured_price = revenue / energy if energy > 0 else None
        ratio = captured_price / baseload if captured_price is not None and baseload else None
        captures.append((label, energy, revenue, captured_price, baseload, ratio))
    write_csv(output / "captured_prices.csv",
              ("technology", "export_mwh", "allocated_revenue_eur", "captured_price_eur_per_mwh",
               "baseload_eur_per_mwh", "capture_ratio"), captures)

    # With the same PV and wind and no BESS, the one-hour optimum is separable.
    # At zero price choose the optimal solution with the smallest curtailment.
    limit = plant["grid_mw"]
    reference_export = np.where(price >= 0, np.minimum(available, limit), 0.0)
    reference_curtailment = float((available - reference_export).sum())
    saturated = np.isclose(exports, limit, rtol=0, atol=1e-6)
    battery_energy = plant["battery_mwh"]
    indicators = {
        "available_res": (float(available.sum()), "MWh", "sum(PV + wind)"),
        "grid_export": (float(exports.sum()), "MWh", "sum(grid export)"),
        "curtailment": (float(curtailed.sum()), "MWh", "sum(curtailment)"),
        "curtailment_share": (100 * curtailed.sum() / available.sum(), "%", "100 × curtailment / available RES"),
        "grid_charging": (float(imports.sum()), "MWh", "sum(grid import)"),
        "onsite_charging": (float((charge - imports).sum()), "MWh", "sum(charge − grid import)"),
        "battery_charge": (float(charge.sum()), "MWh", "sum(AC charge)"),
        "battery_discharge": (float(discharge.sum()), "MWh", "sum(AC discharge)"),
        "battery_equivalent_full_cycles": (
            float(discharge.sum()) / (plant["discharge_efficiency"] * battery_energy) if battery_energy else 0.0,
            "cycles", "AC discharge / (discharge efficiency × nominal BESS energy)"),
        "average_baseload_price": (baseload, "EUR/MWh", "mean(hourly day-ahead price)"),
        "curtailment_negative_prices": (float(curtailed[price < 0].sum()), "MWh", "sum(curtailment where price < 0)"),
        "curtailment_positive_prices_poi_at_limit": (
            float(curtailed[(price > 0) & saturated].sum()), "MWh",
            "sum(curtailment where price > 0 and export is at the POI limit)"),
        "reference_curtailment_same_res_no_bess": (reference_curtailment, "MWh", "sum(available RES − reference export)"),
        "curtailment_reduction_same_res": (reference_curtailment - float(curtailed.sum()), "MWh",
                                          "reference curtailment − full hybrid curtailment"),
    }
    if "pv_inverter_clipping_mw" in data:
        indicators["pv_clipping"] = (float(data["pv_inverter_clipping_mw"].sum()), "MWh",
                                     "sum(PV power before inverter limit − available PV AC power)")
    write_csv(output / "annual_indicators.csv", ("indicator", "value", "unit", "calculation"),
              ((key, *row) for key, row in indicators.items()))
    return indicators, captures


def plot_week(path, label, times, data, week, plant):
    hourly_starts = times[week]
    x = [*hourly_starts, hourly_starts[-1] + timedelta(hours=1)]

    def hourly_step(axis, column, sign=1, **style):
        values = data[column][week] * sign
        return axis.step(x, np.r_[values, values[-1]], where="post", **style)

    fig, (price, generation, battery, soc) = plt.subplots(
        4, 1, figsize=(13.2, 9.2), sharex=True, layout="constrained"
    )
    hourly_step(price, PRICE, color="#3c507a")
    price.axhline(0, color="#797979", lw=0.8)
    price.set_ylabel("Τιμή (€/MWh)")

    gen_lines = [
        hourly_step(generation, PV, label="Διαθέσιμα Φ/Β", color="#a45b0a")[0],
        hourly_step(generation, EXPORT, label="Εξαγωγή", color="#226776")[0],
        hourly_step(generation, CURTAILMENT, label="Περικοπές", color="#9d4160")[0],
        generation.axhline(plant["grid_mw"], linestyle=":", color="#5e6267", label="Όριο εξαγωγής"),
    ]
    wind_axis = generation.twinx()
    gen_lines.extend(hourly_step(wind_axis, WIND, lw=1.1, linestyle="--",
                                 label="Διαθέσιμα αιολικά (δεξιά)", color="#555b73"))
    wind_axis.set_ylim(0, plant["wind_mw"] * 1.12)
    wind_axis.set_ylabel("Αιολικά (MW)")
    generation.set_ylabel("Ισχύς (MW)")
    generation.legend(handles=gen_lines, loc="upper center", bbox_to_anchor=(0.5, 1.22), ncols=5)

    hourly_step(battery, DISCHARGE, label="Εκφόρτιση", color="#226776")
    hourly_step(battery, CHARGE, sign=-1, label="Φόρτιση", color="#a45b0a")
    hourly_step(battery, IMPORT, sign=-1, label="Εισαγωγή δικτύου", linestyle="--", color="#693a83")
    battery.axhline(0, color="#797979", lw=0.8)
    battery.set_ylabel("Ισχύς BESS (MW)")
    battery.legend(loc="upper center", bbox_to_anchor=(0.5, 1.22), ncols=3)

    energy = plant["battery_mwh"]
    initial_soc = data[SOC][week.start - 1] if week.start else energy * plant["initial_soc_fraction"]
    soc.step(x, np.r_[initial_soc, data[SOC][week]], where="post", color="#26774b")
    for fraction in (plant["soc_min_fraction"], plant["soc_max_fraction"]):
        soc.axhline(energy * fraction, linestyle=":", color="#5e6267", lw=0.9)
    soc.set_ylim(0, energy * 1.05)
    soc.set_ylabel("SOC (MWh)")
    soc.set_xlabel("Ημέρα · τοπική ώρα Γερμανίας")
    berlin = ZoneInfo("Europe/Berlin")
    soc.xaxis.set_major_locator(mdates.DayLocator(tz=berlin))
    soc.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m", tz=berlin))
    axes = (price, generation, battery, soc)
    for axis in axes:
        axis.grid(alpha=0.22)
        axis.margins(x=0)
    fig.suptitle(f"{label} · {hourly_starts[0]:%d/%m}–{hourly_starts[-1]:%d/%m/%Y} · Πλήρης υβριδική λύση")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def write_summary(output, plant, data, selected, indicators, captures):
    labels = [
        ("Διαθέσιμη παραγωγή ΑΠΕ", "available_res"),
        ("Ετήσια εξαγωγή", "grid_export"),
        ("Περικοπές", "curtailment"),
        ("Περικοπές ως προς τη διαθέσιμη παραγωγή", "curtailment_share"),
        ("Φόρτιση από το δίκτυο", "grid_charging"),
        ("Φόρτιση από επιτόπιες ΑΠΕ", "onsite_charging"),
        ("Συνολική φόρτιση στην πλευρά AC", "battery_charge"),
        ("Συνολική εκφόρτιση στην πλευρά AC", "battery_discharge"),
        ("Ισοδύναμοι πλήρεις κύκλοι (ονομαστική χωρητικότητα)", "battery_equivalent_full_cycles"),
        ("Μέση τιμή baseload", "average_baseload_price"),
    ]
    if "pv_clipping" in indicators:
        labels.insert(1, ("Φωτοβολταϊκό clipping πριν από το AC ισοζύγιο", "pv_clipping"))
    text = [
        "# Σενάριο 1 · Ερώτημα 3 — Ωριαία λειτουργία",
        "",
        f"Πλήρης υβριδική λύση με {plant['pv_mw']} MW Φ/Β, {plant['wind_mw']} MW αιολικών και BESS "
        f"{plant['battery_mw']} MW / {plant['battery_mwh']} MWh. Οι δείκτες υπολογίζονται από τις "
        "8.760 ώρες UTC της [ωριαίας λύσης](../sizing/full_hybrid/dispatch_hourly.csv).",
        "",
        "## Ετήσιοι δείκτες",
        "",
        "| Μέγεθος | Τιμή |",
        "|---|---:|",
    ]
    units = {"cycles": "κύκλοι", "EUR/MWh": "€/MWh"}
    for label, key in labels:
        value, unit, _ = indicators[key]
        text.append(f"| {label} | {fmt(value)} {units.get(unit, unit)} |")
    text.extend([
        "",
        "Οι κύκλοι υπολογίζονται ως η ενέργεια που αφαιρέθηκε από την μπαταρία "
        "(εκφόρτιση AC / απόδοση εκφόρτισης) προς την ονομαστική χωρητικότητα.",
        "",
        "## Τιμές σύλληψης",
        "",
        "| Τεχνολογία | Εξαγωγή (MWh) | Τιμή σύλληψης (€/MWh) | Ποσοστό της τιμής baseload |",
        "|---|---:|---:|---:|",
    ])
    names = {"PV": "Φ/Β", "wind": "Αιολικά", "BESS": "BESS"}
    text.extend(f"| {names[name]} | {fmt(energy)} | {fmt(capture)} | {fmt(100 * ratio)}% |"
                for name, energy, _, capture, _, ratio in captures)
    text.extend([
        "",
        "Κάθε τιμή σύλληψης είναι ο σταθμισμένος μέσος της ωριαίας τιμής με βάρος την αντίστοιχη "
        "εξαγωγή. Η εκφόρτιση στην πλευρά AC αποδίδεται στο BESS. "
        "Η υπόλοιπη εξαγωγή χωρίζεται σε Φ/Β και αιολικά αναλογικά με τη διαθέσιμη ωριαία παραγωγή τους. "
        "Αυτός είναι κανόνας κατανομής εκ των υστέρων, επειδή το MILP εξάγει συνολική περικοπή. "
        "Η τιμή σύλληψης BESS μετρά τα ακαθάριστα έσοδα πώλησης ανά MWh εκφόρτισης.",
        "",
        "## Τέσσερις αντιπροσωπευτικές εβδομάδες",
        "",
        "Για κάθε εποχή εξετάζονται πλήρεις εβδομάδες Δευτέρα–Κυριακή, με 168 διαδοχικές ώρες "
        "και χωρίς αλλαγή τοπικής ώρας μέσα στην εβδομάδα. Επιλέγεται η μικρότερη απόσταση από τις "
        "μέσες τιμές των υποψήφιων εβδομάδων ως προς τη διαθέσιμη ισχύ Φ/Β και αιολικών, "
        "τη μέση τιμή και το μέσο ημερήσιο εύρος τιμής. Τα τέσσερα χαρακτηριστικά τυποποιούνται ανά εποχή. "
        "Το [CSV επιλογής](week_selection.csv) εμφανίζει τα χαρακτηριστικά και την απόσταση κάθε υποψηφίου. "
        "Στα διαγράμματα, η φόρτιση και η εισαγωγή σχεδιάζονται με αρνητικό πρόσημο και το SOC "
        "ενημερώνεται στο τέλος κάθε ώρας.",
        "",
        "| Εποχή | Ημερομηνίες | Φόρτιση (MWh) | Εκφόρτιση (MWh) | Περικοπές (MWh) | Αρχεία |",
        "|---|---|---:|---:|---:|---|",
    ])
    for label, slug, (week, start, end, _) in zip(SEASONS, SLUGS, selected):
        text.append(f"| {label} | {start:%d/%m}–{end:%d/%m/%Y} | {fmt(data[CHARGE][week].sum())} | "
                    f"{fmt(data[DISCHARGE][week].sum())} | {fmt(data[CURTAILMENT][week].sum())} | "
                    f"[Διάγραμμα](weeks/{slug}.png) · [Ωριαίο CSV](weeks/{slug}.csv) |")
    negative = indicators["curtailment_negative_prices"][0]
    congested = indicators["curtailment_positive_prices_poi_at_limit"][0]
    reduction = indicators["curtailment_reduction_same_res"][0]
    grid_capture = float(data[PRICE] @ data[IMPORT] / data[IMPORT].sum())
    text.extend([
        "",
        "## Ερμηνεία λειτουργίας",
        "",
        f"Η μέση τιμή των εισαγωγών για φόρτιση ήταν {fmt(grid_capture)} €/MWh "
        f"και η τιμή σύλληψης της εκφόρτισης {fmt(captures[-1][3])} €/MWh. "
        "Η διαφορά αποτυπώνει την επιλογή ωρών αγοράς και πώλησης. Για τον υπολογισμό του καθαρού "
        "λειτουργικού περιθωρίου συνυπολογίζονται επίσης οι απώλειες, η αξία της ενέργειας ΑΠΕ που φορτίζει "
        "την μπαταρία και το κόστος φθοράς.",
        "",
        f"Από τις συνολικές περικοπές, {fmt(congested)} MWh συνέπεσαν με θετική τιμή και "
        f"εξαγωγή στο όριο του δικτύου, ενώ {fmt(negative)} MWh συνέπεσαν με αρνητική τιμή. "
        f"Η διαφορά περικοπών είναι {fmt(reduction)} MWh έναντι της ωριαίας λειτουργίας "
        "με τα ίδια μεγέθη Φ/Β και αιολικών και μηδενική αποθήκευση. Σε αυτό το σημείο αναφοράς "
        "εξάγεται η διαθέσιμη παραγωγή έως το όριο δικτύου όταν η τιμή είναι θετική ή μηδέν. "
        "Σε αρνητική τιμή η εξαγωγή μηδενίζεται.",
        "",
    ])
    if "pv_clipping" in indicators:
        text.extend([
            "Το clipping υπολογίζεται πριν από το AC ισοζύγιο λόγω της ονομαστικής ισχύος των αντιστροφέων Φ/Β. "
            "Οι περικοπές του MILP και το ποσοστό τους αναφέρονται στη διαθέσιμη παραγωγή μετά το clipping.",
            "",
        ])
    summary = "\n".join(text)
    (output / "summary.md").write_text(summary, encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dispatch", type=Path, default=ROOT / "results/scenario1/sizing/full_hybrid")
    parser.add_argument("--output", type=Path, default=ROOT / "results/scenario1/dispatch_analysis")
    args = parser.parse_args()
    rows, times, data = read_dispatch(args.dispatch / "dispatch_hourly.csv")
    dispatch_summary = json.loads((args.dispatch / "summary.json").read_text(encoding="utf-8"))
    plant = dispatch_summary["plant"]
    if min(plant["pv_mw"], plant["wind_mw"], plant["battery_mwh"]) <= 0:
        parser.error("Expected the full hybrid solution with PV, wind and BESS.")
    weeks = args.output / "weeks"
    weeks.mkdir(parents=True, exist_ok=True)
    selected = representative_weeks(times, data, args.output)
    indicators, captures = annual_analysis(args.output, data, plant)
    for label, slug, (week, _, _, _) in zip(SEASONS, SLUGS, selected):
        write_csv(weeks / f"{slug}.csv", rows[0], (row.values() for row in rows[week]))
        plot_week(weeks / f"{slug}.png", label, times, data, week, plant)
    report = write_summary(args.output, plant, data, selected, indicators, captures)
    print(report)
    print(f"Φάκελος αποτελεσμάτων {args.output.resolve()}")


if __name__ == "__main__":
    main()
