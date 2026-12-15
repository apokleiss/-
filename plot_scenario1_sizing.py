"""Produce the grid-search figures and results for Scenario 1, Question 4."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from analyze_scenario1_inputs import fmt, write_csv


def plot_overview(directory, rows, summary):
    winner = summary["optimal"]["size"]
    coarse = [row for row in rows if row["stage"] == "coarse"]
    pv = sorted({int(row["pv_mw"]) for row in coarse})
    wind = sorted({int(row["wind_mw"]) for row in coarse})
    npv = np.full((len(wind), len(pv)), -np.inf)
    for row in coarse:
        i = wind.index(int(row["wind_mw"]))
        j = pv.index(int(row["pv_mw"]))
        npv[i, j] = max(npv[i, j], float(row["npv"]) / 1e6)

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    image = left.imshow(npv, origin="lower", cmap="viridis")
    left.set(
        title="Αρχικό πλέγμα · Μέγιστη NPV ανά ζεύγος",
        xlabel="Ισχύς φωτοβολταϊκών (MW)", ylabel="Ισχύς αιολικών (MW)",
        xticks=range(len(pv)), xticklabels=pv, yticks=range(len(wind)), yticklabels=wind,
    )
    for i, j in np.ndindex(npv.shape):
        color = "black" if image.norm(npv[i, j]) > 0.62 else "white"
        left.text(j, i, f"{npv[i, j]:.0f}", color=color, ha="center", va="center")
    fig.colorbar(image, ax=left, label="NPV (εκατ. € 2024)")

    selected = [
        row for row in rows
        if int(row["pv_mw"]) == winner["pv_mw"] and int(row["wind_mw"]) == winner["wind_mw"]
    ]
    power = sorted({float(row["battery_mw"]) for row in selected})
    colors = plt.get_cmap("tab10")
    for index, value in enumerate(power):
        points = sorted(
            (float(row["battery_mwh"]), float(row["npv"]) / 1e6)
            for row in selected if float(row["battery_mw"]) == value
        )
        energies, npvs = zip(*points)
        upper = {energy: max(npv for e, npv in points if e == energy) for energy in energies}
        right.plot(list(upper), list(upper.values()), "o-", color=colors(index), label=f"{value:g} MW")
    right.scatter(
        winner["battery_mw"] * winner["battery_hours"], summary["optimal"]["npv"] / 1e6,
        marker="*", s=190, color="#efaa27", edgecolor="black", zorder=5, label="Βέλτιστο",
    )
    right.set(
        title=f"BESS στα {winner['pv_mw']} MW Φ/Β και {winner['wind_mw']} MW αιολικών",
        xlabel="Ονομαστική ενέργεια BESS (MWh)", ylabel="NPV (εκατ. € 2024)",
    )
    right.grid(alpha=0.25)
    right.legend(title="Ισχύς BESS")
    fig.savefig(directory / "npv_grid.png", dpi=180)
    plt.close(fig)


def plot_capacity_maps(output, rows):
    coarse = [row for row in rows if row["stage"] == "coarse"]
    pv = sorted({int(row["pv_mw"]) for row in coarse})
    wind = sorted({int(row["wind_mw"]) for row in coarse})
    energy_levels = sorted({float(row["battery_mwh"]) for row in coarse})
    # Show up to four evenly spaced coarse energy levels, including both endpoints.
    indices = np.linspace(0, len(energy_levels) - 1, min(4, len(energy_levels)), dtype=int)
    levels = [energy_levels[index] for index in indices]
    best = {}
    for row in coarse:
        key = (float(row["battery_mwh"]), int(row["pv_mw"]), int(row["wind_mw"]))
        if key not in best or float(row["npv"]) > float(best[key]["npv"]):
            best[key] = row
    write_csv(output / "npv_by_capacity.csv",
              ("battery_mwh", "pv_mw", "wind_mw", "best_battery_mw", "best_pv_dc_ac_ratio",
               "npv_eur_2024", "shown_in_figure"),
              ((*key, best[key]["battery_mw"], best[key].get("pv_dc_ac_ratio"),
                best[key]["npv"], key[0] in levels)
               for key in sorted(best)))

    fig, axes = plt.subplots(2, 2, figsize=(10.7, 8.3), layout="constrained")
    values = [float(row["npv"]) / 1e6 for key, row in best.items() if key[0] in levels]
    vmin, vmax = min(values), max(values)
    for axis, level in zip(axes.flat, levels):
        npv = np.full((len(wind), len(pv)), np.nan)
        for i, wind_mw in enumerate(wind):
            for j, pv_mw in enumerate(pv):
                row = best.get((level, pv_mw, wind_mw))
                if row is not None:
                    npv[i, j] = float(row["npv"]) / 1e6
        image = axis.imshow(npv, origin="lower", cmap="viridis", vmin=vmin, vmax=vmax, aspect="auto")
        for i, j in np.ndindex(npv.shape):
            if np.isfinite(npv[i, j]):
                color = "black" if image.norm(npv[i, j]) > 0.62 else "white"
                axis.text(j, i, fmt(npv[i, j], 0), color=color, ha="center", va="center")
        axis.set(title=f"Ενέργεια BESS {fmt(level, 0)} MWh",
                 xticks=range(len(pv)), xticklabels=pv, yticks=range(len(wind)), yticklabels=wind,
                 xlabel="Ισχύς Φ/Β (MW)", ylabel="Ισχύς αιολικών (MW)")
    for axis in list(axes.flat)[len(levels):]:
        axis.set_visible(False)
    fig.colorbar(image, ax=list(axes.flat)[:len(levels)], label="NPV (εκατ. € 2024)")
    fig.suptitle("Αρχικό πλέγμα · Μέγιστη NPV για κάθε ζεύγος Φ/Β και αιολικών")
    fig.savefig(output / "npv_capacity_maps.png", dpi=180)
    plt.close(fig)
    return levels


def plot_hybrid_design(output, rows, hybrid):
    plant = hybrid["plant"]
    selected = [
        row for row in rows
        if int(row["pv_mw"]) == plant["pv_mw"] and int(row["wind_mw"]) == plant["wind_mw"]
        and float(row["battery_mw"]) > 0
        and (not row.get("pv_dc_ac_ratio") or float(row["pv_dc_ac_ratio"]) == hybrid["size"]["pv_dc_ac_ratio"])
    ]
    selected = [
        {**row, "npv": hybrid["npv"]}
        if float(row["battery_mwh"]) == plant["battery_mwh"] and float(row["battery_mw"]) == plant["battery_mw"]
        else row
        for row in selected
    ]
    selected.sort(key=lambda row: (float(row["battery_mw"]), float(row["battery_mwh"])))
    write_csv(output / "npv_hybrid_battery.csv",
              ("pv_mw", "wind_mw", "battery_mw", "battery_mwh", "npv_eur_2024"),
              ((row["pv_mw"], row["wind_mw"], row["battery_mw"], row["battery_mwh"], row["npv"])
               for row in selected))
    fig, axis = plt.subplots(figsize=(8.8, 5.2), layout="constrained")
    for power in sorted({float(row["battery_mw"]) for row in selected}):
        points = [row for row in selected if float(row["battery_mw"]) == power]
        axis.plot([float(row["battery_mwh"]) for row in points],
                  [float(row["npv"]) / 1e6 for row in points], "o-", label=f"BESS {power:g} MW")
    axis.scatter(plant["battery_mwh"], hybrid["npv"] / 1e6, color="#efaa27", marker="*",
                 s=190, edgecolor="black", zorder=5, label="Βέλτιστη πλήρης υβριδική")
    axis.set(title=f"Επίδραση του BESS · {plant['pv_mw']} MW Φ/Β και {plant['wind_mw']} MW αιολικών",
             xlabel="Ονομαστική ενέργεια BESS (MWh)", ylabel="NPV (εκατ. € 2024)")
    axis.legend()
    axis.grid(alpha=0.25)
    fig.savefig(output / "npv_hybrid_battery.png", dpi=180)
    plt.close(fig)


def plot_pv_inverter(output, rows, hybrid):
    plant = hybrid["plant"]
    points = sorted(
        (
            float(row["pv_dc_ac_ratio"]), float(row["pv_inverter_mw"]),
            hybrid["npv"] if float(row["pv_dc_ac_ratio"]) == hybrid["size"]["pv_dc_ac_ratio"] else float(row["npv"]),
        )
        for row in rows
        if int(row["pv_mw"]) == plant["pv_mw"] and int(row["wind_mw"]) == plant["wind_mw"]
        and float(row["battery_mw"]) == plant["battery_mw"]
        and float(row["battery_mwh"]) == plant["battery_mwh"] and row.get("pv_dc_ac_ratio")
    )
    write_csv(output / "npv_pv_inverter.csv", ("pv_dc_ac_ratio", "pv_inverter_mw_ac", "npv_eur_2024"), points)
    ratios, _, npvs = zip(*points)
    fig, axis = plt.subplots(figsize=(8.5, 4.8), layout="constrained")
    axis.plot(ratios, [npv / 1e6 for npv in npvs], "o-", color="#226776")
    axis.scatter(hybrid["size"]["pv_dc_ac_ratio"], hybrid["npv"] / 1e6, color="#efaa27",
                 marker="*", s=190, edgecolor="black", zorder=5, label="Βέλτιστη πλήρης υβριδική")
    axis.set(title="Αντιστροφείς Φ/Β στο βέλτιστο υβριδικό μείγμα",
             xlabel="Λόγος ονομαστικής ισχύος Φ/Β DC προς ισχύ αντιστροφέων AC",
             ylabel="NPV (εκατ. € 2024)")
    axis.legend()
    axis.grid(alpha=0.25)
    fig.savefig(output / "npv_pv_inverter.png", dpi=180)
    plt.close(fig)


def write_report(output, summary, levels):
    hybrid = summary["full_hybrid"]
    plant = hybrid["plant"]
    capacities = [
        ("pv_power", "Ισχύς Φ/Β", plant["pv_mw"], "MW"),
        ("wind_power", "Ισχύς αιολικών", plant["wind_mw"], "MW"),
        ("battery_power", "Ισχύς μπαταρίας", plant["battery_mw"], "MW"),
        ("battery_energy", "Ονομαστική ενέργεια μπαταρίας", plant["battery_mwh"], "MWh"),
        ("battery_inverter", "Ισχύς αντιστροφέα BESS", plant["inverter_mw"], "MW"),
        ("grid_connection", "Όριο σύνδεσης", plant["grid_mw"], "MW"),
        ("res_to_grid_ratio", "Λόγος ισχύος ΑΠΕ προς όριο σύνδεσης", hybrid["renewables_to_grid_ratio"], "×"),
    ]
    equipment = plant.get("pv_inverter_mw") is not None
    if equipment:
        capacities.extend([
            ("pv_inverter", "Συνολική ισχύς αντιστροφέων Φ/Β", plant["pv_inverter_mw"], "MW AC"),
            ("pv_dc_ac_ratio", "Λόγος DC/AC Φ/Β", hybrid["size"]["pv_dc_ac_ratio"], "×"),
        ])
    irr = hybrid["irr_real"]
    metrics = [
        ("NPV", hybrid["npv"], "€ 2024", "Άθροισμα των προεξοφλημένων ταμειακών ροών"),
        ("IRR", 100 * irr if irr is not None else None, "%", "Πραγματικό επιτόκιο που μηδενίζει την NPV"),
        ("DPP", hybrid["discounted_payback_years"], "έτη", "Χρόνος προεξοφλημένης αποπληρωμής"),
        ("LCOE", hybrid["lcoe_eur_2024_per_mwh_exported"], "€ 2024/MWh",
         "Παρούσα αξία κόστους ανά προεξοφλημένη MWh ακαθάριστης εξαγωγής"),
    ]
    write_csv(output / "optimal_sizes.csv", ("metric", "description", "value", "unit"), capacities)
    write_csv(output / "financial_indicators.csv", ("metric", "value", "unit", "definition"), metrics)

    lines = [
        "# Σενάριο 1 · Ερώτημα 4 — Βέλτιστη διαστασιολόγηση",
        "",
        f"Βέλτιστη πλήρης υβριδική λύση μέσα στις {summary['total_candidates']} υποψηφιότητες του "
        "[grid search](../grid_results.csv). Η επιλογή απαιτεί θετική ισχύ Φ/Β, αιολικών και BESS.",
        "", "| Μέγεθος | Τιμή |", "|---|---:|",
    ]
    lines.extend(f"| {description} | {fmt(value, 2 if value % 1 else 0)} {unit} |"
                 for key, description, value, unit in capacities)
    lines.extend(["", "| Δείκτης | Τιμή | Ορισμός |", "|---|---:|---|"])
    for metric, value, unit, definition in metrics:
        display = f"{fmt(value)} {unit}" if value is not None else "—"
        lines.append(f"| {metric} | {display} | {definition} |")

    economics = summary["economics"]
    ratio = hybrid["renewables_to_grid_ratio"]
    lines.extend([
        "",
        f"Ο λόγος ΑΠΕ προς σύνδεση είναι ({plant['pv_mw']} + {plant['wind_mw']}) / {plant['grid_mw']:g} "
        f"= {fmt(ratio)}. Η εγκατεστημένη ισχύς ΑΠΕ υπερβαίνει το όριο σύνδεσης κατά {fmt((ratio - 1) * 100)}%. "
        "Η υπερδιαστασιολόγηση επιτρέπει μεγαλύτερη παραγωγή σε ώρες χαμηλού συντελεστή. "
        "Σε ώρες υψηλής ταυτόχρονης παραγωγής, η εξαγωγή περιορίζεται από το σημείο σύνδεσης και "
        "τυχόν πλεόνασμα φορτίζει το BESS ή περικόπτεται.",
        "",
        f"Η αποτίμηση χρησιμοποιεί {economics['lifetime_years']} έτη και πραγματικό επιτόκιο "
        f"{fmt(100 * economics['real_discount_rate'], 0)}%, με επανάληψη της λειτουργίας του 2021. "
        "Το LCOE περιλαμβάνει τα κόστη επένδυσης και λειτουργίας του αντίστοιχου μοντέλου. "
        "Η ισχύς του αντιστροφέα BESS επιλέγεται μαζί με την ισχύ της μπαταρίας. "
        + ("Το CAPEX και το clipping των αντιστροφέων Φ/Β υπολογίζονται χωριστά." if equipment
           else "Η μετατροπή Φ/Β ενσωματώνεται στην παραδοχή του κόστους και της χρονοσειράς τους."),
        "",
        "## Διαγράμματα και πίνακες",
        "",
        f"- [Χάρτες NPV του αρχικού πλέγματος](npv_capacity_maps.png) για ενέργεια BESS "
        f"{', '.join(fmt(level, 0) for level in levels)} MWh. Κάθε κελί δείχνει τη μέγιστη NPV μεταξύ "
        "των ισχύων BESS και των διαθέσιμων λόγων DC/AC για την αντίστοιχη ενέργεια και το ζεύγος ΑΠΕ. "
        "[Πίνακας όλων των επιπέδων ενέργειας](npv_by_capacity.csv)",
        "- [NPV ως προς την ενέργεια BESS στο βέλτιστο υβριδικό μείγμα](npv_hybrid_battery.png). "
        "[Σημεία του διαγράμματος](npv_hybrid_battery.csv)",
        "- [Βέλτιστα μεγέθη](optimal_sizes.csv) · [Οικονομικοί δείκτες](financial_indicators.csv) · "
        "[Ετήσιες ταμειακές ροές](../full_hybrid/cash_flows.csv)",
        "",
    ])
    if equipment:
        lines.extend(["- [NPV ανά λόγο DC/AC](npv_pv_inverter.png) · [Δεδομένα](npv_pv_inverter.csv)", ""])
    report = "\n".join(lines)
    (output / "summary.md").write_text(report, encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", nargs="?", type=Path,
        default=Path(__file__).resolve().parent / "results/scenario1/sizing",
    )
    directory = parser.parse_args().directory
    with (directory / "grid_results.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    summary = json.loads((directory / "sizing_summary.json").read_text(encoding="utf-8"))
    output = directory / "question_4"
    output.mkdir(parents=True, exist_ok=True)
    plot_overview(directory, rows, summary)
    levels = plot_capacity_maps(output, rows)
    plot_hybrid_design(output, rows, summary["full_hybrid"])
    if summary["full_hybrid"]["plant"].get("pv_inverter_mw") is not None:
        plot_pv_inverter(output, rows, summary["full_hybrid"])
    print(write_report(output, summary, levels))
    print(f"Φάκελος αποτελεσμάτων {output.resolve()}")


if __name__ == "__main__":
    main()
