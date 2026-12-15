"""Reproduce the tables and figures for Scenario 1, Question 1."""

import argparse
import csv
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib.pyplot as plt
import numpy as np

from scenario1.dispatch import load_inputs


ROOT = Path(__file__).resolve().parent
MONTHS = ("Ιαν", "Φεβ", "Μαρ", "Απρ", "Μάι", "Ιούν", "Ιούλ", "Αύγ", "Σεπ", "Οκτ", "Νοέ", "Δεκ")
SEASONS = ("Χειμώνας", "Άνοιξη", "Καλοκαίρι", "Φθινόπωρο")


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def fmt(value, decimals=2):
    return f"{value:,.{decimals}f}".translate(str.maketrans(",.", ".,"))


def annual_analysis(output, source, inputs):
    pv, wind, prices = inputs.pv_cf, inputs.wind_cf, inputs.prices
    hours = len(prices)
    pv_sum, wind_sum, price_sum = (float(series.sum()) for series in (pv, wind, prices))
    price_mean = price_sum / hours
    deviations = float(np.sum((prices - price_mean) ** 2))
    zero_prices = int(np.count_nonzero(prices == 0))
    negative_prices = int(np.count_nonzero(prices < 0))
    statistics = [
        ("pv_capacity_factor", pv_sum / hours * 100, "%", pv_sum, hours, "100 × numerator / denominator"),
        ("wind_capacity_factor", wind_sum / hours * 100, "%", wind_sum, hours, "100 × numerator / denominator"),
        ("average_price", price_mean, "EUR/MWh", price_sum, hours, "numerator / denominator"),
        ("price_std", np.sqrt(deviations / hours), "EUR/MWh", deviations, hours, "sqrt(numerator / denominator)"),
        ("zero_price_hours", zero_prices, "hours", "", "", "count(price == 0)"),
        ("negative_price_hours", negative_prices, "hours", "", "", "count(price < 0)"),
    ]
    write_csv(output / "annual_statistics.csv",
              ("metric", "value", "unit", "numerator", "denominator", "calculation"), statistics)

    names = ("pv_capacity_factor", "wind_capacity_factor", "price_eur_per_mwh")
    correlations = np.corrcoef((pv, wind, prices))
    write_csv(output / "pearson_correlations.csv", ("series", *names),
              ((name, *values) for name, values in zip(names, correlations)))

    n = fmt(hours, 0)
    return f"""# Σενάριο 1 · Ερώτημα 1

Είσοδος **{source.name}** με {n} συνεχόμενες ωριαίες εγγραφές UTC.
SHA-256 του αρχείου εισόδου **{hashlib.sha256(source.read_bytes()).hexdigest()}**.
Οι πηγές και οι ρυθμίσεις λήψης τεκμηριώνονται στην [περιγραφή των δεδομένων](../../../data/scenario1/README.md).

| Μέγεθος | Αποτέλεσμα | Υπολογισμός από τις ωριαίες εγγραφές |
|---|---:|---|
| Ετήσιος συντελεστής Φ/Β | {fmt(statistics[0][1])}% | 100 × {fmt(pv_sum)} / {n} |
| Ετήσιος συντελεστής αιολικών | {fmt(statistics[1][1])}% | 100 × {fmt(wind_sum)} / {n} |
| Μέση τιμή day-ahead | {fmt(price_mean)} €/MWh | {fmt(price_sum)} / {n} |
| Τυπική απόκλιση τιμής | {fmt(statistics[3][1])} €/MWh | √({fmt(deviations)} / {n}) |
| Ώρες μηδενικής τιμής | {zero_prices} | Πλήθος τιμών ίσων με μηδέν |
| Ώρες αρνητικής τιμής | {negative_prices} | Πλήθος τιμών κάτω από μηδέν |

Τα αθροίσματα των ωριαίων συντελεστών δίνουν ισοδύναμες ώρες πλήρους φορτίου, επειδή κάθε εγγραφή καλύπτει μία ώρα. Η τυπική απόκλιση χρησιμοποιεί το σύνολο του έτους. Ο αριθμητής της είναι το άθροισμα των τετραγώνων των αποκλίσεων από τη μέση τιμή. Το CSV κρατά τις τιμές πριν από τη στρογγυλοποίηση του πίνακα.

## Ωριαία συσχέτιση Pearson

| Ζεύγος | Συντελεστής |
|---|---:|
| Φ/Β και αιολικά | {fmt(correlations[0, 1], 3)} |
| Φ/Β και τιμή | {fmt(correlations[0, 2], 3)} |
| Αιολικά και τιμή | {fmt(correlations[1, 2], 3)} |

## Πίνακες και διαγράμματα

- [Ετήσια στατιστικά](annual_statistics.csv) και [πίνακας Pearson](pearson_correlations.csv)
- [Μηνιαία δεδομένα](monthly_profiles.csv) και [διάγραμμα συντελεστών](monthly_capacity_factors.png)
- [24 ωριαίες τιμές ανά εποχή](seasonal_hourly_prices.csv) και [διάγραμμα ημερήσιων προφίλ](seasonal_hourly_prices.png)

Οι μήνες ορίζονται σε UTC. Οι εποχές και οι ώρες του ημερήσιου προφίλ ορίζονται σε τοπική ώρα Γερμανίας, με χειμώνα Δεκ–Φεβ, άνοιξη Μαρ–Μάι, καλοκαίρι Ιούν–Αύγ και φθινόπωρο Σεπ–Νοέ. Όλες οι ώρες του έτους UTC μετρούν μία φορά. Το εποχικό CSV δίνει το πλήθος δειγμάτων και το άθροισμα τιμών κάθε ομάδας, ώστε να αναπαράγεται ο μέσος όρος και στις αλλαγές θερινής ώρας.
"""


def monthly_profiles(output, inputs):
    months = np.array([time.month for time in inputs.timestamps])
    rows = []
    for month in range(1, 13):
        selected = months == month
        hours = int(selected.sum())
        pv_sum = inputs.pv_cf[selected].sum()
        wind_sum = inputs.wind_cf[selected].sum()
        rows.append((month, hours, pv_sum, wind_sum, 100 * pv_sum / hours,
                     100 * wind_sum / hours, inputs.prices[selected].mean()))
    write_csv(output / "monthly_profiles.csv",
              ("month_utc", "hours", "pv_equivalent_full_load_hours", "wind_equivalent_full_load_hours",
               "pv_capacity_factor_pct", "wind_capacity_factor_pct", "mean_price_eur_per_mwh"), rows)

    chart, axes = plt.subplots(figsize=(10.5, 4.8), layout="constrained")
    x = np.arange(12)
    axes.bar(x - 0.19, [row[4] for row in rows], width=0.36, label="Φωτοβολταϊκά", color="#a45b0a")
    axes.bar(x + 0.19, [row[5] for row in rows], width=0.36, label="Αιολικά", color="#226776")
    axes.set(title="Μηνιαίοι συντελεστές χρησιμοποίησης · Νυρεμβέργη 2021",
             ylabel="Συντελεστής χρησιμοποίησης (%)", xticks=x, xticklabels=MONTHS)
    axes.set_axisbelow(True)
    axes.grid(axis="y", alpha=0.25)
    axes.legend()
    chart.savefig(output / "monthly_capacity_factors.png", dpi=180)
    plt.close(chart)


def seasonal_profiles(output, inputs):
    berlin = ZoneInfo("Europe/Berlin")
    local_times = [time.astimezone(berlin) for time in inputs.timestamps]
    season = np.array([(time.month % 12) // 3 for time in local_times])
    hour = np.array([time.hour for time in local_times])
    rows = []
    chart, axes = plt.subplots(figsize=(10.5, 4.8), layout="constrained")
    colors = ("#245686", "#26774b", "#af620c", "#8b3c70")
    for index, (name, color) in enumerate(zip(SEASONS, colors)):
        profile = []
        for clock_hour in range(24):
            values = inputs.prices[(season == index) & (hour == clock_hour)]
            profile.append(float(values.mean()))
            rows.append((name, clock_hour, len(values), values.sum(), profile[-1]))
        axes.plot(range(24), profile, label=name, color=color)
    write_csv(output / "seasonal_hourly_prices.csv",
              ("season", "local_hour", "sample_count", "price_sum_eur_per_mwh", "mean_price_eur_per_mwh"),
              rows)
    axes.axhline(inputs.prices.mean(), color="#5e6267", linestyle="--", label="Ετήσια μέση τιμή")
    axes.set(title="Μέσο ημερήσιο προφίλ τιμής day-ahead · DE–LU 2021",
             xlabel="Τοπική ώρα Γερμανίας", ylabel="Τιμή (€/MWh)", xticks=range(0, 24, 2), xlim=(0, 23))
    axes.legend(ncols=2)
    axes.grid(alpha=0.25)
    chart.savefig(output / "seasonal_hourly_prices.png", dpi=180)
    plt.close(chart)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/scenario1/scenario1_hourly_inputs_2021.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results/scenario1/input_analysis")
    args = parser.parse_args()
    inputs = load_inputs(args.input)
    if len(inputs.timestamps) != 8760 or inputs.timestamps[0] != datetime(2021, 1, 1, tzinfo=timezone.utc):
        parser.error("Expected the complete hourly UTC series for 2021.")
    args.output.mkdir(parents=True, exist_ok=True)
    summary = annual_analysis(args.output, args.input, inputs)
    monthly_profiles(args.output, inputs)
    seasonal_profiles(args.output, inputs)
    (args.output / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
