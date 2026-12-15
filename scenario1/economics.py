"""Discounted cash flows in constant 2024 euros."""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scenario1.dispatch import Plant


@dataclass(frozen=True)
class Economics:
    lifetime_years: int
    real_discount_rate: float
    price_index_2021: float
    price_index_2024: float
    pv_capex_eur_per_mw: float
    wind_capex_eur_per_mw: float
    battery_energy_capex_eur_per_mwh: float
    battery_power_capex_eur_per_mw: float
    inverter_capex_eur_per_mw: float
    pv_om_eur_per_mw_year: float
    wind_om_eur_per_mw_year: float
    battery_fixed_om_fraction: float
    battery_replacement_year: int
    battery_replacement_fraction: float
    pv_inverter_capex_eur_per_mw: float = 0.0

    def __post_init__(self):
        if any(not math.isfinite(value) or value < 0 for value in vars(self).values()):
            raise ValueError("Economic inputs must be finite and nonnegative.")
        if not (
            type(self.lifetime_years) is int
            and type(self.battery_replacement_year) is int
            and 0 < self.battery_replacement_year < self.lifetime_years
            and self.price_index_2021 > 0
            and self.price_index_2024 > 0
        ):
            raise ValueError("Check project years, replacement year and price indices.")

    @property
    def price_conversion(self):
        return self.price_index_2024 / self.price_index_2021


@dataclass(frozen=True)
class CashFlows:
    initial_capex: float
    annual_fixed_om: float
    battery_replacement: float
    annual_operating_margin: float
    annual_net_cash_flow: float
    npv: float


def evaluate(economics: Economics, plant: Plant, operating_margin_2021: float) -> CashFlows:
    battery_capex = (
        plant.battery_mwh * economics.battery_energy_capex_eur_per_mwh
        + plant.battery_mw * economics.battery_power_capex_eur_per_mw
        + plant.inverter_mw * economics.inverter_capex_eur_per_mw
    )
    initial_capex = (
        plant.pv_mw * economics.pv_capex_eur_per_mw
        + (plant.pv_inverter_mw or 0) * economics.pv_inverter_capex_eur_per_mw
        + plant.wind_mw * economics.wind_capex_eur_per_mw
        + battery_capex
    )
    annual_fixed_om = (
        plant.pv_mw * economics.pv_om_eur_per_mw_year
        + plant.wind_mw * economics.wind_om_eur_per_mw_year
        + economics.battery_fixed_om_fraction * battery_capex
    )
    replacement = economics.battery_replacement_fraction * battery_capex
    annual_margin = operating_margin_2021 * economics.price_conversion
    annual_net = annual_margin - annual_fixed_om
    discount = 1 + economics.real_discount_rate
    annuity = sum(discount ** -year for year in range(1, economics.lifetime_years + 1))
    npv = -initial_capex + annual_net * annuity - replacement / discount ** economics.battery_replacement_year
    return CashFlows(initial_capex, annual_fixed_om, replacement, annual_margin, annual_net, npv)


def write_project_cash_flows(path: Path, economics: Economics, cash: CashFlows):
    import csv

    years = np.arange(economics.lifetime_years + 1)
    flows = np.full(years.size, cash.annual_net_cash_flow)
    flows[0] = -cash.initial_capex
    flows[economics.battery_replacement_year] -= cash.battery_replacement
    discounted = flows / (1 + economics.real_discount_rate) ** years
    cumulative = np.cumsum(discounted)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["year", "cash_flow_eur_2024", "discounted_eur_2024", "cumulative_eur_2024"])
        writer.writerows(zip(years, flows, discounted, cumulative))

    irr = None
    if cash.initial_capex:
        roots = np.polynomial.polynomial.polyroots(flows / cash.initial_capex)
        rates = [1 / root.real - 1 for root in roots if abs(root.imag) < 1e-8 and root.real > 0]
        if len(rates) == 1:
            irr = float(rates[0])

    payback = None
    unpaid = np.flatnonzero(cumulative < 0)
    if unpaid.size and unpaid[-1] < years[-1]:
        year = int(unpaid[-1])
        payback = float(year - cumulative[year] / discounted[year + 1])
    return irr, payback
