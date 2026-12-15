"""Hourly dispatch of a grid-connected PV, wind and battery plant."""

import csv
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import bmat, diags, eye


@dataclass(frozen=True)
class Plant:
    pv_mw: float = 220.0
    wind_mw: float = 240.0
    battery_mw: float = 100.0
    battery_mwh: float = 400.0
    inverter_mw: float = 100.0
    grid_mw: float = 390.0
    charge_efficiency: float = 0.95
    discharge_efficiency: float = 0.95
    soc_min_fraction: float = 0.10
    soc_max_fraction: float = 0.90
    initial_soc_fraction: float = 0.50
    degradation_eur_per_mwh: float = 5.0
    allow_grid_charging: bool = True
    pv_inverter_mw: float | None = None

    def __post_init__(self):
        sizes = (self.pv_mw, self.wind_mw, self.battery_mw, self.battery_mwh,
                 self.inverter_mw, self.grid_mw, self.degradation_eur_per_mwh)
        if any(not np.isfinite(value) or value < 0 for value in sizes):
            raise ValueError("Capacities and degradation cost must be finite and nonnegative.")
        if self.pv_inverter_mw is not None and (
            not np.isfinite(self.pv_inverter_mw) or self.pv_inverter_mw < 0
        ):
            raise ValueError("PV inverter capacity must be finite and nonnegative.")
        if not (0 < self.charge_efficiency <= 1 and 0 < self.discharge_efficiency <= 1):
            raise ValueError("Efficiencies must be in (0, 1].")
        if not 0 <= self.soc_min_fraction <= self.initial_soc_fraction <= self.soc_max_fraction <= 1:
            raise ValueError("Initial state of charge must lie within the SOC limits.")


@dataclass(frozen=True)
class Inputs:
    timestamps: list[datetime]
    pv_cf: np.ndarray
    wind_cf: np.ndarray
    prices: np.ndarray


@dataclass(frozen=True)
class Dispatch:
    pv_mw: np.ndarray
    wind_mw: np.ndarray
    charge_mw: np.ndarray
    discharge_mw: np.ndarray
    soc_mwh: np.ndarray
    import_mw: np.ndarray
    export_mw: np.ndarray
    curtailment_mw: np.ndarray
    objective_eur: float
    solver_message: str
    solver_status: int
    mip_gap: float
    pv_clipping_mw: np.ndarray


def load_inputs(path: Path) -> Inputs:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    timestamps = [datetime.fromisoformat(row["timestamp_utc"]) for row in rows]
    if not timestamps or any(time.utcoffset() != timedelta(0) for time in timestamps):
        raise ValueError("Expected timestamps with an explicit UTC offset.")
    if any(b - a != timedelta(hours=1) for a, b in zip(timestamps, timestamps[1:])):
        raise ValueError("Expected contiguous hourly inputs in chronological order.")
    pv_cf = np.array([float(row["pv_capacity_factor"]) for row in rows])
    wind_cf = np.array([float(row["wind_capacity_factor"]) for row in rows])
    prices = np.array([float(row["price_eur_per_mwh"]) for row in rows])
    if not np.all(np.isfinite(prices)) or not all(
        np.all((0 <= values) & (values <= 1)) for values in (pv_cf, wind_cf)
    ):
        raise ValueError("Invalid electricity prices or capacity factors.")
    return Inputs(timestamps, pv_cf, wind_cf, prices)


def solve_dispatch(
    inputs: Inputs, plant: Plant, *, mip_gap: float = 1e-4, time_limit: float = 120.0,
    prefer_zero_price_export: bool = False,
) -> Dispatch:
    """Solve one horizon with hourly power in MW and end-of-hour SOC in MWh."""
    potential_pv = plant.pv_mw * inputs.pv_cf
    pv = potential_pv if plant.pv_inverter_mw is None else np.minimum(potential_pv, plant.pv_inverter_mw)
    wind = plant.wind_mw * inputs.wind_cf
    generation = pv + wind
    hours = len(inputs.timestamps)
    zero = np.zeros(hours)
    one = np.ones(hours)

    power = min(plant.battery_mw, plant.inverter_mw) if plant.battery_mwh else 0.0
    initial_soc = plant.initial_soc_fraction * plant.battery_mwh
    soc_lower = one * (plant.soc_min_fraction * plant.battery_mwh)
    soc_upper = one * (plant.soc_max_fraction * plant.battery_mwh)
    soc_lower[-1] = soc_upper[-1] = initial_soc
    import_limit = min(plant.grid_mw, power) if plant.allow_grid_charging else 0.0
    export_limit = np.minimum(plant.grid_mw, generation + power)
    grid_lower = -import_limit * one
    if prefer_zero_price_export and power == 0:
        # Either export or curtailment is optimal at zero price without storage.
        grid_lower = np.where(inputs.prices == 0, export_limit, grid_lower)

    # Each block contains one value per hour, in this order.
    # Charge, discharge, SOC, signed grid exchange, curtailment, charge mode.
    lower = np.concatenate((zero, zero, soc_lower, grid_lower, zero, zero))
    upper = np.concatenate((power * one, power * one, soc_upper, export_limit, generation, one))
    objective = np.concatenate((
        zero, plant.degradation_eur_per_mwh * one, zero, -inputs.prices, zero, zero
    ))

    identity = eye(hours, format="csc")
    previous_soc = diags(np.ones(hours - 1), -1, shape=(hours, hours), format="csc")
    matrix = bmat([
        [identity, -identity, None, identity, identity, None],
        [-plant.charge_efficiency * identity, identity / plant.discharge_efficiency,
         identity - previous_soc, None, None, None],
        [identity, None, None, None, None, -power * identity],
        [None, identity, None, None, None, power * identity],
        [identity, None, None, identity, None, None],
    ], format="csc")
    soc_rhs = zero.copy()
    soc_rhs[0] = initial_soc
    infinity = one * np.inf
    constraints = LinearConstraint(
        matrix,
        np.concatenate((generation, soc_rhs, -infinity, -infinity, zero)),
        np.concatenate((generation, soc_rhs, zero, power * one, infinity)),
    )
    integrality = np.zeros(6 * hours, dtype=np.uint8)
    integrality[-hours:] = 1
    result = milp(
        objective,
        integrality=integrality,
        bounds=Bounds(lower, upper),
        constraints=constraints,
        options={"mip_rel_gap": mip_gap, "time_limit": time_limit},
    )
    if result.x is None or result.status not in (0, 1):
        raise RuntimeError(f"Dispatch solve failed: {result.message}")

    charge, discharge, soc, grid, curtailment, _ = result.x.reshape(6, hours)
    # A single signed exchange represents the same day-ahead price in both directions.
    return Dispatch(
        pv, wind, charge, discharge, soc, np.maximum(-grid, 0), np.maximum(grid, 0),
        curtailment, float(result.fun), result.message, result.status, float(result.mip_gap),
        potential_pv - pv,
    )
