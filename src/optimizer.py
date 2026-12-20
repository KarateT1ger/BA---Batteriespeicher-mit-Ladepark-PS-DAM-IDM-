import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import lil_matrix, csc_matrix

RESERVE_MODES = {
    "weekday_weekend": "Werktag & Wochenende getrennt (Mo–Fr vs. Sa–So)",
    "per_weekday": "Jeder Wochentag einzeln (Mo–So)",
    "daily_uniform": "Einheitliches Tagesprofil (alle Tage 0–23 Uhr)",
    "constant_24_7": "Konstante 24/7-Reserve (konservativ)"
}

WEEKDAY_NAMES_DE = ["Mo", "Di", "Mi", "Do", "Fr", "Sa", "So"]


def _smooth_cyclic_profile(profile_kwh: np.ndarray, max_step_charge_kwh: float) -> np.ndarray:
    """
    Glättet ein zyklisches Reserve-Profil rückwärts, damit der Speicher vor
    Spitzenzeiten physikalisch rechtzeitig vorladen kann.
    """
    out = profile_kwh.astype(float).copy()
    m = len(out)
    if m <= 1 or max_step_charge_kwh <= 0.0:
        return out

    # Zwei Rückwärts-Durchläufe decken auch den Übergang von 23:45 auf 00:00 ab
    for _ in range(2):
        for i in range(m - 1, -1, -1):
            nxt = (i + 1) % m
            needed_prev = out[nxt] - max_step_charge_kwh
            if out[i] < needed_prev:
                out[i] = needed_prev
    return out


def calculate_dynamic_reserve_profile(df: pd.DataFrame, battery_params: dict) -> dict:
    """
    Berechnet aus dem historischen Lastgang eine tageszeitabhängige
    Peak-Shaving-Restkapazität (ohne Kenntnis konkreter zukünftiger Tage).
    """
    dt = 0.25
    cap_kwh = float(battery_params["capacity_kwh"])
    max_power = float(battery_params["max_power_kw"])
    grid_limit_kw = float(battery_params.get("grid_connection_kw", max_power))
    eta = float(battery_params["efficiency"])
    soc_min = cap_kwh * float(battery_params["soc_min_pct"])
    soc_max = cap_kwh * float(battery_params["soc_max_pct"])
    usable_kwh = max(0.0, soc_max - soc_min)
    threshold_kw = float(battery_params.get("peak_shaving_threshold_kw", 250.0))
    reserve_mode = battery_params.get("reserve_mode", "weekday_weekend")

    p_load = df["p_load_kw"].to_numpy(dtype=float)
    n = len(p_load)

    # Rückwärts-Defizit: Wie viel Energie muss VOR Zeitschritt t im Speicher sein,
    # um alle folgenden Spitzen eines Clusters an der Schwelle abzufangen?
    req_before = np.zeros(n, dtype=float)
    power_limited_steps = 0
    running_req = 0.0

    for t in range(n - 1, -1, -1):
        load_t = p_load[t]
        if load_t > threshold_kw:
            needed_dis = load_t - threshold_kw
            if needed_dis > max_power + 1e-6:
                power_limited_steps += 1
            actual_dis = min(needed_dis, max_power)
            running_req += (actual_dis / eta) * dt
        else:
            # Nachladen der EV-Reserve darf die Schwelle nicht reißen
            headroom_kw = max(0.0, threshold_kw - load_t)
            recharge_kw = min(max_power, headroom_kw, max(0.0, grid_limit_kw - load_t))
            running_req = max(0.0, running_req - (recharge_kw * eta) * dt)
        req_before[t] = running_req

    max_required_kwh = float(req_before.max()) if n > 0 else 0.0
    max_charge_plan = min(max_power, grid_limit_kw)
    max_step_charge = max_charge_plan * eta * dt

    slots = (df.index.hour * 4 + (df.index.minute // 15)).to_numpy(dtype=int)
    dows = df.index.dayofweek.to_numpy(dtype=int)
    time_labels = [f"{h:02d}:{m:02d}" for h in range(24) for m in (0, 15, 30, 45)]

    reserve_arr = np.zeros(n, dtype=float)
    profile_cols = {}

    if reserve_mode == "constant_24_7":
        const_val = min(max_required_kwh, usable_kwh)
        reserve_arr[:] = const_val
        profile_cols["24/7 Konstant"] = np.full(96, const_val)

    elif reserve_mode == "daily_uniform":
        prof = np.zeros(96, dtype=float)
        for s in range(96):
            mask = slots == s
            if np.any(mask):
                prof[s] = req_before[mask].max()
        prof = np.clip(_smooth_cyclic_profile(prof, max_step_charge), 0.0, usable_kwh)
        reserve_arr = prof[slots]
        profile_cols["Alle Tage"] = prof

    elif reserve_mode == "per_weekday":
        # 7 * 96 zyklisches Wochenprofil (Mo 00:00 bis So 23:45)
        week_slots = dows * 96 + slots
        prof_week = np.zeros(7 * 96, dtype=float)
        for ws in range(7 * 96):
            mask = week_slots == ws
            if np.any(mask):
                prof_week[ws] = req_before[mask].max()
        prof_week = np.clip(_smooth_cyclic_profile(prof_week, max_step_charge), 0.0, usable_kwh)
        reserve_arr = prof_week[week_slots]
        for d_idx, d_name in enumerate(WEEKDAY_NAMES_DE):
            profile_cols[d_name] = prof_week[d_idx * 96:(d_idx + 1) * 96]

    else:
        # Standard: Werktag (Mo–Fr) & Wochenende (Sa–So) getrennt
        is_weekend = dows >= 5
        prof_wd = np.zeros(96, dtype=float)
        prof_we = np.zeros(96, dtype=float)
        for s in range(96):
            mask_wd = (~is_weekend) & (slots == s)
            mask_we = is_weekend & (slots == s)
            if np.any(mask_wd):
                prof_wd[s] = req_before[mask_wd].max()
            if np.any(mask_we):
                prof_we[s] = req_before[mask_we].max()

        prof_wd = np.clip(_smooth_cyclic_profile(prof_wd, max_step_charge), 0.0, usable_kwh)
        prof_we = np.clip(_smooth_cyclic_profile(prof_we, max_step_charge), 0.0, usable_kwh)
        reserve_arr = np.where(is_weekend, prof_we[slots], prof_wd[slots])
        profile_cols["Werktag (Mo–Fr)"] = prof_wd
        profile_cols["Wochenende (Sa–So)"] = prof_we

    soc_floor_arr = soc_min + reserve_arr

    # Profil-Tabelle in % SoC für das Dashboard
    hourly_profile_pct_df = pd.DataFrame({"Uhrzeit": time_labels})
    for col_name, vals_kwh in profile_cols.items():
        hourly_profile_pct_df[col_name] = np.round(((soc_min + vals_kwh) / cap_kwh) * 100.0, 1)

    avg_reserved_kwh = float(reserve_arr.mean()) if n > 0 else 0.0
    max_reserved_kwh = float(reserve_arr.max()) if n > 0 else 0.0
    avg_soc_floor_kwh = float(soc_floor_arr.mean()) if n > 0 else soc_min
    max_soc_floor_kwh = float(soc_floor_arr.max()) if n > 0 else soc_min

    return {
        "reserve_mode": reserve_mode,
        "reserve_mode_label": RESERVE_MODES.get(reserve_mode, reserve_mode),
        "reserve_series_kwh": pd.Series(reserve_arr, index=df.index),
        "soc_floor_series_kwh": pd.Series(soc_floor_arr, index=df.index),
        "hourly_profile_pct_df": hourly_profile_pct_df,
        "max_required_reserve_kwh": round(max_required_kwh, 1),
        "max_reserved_kwh": round(max_reserved_kwh, 1),
        "avg_reserved_kwh": round(avg_reserved_kwh, 1),
        "avg_soc_floor_pct": round((avg_soc_floor_kwh / cap_kwh) * 100.0, 1) if cap_kwh > 0 else 0.0,
        "max_soc_floor_pct": round((max_soc_floor_kwh / cap_kwh) * 100.0, 1) if cap_kwh > 0 else 0.0,
        "avg_market_capacity_kwh": round(max(0.0, usable_kwh - avg_reserved_kwh), 1),
        "avg_market_share_pct": round((max(0.0, usable_kwh - avg_reserved_kwh) / usable_kwh) * 100.0, 1) if usable_kwh > 0 else 0.0,
        "usable_kwh": round(usable_kwh, 1),
        "capacity_sufficient": max_required_kwh <= usable_kwh + 1e-6,
        "power_limited_steps": int(power_limited_steps)
    }


def build_day_ahead_eq_matrix(n: int, eta: float, dt: float = 0.25) -> csc_matrix:
    """Baut die Sparse-Gleichungsmatrix für die SoC-Bilanz einmalig pro Fensterlänge."""
    a_eq = lil_matrix((n, 3 * n), dtype=float)
    for t in range(n):
        a_eq[t, 2 * n + t] = 1.0
        a_eq[t, t] = -eta * dt
        a_eq[t, n + t] = dt / eta
        if t > 0:
            a_eq[t, 2 * n + t - 1] = -1.0
    return a_eq.tocsc()


def optimize_day_ahead_plan(
    prices: np.ndarray,
    battery_params: dict,
    current_soc_kwh: float,
    soc_floor_window: np.ndarray,
    a_eq_csc: csc_matrix = None
) -> tuple:
    """
    Erstellt den Day-Ahead-Arbitrage-Fahrplan für ein 36h-Fenster anhand der
    Spotpreise und der tageszeitabhängigen SoC-Mindestreserve (ohne Last-Voraussicht).
    """
    n = len(prices)
    dt = 0.25

    cap_kwh = float(battery_params["capacity_kwh"])
    max_power = float(battery_params["max_power_kw"])
    grid_limit_kw = float(battery_params.get("grid_connection_kw", max_power))
    eta = float(battery_params["efficiency"])
    soc_min_phys = cap_kwh * float(battery_params["soc_min_pct"])
    soc_max = cap_kwh * float(battery_params["soc_max_pct"])

    # Zwischengespeicherter Strom darf bis zur physikalischen Anschlussgrenze laden/entladen
    max_ch_plan = min(max_power, grid_limit_kw)
    max_dis_plan = min(max_power, grid_limit_kw)

    if max_ch_plan <= 1e-6 or (soc_max - soc_min_phys) <= 1e-6:
        return np.zeros(n), np.zeros(n)

    soc_start = min(max(float(current_soc_kwh), soc_min_phys), soc_max)

    # Zeitvariable Reservegrenze gegen physikalische Rampengrenzen absichern
    soc_floor = np.clip(soc_floor_window.astype(float).copy(), soc_min_phys, soc_max)
    max_step_charge = max_ch_plan * eta * dt

    # 1) Rückwärts-Glättung: Rechtzeitiges Vorladen vor steigender Reserve
    for t in range(n - 2, -1, -1):
        min_prev = soc_floor[t + 1] - max_step_charge
        if soc_floor[t] < min_prev:
            soc_floor[t] = min_prev

    # 2) Vorwärts-Erreichbarkeit ab aktuellem Start-SoC (garantiert 100 % LP-Lösbarkeit)
    reachable = soc_start
    for t in range(n):
        reachable = min(soc_max, reachable + max_step_charge)
        if soc_floor[t] > reachable:
            soc_floor[t] = reachable

    if np.all(soc_max - soc_floor <= 1e-6):
        return np.zeros(n), np.zeros(n)

    if a_eq_csc is None:
        a_eq_csc = build_day_ahead_eq_matrix(n, eta, dt)

    # Zielfunktion: Stromkosten minimieren (= Arbitrageerlös maximieren)
    c = np.empty(3 * n, dtype=float)
    epsilon = 1e-5
    c[:n] = prices * dt + epsilon
    c[n:2 * n] = -prices * dt + epsilon
    c[2 * n:] = 0.0

    b_eq = np.zeros(n, dtype=float)
    b_eq[0] = soc_start

    bounds = (
        [(0.0, max_ch_plan)] * n
        + [(0.0, max_dis_plan)] * n
        + [(float(soc_floor[t]), soc_max) for t in range(n)]
    )

    res = linprog(
        c=c,
        A_eq=a_eq_csc,
        b_eq=b_eq,
        bounds=bounds,
        method="highs"
    )

    if not res.success:
        return np.zeros(n), np.zeros(n)

    return res.x[:n], res.x[n:2 * n]
