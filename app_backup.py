from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.optimize import linprog
from scipy.sparse import csc_matrix, diags, hstack, vstack

from src.data_loader import load_and_prepare_data
from src.validation import validate_4path_simulation

# ==============================================================================
# 1. FESTE KONFIGURATION, DATEIPFADE, STEUERN/UMLAGEN & MODELLKONSTANTEN
# ==============================================================================
DA_PRICE_FILES = [
    "data/Grosshandelspreise_23_15min.xlsx",
    "data/Grosshandelspreise_24_15min.xlsx",
    "data/Grosshandelspreise_25_15min.xlsx",
]
ID_PRICE_FILES = [
    "data/intraday_23.xlsx",
    "data/intraday_24.xlsx",
    "data/intraday_25.xlsx",
]
LOAD_FILE = "data/simulierter_lastgang_ladepark_15min.xlsx"

# Feste technische & vertragliche Konstanten (keine Eingabefelder)
COS_PHI_FIXED = 0.95             # Fester Leistungsfaktor
C_TERMIN_CT_FIXED = 18.0         # Fixer Terminpreis Strom (ct/kWh, netto, inkl. Steuern & Umlagen)
MAX_DAILY_CYCLES = 2.0           # Maximales Zyklenbudget pro Tag (Vollzyklen/Tag)

# Feste Steuern & Umlagen (ct/kWh) – im 18-ct-Terminpreis bereits enthalten
TAXES_AND_LEVIES_CT = {
    "Stromsteuer": 2.05,
    "KWKG-Umlage": 0.28,
    "§19 StromNEV-Umlage": 0.64,
    "Offshore-Netzumlage": 0.66,
    "Konzessionsabgabe": 0.11,
}
C_SU_CT_FIXED = sum(TAXES_AND_LEVIES_CT.values())

# Meteorologische Jahreszeiten für saisonalen Durchschnittslastgang & Energiereserve
SEASONS_ORDER = ["Winter", "Frühling", "Sommer", "Herbst"]
MONTH_TO_SEASON_IDX = {
    12: 0, 1: 0, 2: 0,   # Winter
    3: 1, 4: 1, 5: 1,    # Frühling
    6: 2, 7: 2, 8: 2,    # Sommer
    9: 3, 10: 3, 11: 3,  # Herbst
}

# Optimierer-Konstanten (steuerungsintern im LP, beeinflussen OPEX/KPIs nicht)
LP_MIN_SPREAD_EUR_MWH = 5.0              # Mindest-Spread über Wirkungsgradverlust für rentable Zyklen (€/MWh)
LP_RAMP_WEIGHT_EUR_PER_KW = 0.002        # Sanfte Glättung im DA-LP (€/kW)
LP_RESERVE_DEFICIT_PENALTY_EUR_KWH = 5.0 # Hohe Priorität zum Halten/Auffüllen der saisonalen Reserve
ID_BID_ASK_EUR_MWH = 2.0                 # Handelsschwelle / Bid-Ask-Puffer auf Intraday-Deltas (€/MWh)
RAMP_RATE_PCT_PER_MIN = 20.0             # 20 %/min -> 5 Min. von 0 auf 100 % Leistung

# Kandidaten-Anteile (bezogen auf max. EV-Last) für die automatische Peak-Shaving-Optimierung
PS_SCREEN_FRACTIONS = [0.85, 0.70, 0.55, 0.40]

NETZ_FEE_KEY = "Netzanschlusspauschale"

DEFAULT_CAPEX_ROWS = [
    {"Position": "Investitionssumme BESS-System", "Betrag (€)": 400000.0},
    {"Position": NETZ_FEE_KEY, "Betrag (€)": 0.0},
    {"Position": "Elektroinstallation", "Betrag (€)": 0.0},
    {"Position": "Tiefbau", "Betrag (€)": 0.0},
    {"Position": "Zertifizierung", "Betrag (€)": 0.0},
    {"Position": "Architekt & Statiker", "Betrag (€)": 0.0},
    {"Position": "Vermarktungshardware", "Betrag (€)": 0.0},
    {"Position": "NSHV", "Betrag (€)": 0.0},
]

DEFAULT_OPEX_ROWS = [
    {"Position": "Strombezug Eigenstromversorgung", "Betrag (€/Jahr)": 0.0},
    {"Position": "O&M", "Betrag (€/Jahr)": 0.0},
    {"Position": "Versicherung", "Betrag (€/Jahr)": 0.0},
    {"Position": "Betriebsführung BESS", "Betrag (€/Jahr)": 0.0},
    {"Position": "Flächenpacht", "Betrag (€/Jahr)": 0.0},
    {"Position": "Jahresabschluss", "Betrag (€/Jahr)": 0.0},
    {"Position": "Mitbenutzung Umspannwerk", "Betrag (€/Jahr)": 0.0},
    {"Position": "LC-Fee", "Betrag (€/Jahr)": 0.0},
    {"Position": "Safety monitoring", "Betrag (€/Jahr)": 0.0},
    {"Position": "Nachbaukosten", "Betrag (€/Jahr)": 0.0},
]

# ==============================================================================
# 2. SEITENKONFIGURATION, CACHE & HILFSFUNKTIONEN
# ==============================================================================
st.set_page_config(page_title="BESS Potenzialanalyse", layout="wide")


@st.cache_data(show_spinner="Lade Day-Ahead-, Intraday-Preise und Standort-Lastgang...")
def get_base_data() -> pd.DataFrame:
    return load_and_prepare_data(DA_PRICE_FILES, ID_PRICE_FILES, LOAD_FILE)


def fmt_eur(val: float) -> str:
    return f"{val:,.0f} €".replace(",", ".")


def _to_naive_index(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return idx.tz_localize(None) if idx.tz is not None else idx


def _df_to_cost_dict(df_costs: pd.DataFrame, val_col: str, fallback_prefix: str) -> Dict[str, float]:
    breakdown: Dict[str, float] = {}
    for idx, row in df_costs.iterrows():
        val = pd.to_numeric(row.get(val_col, 0.0), errors="coerce")
        val = 0.0 if pd.isna(val) else max(0.0, float(val))
        raw_name = row.get("Position", "")
        name = "" if pd.isna(raw_name) else str(raw_name).strip()
        if not name:
            if val == 0.0:
                continue
            name = f"{fallback_prefix} {idx + 1}"
        breakdown[name] = breakdown.get(name, 0.0) + val
    return breakdown


def calc_variant_capex(
    capex_base_total: float,
    netz_fee_base: float,
    s_nap_base: float,
    s_nap_var: float
) -> float:
    """
    Berechnet den CAPEX für eine geänderte Netzanschlussleistung:
    - Ist keine Netzanschlusspauschale eingetragen (0 €), bleibt der CAPEX konstant.
    - Ist ein Betrag eingetragen, wird nur die Position 'Netzanschlusspauschale'
      proportional zur Scheinleistung (kVA) skaliert.
    """
    if netz_fee_base <= 1e-6 or s_nap_base <= 1e-6:
        return float(capex_base_total)
    other_capex = max(0.0, float(capex_base_total) - float(netz_fee_base))
    scaled_netz_fee = float(netz_fee_base) * (float(s_nap_var) / float(s_nap_base))
    return other_capex + scaled_netz_fee


def generate_snap_variants(s_nap_base: float, p_load_max: float, p_dis_max: float) -> List[float]:
    """Erzeugt bis zu 6 sinnvolle Netzanschluss-Varianten in kVA (3 nach unten, 2 nach oben)."""
    if s_nap_base <= 600.0:
        step = 100.0
    elif s_nap_base <= 2500.0:
        step = 200.0
    elif s_nap_base <= 6000.0:
        step = 500.0
    else:
        step = 1000.0

    min_snap = max(100.0, (float(p_load_max) - float(p_dis_max)) / COS_PHI_FIXED)
    variants = {round(float(s_nap_base), 1)}
    for k in range(1, 4):
        val = round(float(s_nap_base) - k * step, 1)
        if val >= min_snap:
            variants.add(val)
    for k in range(1, 3):
        val = round(float(s_nap_base) + k * step, 1)
        if val <= 20000.0:
            variants.add(val)
    return sorted(variants)


# Session State initialisieren
if "page" not in st.session_state:
    st.session_state.page = "input"
if "capex_table" not in st.session_state:
    st.session_state.capex_table = pd.DataFrame(DEFAULT_CAPEX_ROWS)
elif NETZ_FEE_KEY not in st.session_state.capex_table["Position"].astype(str).values:
    new_row = pd.DataFrame([{"Position": NETZ_FEE_KEY, "Betrag (€)": 0.0}])
    st.session_state.capex_table = pd.concat(
        [st.session_state.capex_table.iloc[:1], new_row, st.session_state.capex_table.iloc[1:]],
        ignore_index=True,
    )
if "opex_table" not in st.session_state:
    st.session_state.opex_table = pd.DataFrame(DEFAULT_OPEX_ROWS)


# ==============================================================================
# 3. SAISONALER DURCHSCHNITTSLASTGANG & ENERGIERESERVE
# ==============================================================================
def _backward_reserve_kwh(
    loads: np.ndarray,
    p_cap: float,
    p_dis_max: float,
    p_ch_max: float,
    eta_c: float,
    eta_d: float,
    dt: float = 0.25
) -> np.ndarray:
    """Ermittelt im Rückwärtspass die benötigte Energiereserve (kWh) vor allen Spitzen über p_cap."""
    n = len(loads)
    req_before = np.zeros(n, dtype=float)
    need_after = 0.0
    for i in range(n - 1, -1, -1):
        p_load = loads[i]
        if p_load > p_cap:
            actual_dis = min(p_load - p_cap, p_dis_max)
            need_after = need_after + (actual_dis / eta_d) * dt
        elif need_after > 0.0:
            headroom = max(0.0, p_cap - p_load)
            recharge_kw = min(p_ch_max, headroom)
            need_after = max(0.0, need_after - (recharge_kw * eta_c) * dt)
        req_before[i] = need_after
    return req_before


def prepare_seasonal_reserve(
    df_full: pd.DataFrame,
    battery_params: dict,
    p_ps_limit_kw: float
) -> dict:
    """
    Ermittelt aus dem Standort-Lastgang je Jahreszeit (4 × 96 Viertelstunden):
    - den saisonalen Durchschnittslastgang pro Tag (kW)
    - die zeitvariable Energiereserve (kWh) für Peak-Shaving bis p_ps_limit_kw.
    """
    dt = 0.25
    cap_kwh = float(battery_params["capacity_kwh"])
    p_ch_max = float(battery_params["max_charge_kw"])
    p_dis_max = float(battery_params["max_discharge_kw"])
    eta_c = float(battery_params["eta_c"])
    eta_d = float(battery_params["eta_d"])
    soc_min = float(battery_params["soc_min"])
    soc_max = float(battery_params["soc_max"])
    p_nap = float(battery_params["p_nap_kw"])

    df_ref = df_full.loc["2023":"2025"]
    loads_ref = np.asarray(df_ref["p_load_kw"], dtype=float)
    p_load_max = float(np.max(loads_ref))
    p_cap = min(p_nap, float(p_ps_limit_kw))
    peak_shaving_active = p_load_max > (p_cap + 0.1)

    max_res_kwh = max(0.0, (soc_max - soc_min - 0.02) * cap_kwh)

    naive_ref = _to_naive_index(df_ref.index)
    slots_ref = np.asarray(naive_ref.hour * 4 + naive_ref.minute // 15, dtype=int)
    seasons_ref = np.asarray([MONTH_TO_SEASON_IDX[m] for m in naive_ref.month], dtype=int)
    dates_ref = naive_ref.normalize()

    p_load_avg_4x96 = np.zeros((4, 96), dtype=float)
    e_res_4x96 = np.zeros((4, 96), dtype=float)

    if peak_shaving_active:
        req_actual = _backward_reserve_kwh(loads_ref, p_cap, p_dis_max, p_ch_max, eta_c, eta_d, dt)
        day_max_load = pd.Series(loads_ref, index=dates_ref).groupby(level=0).transform("max").to_numpy()
        is_peak_day = day_max_load > (p_cap + 0.1)
    else:
        req_actual = np.zeros(len(loads_ref), dtype=float)
        is_peak_day = np.zeros(len(loads_ref), dtype=bool)

    for sea in range(4):
        mask_sea = seasons_ref == sea
        for s in range(96):
            mask = mask_sea & (slots_ref == s)
            if np.any(mask):
                p_load_avg_4x96[sea, s] = float(np.mean(loads_ref[mask]))

        if peak_shaving_active:
            req_from_avg = _backward_reserve_kwh(
                p_load_avg_4x96[sea], p_cap, p_dis_max, p_ch_max, eta_c, eta_d, dt
            )
            mask_sea_peak = mask_sea & is_peak_day
            for s in range(96):
                req_peak_mean = 0.0
                if np.any(mask_sea_peak):
                    m_ps = mask_sea_peak & (slots_ref == s)
                    if np.any(m_ps):
                        req_peak_mean = float(np.mean(req_actual[m_ps]))
                e_res_4x96[sea, s] = min(max_res_kwh, max(float(req_from_avg[s]), req_peak_mean))

    naive_full = _to_naive_index(df_full.index)
    slots_full = np.asarray(naive_full.hour * 4 + naive_full.minute // 15, dtype=int)
    seasons_full = np.asarray([MONTH_TO_SEASON_IDX[m] for m in naive_full.month], dtype=int)

    season_rows = []
    for sea, name in enumerate(SEASONS_ORDER):
        avg_day_kwh = float(np.sum(p_load_avg_4x96[sea]) * dt)
        max_res_sea = float(np.max(e_res_4x96[sea]))
        season_rows.append({
            "Jahreszeit": name,
            "Ø Tageslastgang Mittel (kW)": round(float(np.mean(p_load_avg_4x96[sea])), 1),
            "Ø Tageslastgang Spitze (kW)": round(float(np.max(p_load_avg_4x96[sea])), 1),
            "Ø Tagesenergie EV (kWh/Tag)": round(avg_day_kwh, 0),
            "Energiereserve max. (kWh)": round(max_res_sea, 1),
            "Energiereserve max. (% Kap.)": round((max_res_sea / cap_kwh) * 100.0 if cap_kwh > 0 else 0.0, 1),
        })

    return {
        "p_ps_limit_kw": round(p_cap, 1),
        "peak_shaving_active": peak_shaving_active,
        "p_load_avg_4x96": p_load_avg_4x96,
        "e_res_kwh_4x96": e_res_4x96,
        "p_load_avg_full": p_load_avg_4x96[seasons_full, slots_full],
        "e_res_kwh_full": e_res_4x96[seasons_full, slots_full],
        "season_summary_df": pd.DataFrame(season_rows),
    }


# ==============================================================================
# 4. RECHENKERN: FLEXPOWER-KASKADE (STUFE 1 DA-LP + STUFE 2 TAG-ID-LP + 2 ZYKLEN/TAG)
# ==============================================================================
def _ramp_bounds_from_prev(prev_p: float, p_ch_ub: float, p_dis_ub: float, p_rate: float) -> Tuple[float, float]:
    """Stückweise-lineare Trapez-Schranken für die mittlere 15-Min-Leistung bei 20 %/min Rampe."""
    ramp_cap = (5.0 / 6.0) * p_rate
    p_hi = min(p_ch_ub, ramp_cap + (1.0 / 6.0) * prev_p, ramp_cap + 0.5 * prev_p)
    p_lo = max(-p_dis_ub, -ramp_cap + (1.0 / 6.0) * prev_p, -ramp_cap + 0.5 * prev_p)
    return min(0.0, p_lo), max(0.0, p_hi)


def _get_da_lp_matrices(n: int, eta_c: float, eta_d: float, dt: float, cache: dict):
    """
    Cached Sparse-Matrizen für Stufe 1 (Day-Ahead-LP, 5*n Variablen, 15-Min-Blöcke):
    [p_ch, p_dis, e_kwh, r_kw, e_def]
    Enthält Energiebilanz, Rampenglättung, saisonale Reserve, 20-%/min-Rampe & Tages-Zyklenlimit.
    """
    key = ("da", n, round(eta_c, 6), round(eta_d, 6))
    if key not in cache:
        zeros_n = csc_matrix((n, n), dtype=float)
        zeros_1n = csc_matrix((1, n), dtype=float)
        dt_row = csc_matrix(np.full((1, n), dt, dtype=float))
        neg_eye_n = diags([-1.0], [0], shape=(n, n), format="csc")

        if n == 1:
            diff_mat = csc_matrix([[1.0]], dtype=float)
            r16 = csc_matrix([[1.0]], dtype=float)
            r12 = csc_matrix([[1.0]], dtype=float)
        else:
            diff_mat = diags([1.0, -1.0], [0, -1], shape=(n, n), format="csc")
            r16 = diags([1.0, -1.0 / 6.0], [0, -1], shape=(n, n), format="csc")
            r12 = diags([1.0, -0.5], [0, -1], shape=(n, n), format="csc")

        a_eq_ch = diags([-eta_c * dt], [0], shape=(n, n), format="csc")
        a_eq_dis = diags([dt / eta_d], [0], shape=(n, n), format="csc")
        a_eq = hstack([a_eq_ch, a_eq_dis, diff_mat, zeros_n, zeros_n], format="csc")

        u1 = hstack([diff_mat, -diff_mat, zeros_n, neg_eye_n, zeros_n], format="csc")
        u2 = hstack([-diff_mat, diff_mat, zeros_n, neg_eye_n, zeros_n], format="csc")
        u3 = hstack([zeros_n, zeros_n, neg_eye_n, zeros_n, neg_eye_n], format="csc")
        u4 = hstack([r16, -r16, zeros_n, zeros_n, zeros_n], format="csc")
        u5 = hstack([r12, -r12, zeros_n, zeros_n, zeros_n], format="csc")
        u6 = hstack([-r16, r16, zeros_n, zeros_n, zeros_n], format="csc")
        u7 = hstack([-r12, r12, zeros_n, zeros_n, zeros_n], format="csc")
        u8 = hstack([zeros_1n, dt_row, zeros_1n, zeros_1n, zeros_1n], format="csc")

        a_ub = vstack([u1, u2, u3, u4, u5, u6, u7, u8], format="csc")
        cache[key] = (a_eq, a_ub)
    return cache[key]


def _get_id_lp_matrices(n: int, eta_c: float, eta_d: float, dt: float, cache: dict):
    """
    Cached Sparse-Matrizen für Stufe 2 (Tagesweites Intraday-LP mit Financial Trade, 6*n Variablen):
    [p_ch, p_dis, e_kwh, dp_pos, dp_neg, e_def]
    """
    key = ("id", n, round(eta_c, 6), round(eta_d, 6))
    if key not in cache:
        zeros_n = csc_matrix((n, n), dtype=float)
        zeros_1n = csc_matrix((1, n), dtype=float)
        dt_row = csc_matrix(np.full((1, n), dt, dtype=float))
        eye_n = diags([1.0], [0], shape=(n, n), format="csc")
        neg_eye_n = diags([-1.0], [0], shape=(n, n), format="csc")

        if n == 1:
            diff_mat = csc_matrix([[1.0]], dtype=float)
            r16 = csc_matrix([[1.0]], dtype=float)
            r12 = csc_matrix([[1.0]], dtype=float)
        else:
            diff_mat = diags([1.0, -1.0], [0, -1], shape=(n, n), format="csc")
            r16 = diags([1.0, -1.0 / 6.0], [0, -1], shape=(n, n), format="csc")
            r12 = diags([1.0, -0.5], [0, -1], shape=(n, n), format="csc")

        a_eq_ch = diags([-eta_c * dt], [0], shape=(n, n), format="csc")
        a_eq_dis = diags([dt / eta_d], [0], shape=(n, n), format="csc")
        a_eq1 = hstack([a_eq_ch, a_eq_dis, diff_mat, zeros_n, zeros_n, zeros_n], format="csc")
        a_eq2 = hstack([eye_n, neg_eye_n, zeros_n, neg_eye_n, eye_n, zeros_n], format="csc")
        a_eq = vstack([a_eq1, a_eq2], format="csc")

        u1 = hstack([r16, -r16, zeros_n, zeros_n, zeros_n, zeros_n], format="csc")
        u2 = hstack([r12, -r12, zeros_n, zeros_n, zeros_n, zeros_n], format="csc")
        u3 = hstack([-r16, r16, zeros_n, zeros_n, zeros_n, zeros_n], format="csc")
        u4 = hstack([-r12, r12, zeros_n, zeros_n, zeros_n, zeros_n], format="csc")
        u5 = hstack([zeros_n, zeros_n, neg_eye_n, zeros_n, zeros_n, neg_eye_n], format="csc")
        u6 = hstack([zeros_1n, dt_row, zeros_1n, zeros_1n, zeros_1n, zeros_1n], format="csc")

        a_ub = vstack([u1, u2, u3, u4, u5, u6], format="csc")
        cache[key] = (a_eq, a_ub)
    return cache[key]


def optimize_day_ahead_lp(
    prices_da: np.ndarray,
    e_res_arr: np.ndarray,
    battery_params: dict,
    current_soc: float,
    prev_p_bess: float,
    max_daily_dis_kwh: float,
    year_end_pos: Optional[int],
    matrix_cache: dict
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Stufe 1 (FlexPower-Kaskade): Optimiert die finanzielle Day-Ahead-Ausgangsposition (15-Min-Blöcke)
    ohne Grundladestufe, mit 20-%/min-Rampe, saisonaler Reserve und Tages-Zyklenlimit.
    """
    n = len(prices_da)
    dt = 0.25

    cap_kwh = float(battery_params["capacity_kwh"])
    p_nap = float(battery_params["p_nap_kw"])
    p_ch_max = float(battery_params["max_charge_kw"])
    p_dis_max = float(battery_params["max_discharge_kw"])
    p_rate = max(p_ch_max, p_dis_max)
    p_ch_ub = min(p_ch_max, p_nap)
    p_dis_ub = min(p_dis_max, p_nap)
    eta_c = float(battery_params["eta_c"])
    eta_d = float(battery_params["eta_d"])
    eta_rt = float(battery_params.get("eta_rt", eta_c * eta_d))
    soc_min = float(battery_params["soc_min"])
    soc_max = float(battery_params["soc_max"])

    e_min = soc_min * cap_kwh
    e_max = soc_max * cap_kwh
    e_start = min(max(float(current_soc) * cap_kwh, e_min), e_max)
    e_target_min = np.clip(e_min + np.asarray(e_res_arr, dtype=float), e_min, e_max)
    dis_budget_kwh = max(0.0, float(max_daily_dis_kwh))

    c_half = (LP_MIN_SPREAD_EUR_MWH / 1000.0) / (1.0 + (1.0 / eta_rt)) if eta_rt > 0 else 0.0
    c_res_def_step = LP_RESERVE_DEFICIT_PENALTY_EUR_KWH * dt

    c = np.zeros(5 * n, dtype=float)
    c[0:n] = (prices_da + c_half) * dt
    c[n:2 * n] = (-prices_da + c_half) * dt
    c[3 * n:4 * n] = LP_RAMP_WEIGHT_EUR_PER_KW
    c[4 * n:5 * n] = c_res_def_step

    if year_end_pos is None or year_end_pos != n - 1:
        v_end = max(0.0, float(np.median(prices_da))) * eta_d
        c[3 * n - 1] = -v_end

    a_eq, a_ub = _get_da_lp_matrices(n, eta_c, eta_d, dt, matrix_cache)

    b_eq = np.zeros(n, dtype=float)
    b_eq[0] = e_start

    b_ub = np.zeros(7 * n + 1, dtype=float)
    b_ub[0] = float(prev_p_bess)
    b_ub[n] = -float(prev_p_bess)
    b_ub[2 * n:3 * n] = -e_target_min
    ramp_cap = (5.0 / 6.0) * p_rate
    b_ub[3 * n:7 * n] = ramp_cap
    b_ub[3 * n] += (1.0 / 6.0) * prev_p_bess
    b_ub[4 * n] += 0.5 * prev_p_bess
    b_ub[5 * n] -= (1.0 / 6.0) * prev_p_bess
    b_ub[6 * n] -= 0.5 * prev_p_bess
    b_ub[7 * n] = dis_budget_kwh

    p_dis_ub_arr = np.where(prices_da > 0.0, p_dis_ub, 0.0) if dis_budget_kwh > 1e-6 else np.zeros(n)
    max_ramp_bound = p_ch_ub + p_dis_ub + abs(float(prev_p_bess)) + 1.0

    lb = np.zeros(5 * n, dtype=float)
    ub = np.zeros(5 * n, dtype=float)
    ub[0:n] = p_ch_ub
    ub[n:2 * n] = p_dis_ub_arr
    lb[2 * n:3 * n] = e_min
    ub[2 * n:3 * n] = e_max
    ub[3 * n:4 * n] = max_ramp_bound
    ub[4 * n:5 * n] = cap_kwh

    if year_end_pos is not None and 0 <= year_end_pos < n:
        e_target = min(max(0.5 * cap_kwh, e_min), e_max)
        max_up = e_start + (year_end_pos + 1) * (p_ch_ub * eta_c * dt)
        max_dis_kwh = min(float(np.sum(p_dis_ub_arr[:year_end_pos + 1])) * dt, dis_budget_kwh)
        max_dn = e_start - (max_dis_kwh / eta_d)
        if max_dn - 1e-4 <= e_target <= max_up + 1e-4:
            lb[2 * n + year_end_pos] = e_target
            ub[2 * n + year_end_pos] = e_target

    res = linprog(
        c=c,
        A_ub=a_ub,
        b_ub=b_ub,
        A_eq=a_eq,
        b_eq=b_eq,
        bounds=np.column_stack((lb, ub)),
        method="highs",
    )

    if not res.success or res.x is None:
        return np.zeros(n), np.full(n, current_soc)

    x = res.x
    p_ch_sol = x[0:n]
    p_dis_sol = x[n:2 * n]
    e_sol = x[2 * n:3 * n]
    if np.any((p_ch_sol > 1e-3) & (p_dis_sol > 1e-3)):
        net = p_ch_sol - p_dis_sol
        p_ch_sol = np.maximum(0.0, net)
        p_dis_sol = np.maximum(0.0, -net)

    return p_ch_sol - p_dis_sol, e_sol / cap_kwh


def optimize_intraday_lp(
    prices_id: np.ndarray,
    p_da_win: np.ndarray,
    e_res_win: np.ndarray,
    v_end_eur_kwh: float,
    battery_params: dict,
    current_soc: float,
    prev_p_grid: float,
    rem_cycle_kwh: float,
    year_end_pos: Optional[int],
    matrix_cache: dict
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Stufe 2 (FlexPower-Kaskade): Tagesweite Intraday-Re-Optimierung (bis zu 96 Viertelstunden)
    gegen die fixierte Day-Ahead-Ausgangsposition inkl. Financial Trade (Glattstellung),
    Bid-Ask-Puffer, 20-%/min-Rampe, saisonaler Reserve und Tages-Zyklenlimit.
    """
    n = len(prices_id)
    dt = 0.25

    cap_kwh = float(battery_params["capacity_kwh"])
    p_nap = float(battery_params["p_nap_kw"])
    p_ch_max = float(battery_params["max_charge_kw"])
    p_dis_max = float(battery_params["max_discharge_kw"])
    p_rate = max(p_ch_max, p_dis_max)
    p_ch_ub = min(p_ch_max, p_nap)
    p_dis_ub = min(p_dis_max, p_nap)
    eta_c = float(battery_params["eta_c"])
    eta_d = float(battery_params["eta_d"])
    eta_rt = float(battery_params.get("eta_rt", eta_c * eta_d))
    soc_min = float(battery_params["soc_min"])
    soc_max = float(battery_params["soc_max"])

    e_min = soc_min * cap_kwh
    e_max = soc_max * cap_kwh
    e_start = min(max(float(current_soc) * cap_kwh, e_min), e_max)
    e_target_min = np.clip(e_min + np.asarray(e_res_win, dtype=float), e_min, e_max)
    dis_budget_kwh = max(0.0, float(rem_cycle_kwh))

    c_half = (LP_MIN_SPREAD_EUR_MWH / 1000.0) / (1.0 + (1.0 / eta_rt)) if eta_rt > 0 else 0.0
    c_bid_ask = (ID_BID_ASK_EUR_MWH / 1000.0) * dt
    c_res_def_step = LP_RESERVE_DEFICIT_PENALTY_EUR_KWH * dt

    c = np.zeros(6 * n, dtype=float)
    c[0:n] = (prices_id + c_half) * dt
    c[n:2 * n] = (-prices_id + c_half) * dt
    if year_end_pos is None or year_end_pos != n - 1:
        c[3 * n - 1] = -float(v_end_eur_kwh)
    c[3 * n:4 * n] = c_bid_ask
    c[4 * n:5 * n] = c_bid_ask
    c[5 * n:6 * n] = c_res_def_step

    a_eq, a_ub = _get_id_lp_matrices(n, eta_c, eta_d, dt, matrix_cache)

    b_eq = np.zeros(2 * n, dtype=float)
    b_eq[0] = e_start
    b_eq[n:2 * n] = p_da_win

    ramp_cap = (5.0 / 6.0) * p_rate
    b_ub = np.full(5 * n + 1, ramp_cap, dtype=float)
    b_ub[0] += (1.0 / 6.0) * prev_p_grid
    b_ub[n] += 0.5 * prev_p_grid
    b_ub[2 * n] -= (1.0 / 6.0) * prev_p_grid
    b_ub[3 * n] -= 0.5 * prev_p_grid
    b_ub[4 * n:5 * n] = -e_target_min
    b_ub[5 * n] = dis_budget_kwh

    p_dis_ub_arr = np.where(prices_id > 0.0, p_dis_ub, 0.0) if dis_budget_kwh > 1e-6 else np.zeros(n)
    dp_ub = p_ch_ub + p_dis_ub + float(np.max(np.abs(p_da_win))) + 1.0

    lb = np.zeros(6 * n, dtype=float)
    ub = np.zeros(6 * n, dtype=float)
    ub[0:n] = p_ch_ub
    ub[n:2 * n] = p_dis_ub_arr
    lb[2 * n:3 * n] = e_min
    ub[2 * n:3 * n] = e_max
    ub[3 * n:5 * n] = dp_ub
    ub[5 * n:6 * n] = cap_kwh

    if year_end_pos is not None and 0 <= year_end_pos < n:
        e_target = min(max(0.5 * cap_kwh, e_min), e_max)
        max_up = e_start + (year_end_pos + 1) * (p_ch_ub * eta_c * dt)
        max_dis_kwh = min(float(np.sum(p_dis_ub_arr[:year_end_pos + 1])) * dt, dis_budget_kwh)
        max_dn = e_start - (max_dis_kwh / eta_d)
        if max_dn - 1e-4 <= e_target <= max_up + 1e-4:
            lb[2 * n + year_end_pos] = e_target
            ub[2 * n + year_end_pos] = e_target

    res = linprog(
        c=c,
        A_ub=a_ub,
        b_ub=b_ub,
        A_eq=a_eq,
        b_eq=b_eq,
        bounds=np.column_stack((lb, ub)),
        method="highs",
    )

    if not res.success or res.x is None:
        return np.zeros(n), np.zeros(n), np.full(n, current_soc)

    x = res.x
    p_ch = x[0:n]
    p_dis = x[n:2 * n]
    if np.any((p_ch > 1e-3) & (p_dis > 1e-3)):
        net = p_ch - p_dis
        p_ch = np.maximum(0.0, net)
        p_dis = np.maximum(0.0, -net)

    return p_ch, p_dis, x[2 * n:3 * n] / cap_kwh


def run_4path_simulation(
    df: pd.DataFrame,
    battery_params: dict,
    market_params: dict,
    seasonal_prof: dict,
    years_range: Tuple[int, int] = (2023, 2025),
    progress_callback=None
) -> Tuple[pd.DataFrame, dict]:
    """
    FlexPower-Kaskade + 4-Pfad-Ladepark-Simulation:
    - Stufe 1 (12:45 Uhr Vortag): Verbindliche Day-Ahead-Ausgangsposition (15-Min-Blöcke, max. 2 Zyklen/Tag).
    - Stufe 2 (Liefertag, 96 Viertelstunden): Tagesweite Intraday-Re-Optimierung inkl. Financial Trade.
    - Stufe 3 (Echtzeit-EV): Peak-Shaving (Prio 1), Schutz geplanter Ladefenster (Prio 2),
      tagesweiter 3-Erlös-Vergleich Terminvertrag vs. Intraday (Prio 3).
    """
    dt = 0.25
    cap_kwh = float(battery_params["capacity_kwh"])
    p_ch_max = float(battery_params["max_charge_kw"])
    p_dis_max = float(battery_params["max_discharge_kw"])
    p_rate = max(p_ch_max, p_dis_max)
    eta_c = float(battery_params["eta_c"])
    eta_d = float(battery_params["eta_d"])
    eta_rt = float(battery_params.get("eta_rt", eta_c * eta_d))
    soc_min = float(battery_params["soc_min"])
    soc_max = float(battery_params["soc_max"])
    p_nap = float(battery_params["p_nap_kw"])
    p_ps_limit_kw = float(battery_params["p_ps_limit_kw"])
    max_daily_dis_kwh = MAX_DAILY_CYCLES * cap_kwh

    e_res_all = seasonal_prof["e_res_kwh_full"]
    p_load_avg_all = seasonal_prof["p_load_avg_full"]

    c_auto = float(market_params["c_auto_laden"])
    c_termin_inkl_su = float(market_params["c_termin_inkl_su"])
    c_ap = float(market_params["c_arbeitspreis"])
    c_su = float(market_params["c_su"])
    c_nk_ev = c_su + c_ap
    loss_factor = (1.0 / eta_rt) - 1.0 if eta_rt > 0 else 0.0
    dv_rate = float(market_params["dv_fee_pct"]) / 100.0
    c_half_dis = (LP_MIN_SPREAD_EUR_MWH / 1000.0) / (1.0 + (1.0 / eta_rt)) if eta_rt > 0 else 0.0

    timestamps = df.index
    prices_da_all = np.asarray(df["price_da_eur_kwh"], dtype=float)
    prices_id_all = np.asarray(df["price_id_eur_kwh"], dtype=float)
    loads_all = np.asarray(df["p_load_kw"], dtype=float)
    n_total = len(timestamps)

    naive_ts = _to_naive_index(timestamps)
    dates_norm = naive_ts.normalize()
    day_end_indices = dates_norm.searchsorted(dates_norm, side="right")
    is_pub_slot_arr = np.asarray((naive_ts.hour == 12) & (naive_ts.minute == 45), dtype=bool)
    year_end_positions = set(
        np.where((naive_ts.month == 12) & (naive_ts.day == 31) & (naive_ts.hour == 23) & (naive_ts.minute == 45))[0]
    )

    y_start, y_end = years_range
    idx_sim = np.where((timestamps.year >= y_start) & (timestamps.year <= y_end))[0]
    first_pos = int(idx_sim[0])
    last_pos = int(idx_sim[-1]) + 1
    out_len = last_pos - first_pos
    total_days = max(1, out_len // 96)

    p_da_full = np.zeros(n_total, dtype=float)

    out_p_ch = np.zeros(out_len, dtype=float)
    out_p_dis = np.zeros(out_len, dtype=float)
    out_p_dis_auto = np.zeros(out_len, dtype=float)
    out_p_dis_grid = np.zeros(out_len, dtype=float)
    out_p_netz_auto = np.zeros(out_len, dtype=float)
    out_p_netz_bezug = np.zeros(out_len, dtype=float)
    out_p_netz_einsp = np.zeros(out_len, dtype=float)
    out_p_netz = np.zeros(out_len, dtype=float)
    out_p_da = np.zeros(out_len, dtype=float)
    out_delta_p_id = np.zeros(out_len, dtype=float)
    out_soc = np.zeros(out_len, dtype=float)
    out_c_speicher = np.full(out_len, np.nan, dtype=float)
    out_erloes_1 = np.full(out_len, np.nan, dtype=float)
    out_erloes_2 = np.full(out_len, np.nan, dtype=float)
    out_erloes_3 = np.full(out_len, np.nan, dtype=float)

    soc_arb_0 = min(soc_max - 0.02, soc_min + float(e_res_all[first_pos]) / cap_kwh)
    current_soc = min(max(0.5, soc_arb_0), soc_max)
    first_day_end = min(n_total, int(day_end_indices[first_pos]))
    c_speicher = float(np.mean(prices_da_all[first_pos:first_day_end])) / eta_c
    current_year = timestamps[first_pos].year
    current_day = None
    current_annual_ev_peak_kw = 0.0
    prev_p_grid = 0.0
    daily_dis_kwh = 0.0

    matrix_cache: dict = {}
    da_lp_solves = 0
    id_lp_solves = 0

    # Initiale Day-Ahead-Ausgangsposition für Tag 1 (00:00–23:45)
    p_da_init, _ = optimize_day_ahead_lp(
        prices_da=prices_da_all[first_pos:first_day_end],
        e_res_arr=e_res_all[first_pos:first_day_end],
        battery_params=battery_params,
        current_soc=current_soc,
        prev_p_bess=0.0,
        max_daily_dis_kwh=max_daily_dis_kwh,
        year_end_pos=None,
        matrix_cache=matrix_cache,
    )
    p_da_full[first_pos:first_day_end] = p_da_init
    da_lp_solves += 1

    id_offset = 0
    need_id_resolve = True
    p_ch_id_arr = None
    p_dis_id_arr = None
    soc_id_arr = None
    win_id_prices = None

    for step, idx in enumerate(range(first_pos, last_pos)):
        ts_year = timestamps[idx].year
        if ts_year != current_year:
            current_year = ts_year
            current_annual_ev_peak_kw = 0.0
            need_id_resolve = True

        day_now = dates_norm[idx]
        day_end = min(n_total, int(day_end_indices[idx]))
        if current_day is None or day_now != current_day:
            current_day = day_now
            daily_dis_kwh = 0.0
            need_id_resolve = True

        # --- STUFE 2: TAGESWEITE INTRADAY-RE-OPTIMIERUNG (96 VIERTELSTUNDEN + FINANCIAL TRADE) ---
        if need_id_resolve or p_ch_id_arr is None or id_offset >= len(p_ch_id_arr):
            win_id_prices = prices_id_all[idx:day_end]
            day_start_id = int(dates_norm.searchsorted(day_now, side="left"))
            v_end = max(0.0, float(np.median(prices_id_all[day_start_id:day_end]))) * eta_d

            ye_rel_id = None
            for pos in range(idx, day_end):
                if pos in year_end_positions:
                    ye_rel_id = pos - idx
                    break

            rem_cycle_kwh = max(0.0, max_daily_dis_kwh - daily_dis_kwh)
            p_ch_id_arr, p_dis_id_arr, soc_id_arr = optimize_intraday_lp(
                prices_id=win_id_prices,
                p_da_win=p_da_full[idx:day_end],
                e_res_win=e_res_all[idx:day_end],
                v_end_eur_kwh=v_end,
                battery_params=battery_params,
                current_soc=current_soc,
                prev_p_grid=prev_p_grid,
                rem_cycle_kwh=rem_cycle_kwh,
                year_end_pos=ye_rel_id,
                matrix_cache=matrix_cache,
            )
            id_offset = 0
            need_id_resolve = False
            id_lp_solves += 1

        # --- STUFE 1: TÄGLICH UM 12:45 UHR VERBINDLICHEN DA-FAHRPLAN FÜR MORGEN FIXIEREN ---
        if is_pub_slot_arr[idx]:
            tomorrow_date = day_now + pd.Timedelta(days=1)
            tom_start = int(dates_norm.searchsorted(tomorrow_date, side="left"))
            tom_end = min(n_total, int(dates_norm.searchsorted(tomorrow_date, side="right")))
            if tom_end > tom_start:
                soc_est = float(soc_id_arr[-1]) if (soc_id_arr is not None and len(soc_id_arr) > 0) else current_soc
                p_prev_mid = (
                    float(p_ch_id_arr[-1] - p_dis_id_arr[-1])
                    if (p_ch_id_arr is not None and len(p_ch_id_arr) > 0)
                    else prev_p_grid
                )

                year_end_rel = None
                for pos in range(tom_start, tom_end):
                    if pos in year_end_positions:
                        year_end_rel = pos - tom_start
                        break

                p_da_tom, _ = optimize_day_ahead_lp(
                    prices_da=prices_da_all[tom_start:tom_end],
                    e_res_arr=e_res_all[tom_start:tom_end],
                    battery_params=battery_params,
                    current_soc=soc_est,
                    prev_p_bess=p_prev_mid,
                    max_daily_dis_kwh=max_daily_dis_kwh,
                    year_end_pos=year_end_rel,
                    matrix_cache=matrix_cache,
                )
                p_da_full[tom_start:tom_end] = p_da_tom
                da_lp_solves += 1

        lam_id = prices_id_all[idx]
        p_load = loads_all[idx]
        p_ch_id = float(p_ch_id_arr[id_offset])
        p_dis_id = float(p_dis_id_arr[id_offset])
        soc_id_expected = float(soc_id_arr[id_offset])

        # Energie-, Leistungs- & Tages-Zyklenbudgets
        soc_arb_min_t = min(soc_max - 0.02, soc_min + float(e_res_all[idx]) / cap_kwh)
        e_usable_ps = max(0.0, (current_soc - soc_min) * cap_kwh)
        e_usable_arb = max(0.0, (current_soc - soc_arb_min_t) * cap_kwh)
        e_free_kwh = max(0.0, (soc_max - current_soc) * cap_kwh)
        max_ch_soc = e_free_kwh / (eta_c * dt)
        max_dis_ps = (e_usable_ps * eta_d) / dt
        max_dis_arb = (e_usable_arb * eta_d) / dt
        max_dis_cycle = max(0.0, max_daily_dis_kwh - daily_dis_kwh) / dt
        max_dis_arb_cycle = min(max_dis_arb, max_dis_cycle)

        p_ramp_lo, p_ramp_hi = _ramp_bounds_from_prev(
            prev_p_grid, min(p_ch_max, p_nap), min(p_dis_max, p_nap), p_rate
        )
        p_ps_eff = min(p_nap, max(current_annual_ev_peak_kw, p_ps_limit_kw))

        p_ch = 0.0
        p_dis_auto = 0.0
        p_dis_grid = 0.0

        p_ch = 0.0
        p_dis_auto = 0.0
        p_dis_grid = 0.0

        # 1. Peak-Shaving (Prio 1): Nur wenn EV-Last das Peak-Shaving-Ziel überschreitet
        if p_load > p_ps_eff:
            p_dis_auto = min(p_load - p_ps_eff, p_dis_max, max_dis_ps)

        # 2. Day-Ahead / Intraday-Arbitrage (Prio 2): Freie Leistung & Kapazität am Spotmarkt handeln
        rem_dis_power = max(0.0, p_dis_max - p_dis_auto)
        rem_dis_cycle = max(0.0, max_dis_arb_cycle - p_dis_auto)

        if p_dis_id > 1e-6 and lam_id > 0.0 and rem_dis_power > 1e-6 and rem_dis_cycle > 1e-6:
            p_dis_grid = min(p_dis_id, rem_dis_power, rem_dis_cycle, p_nap, -p_ramp_lo)
        elif p_ch_id > 1e-6 and p_dis_auto <= 1e-6:
            headroom = max(0.0, p_nap - p_load)
            p_ch = min(p_ch_id, p_ch_max, headroom, max_ch_soc, p_ramp_hi)


        # Saisonale Reserve wieder auffüllen, falls sie durch eine Lastspitze angegriffen wurde
        if p_dis_auto <= 1e-6 and p_dis_grid <= 1e-6 and current_soc < soc_arb_min_t - 1e-4:
            need_kw = ((soc_arb_min_t - current_soc) * cap_kwh) / (eta_c * dt)
            headroom = max(0.0, p_nap - p_load)
            p_ch = max(p_ch, min(need_kw, p_ch_max, headroom, max_ch_soc, p_ramp_hi))

        # --- BILANZ, SPEICHERPREIS, ZYKLENZÄHLER & SOC-FORTSCHREIBUNG ---
        p_dis = p_dis_auto + p_dis_grid
        p_netz_auto = max(0.0, p_load - p_dis_auto)
        p_netz_bezug = p_netz_auto + p_ch
        p_netz_einsp = p_dis_grid
        p_netz = p_netz_bezug - p_netz_einsp
        p_bess_grid = p_ch - p_dis_grid
        delta_p_id = p_bess_grid - p_da_full[idx]

        if p_ch > 1e-9:
            delta_e_ch = p_ch * eta_c * dt
            buy_cost_stored = lam_id / eta_c
            c_speicher = (e_usable_ps * c_speicher + delta_e_ch * buy_cost_stored) / (e_usable_ps + delta_e_ch)

        daily_dis_kwh += p_dis * dt
        current_soc = current_soc + (p_ch * eta_c - p_dis / eta_d) * (dt / cap_kwh)
        current_soc = min(max(current_soc, soc_min), soc_max)
        prev_p_grid = p_bess_grid

        if p_netz_auto > current_annual_ev_peak_kw:
            current_annual_ev_peak_kw = p_netz_auto

        if abs(current_soc - soc_id_expected) > 0.05 and (idx + 1 < day_end):
            need_id_resolve = True
        id_offset += 1

        out_p_ch[step] = p_ch
        out_p_dis[step] = p_dis
        out_p_dis_auto[step] = p_dis_auto
        out_p_dis_grid[step] = p_dis_grid
        out_p_netz_auto[step] = p_netz_auto
        out_p_netz_bezug[step] = p_netz_bezug
        out_p_netz_einsp[step] = p_netz_einsp
        out_p_netz[step] = p_netz
        out_p_da[step] = p_da_full[idx]
        out_delta_p_id[step] = delta_p_id
        out_soc[step] = current_soc
        out_c_speicher[step] = c_speicher if (current_soc - soc_min) * cap_kwh > 1e-3 else np.nan

        if progress_callback is not None and ((step + 1) % (96 * 30) == 0 or (step + 1) == out_len):
            day_num = min(total_days, max(1, (step + 1) // 96))
            progress_callback(day_num, total_days, current_year, current_annual_ev_peak_kw)

    e_res_sim = e_res_all[first_pos:last_pos]
    soc_res_kwh_sim = soc_min * cap_kwh + e_res_sim
    soc_res_pct_sim = (soc_res_kwh_sim / cap_kwh) * 100.0 if cap_kwh > 0 else np.zeros(out_len)

    res_df = pd.DataFrame(
        {
            "price_da_eur_kwh": prices_da_all[first_pos:last_pos],
            "price_id_eur_kwh": prices_id_all[first_pos:last_pos],
            "price_eur_kwh": prices_da_all[first_pos:last_pos],
            "p_load_kw": loads_all[first_pos:last_pos],
            "p_load_season_avg_kw": p_load_avg_all[first_pos:last_pos],
            "p_da_plan_kw": out_p_da,
            "delta_p_id_kw": out_delta_p_id,
            "p_charge_kw": out_p_ch,
            "p_discharge_kw": out_p_dis,
            "p_dis_auto_kw": out_p_dis_auto,
            "p_dis_grid_kw": out_p_dis_grid,
            "p_netz_auto_kw": out_p_netz_auto,
            "p_netz_bezug_kw": out_p_netz_bezug,
            "p_netz_einsp_kw": out_p_netz_einsp,
            "p_netz_kw": out_p_netz,
            "soc_pct": out_soc * 100.0,
            "soc_kwh": out_soc * cap_kwh,
            "e_res_kwh": e_res_sim,
            "soc_res_pct": soc_res_pct_sim,
            "soc_res_kwh": soc_res_kwh_sim,
            "c_speicher_eur_kwh": out_c_speicher,
            "erloes_1_eur_kwh": out_erloes_1,
            "erloes_2_eur_kwh": out_erloes_2,
            "erloes_3_eur_kwh": out_erloes_3,
        },
        index=timestamps[first_pos:last_pos],
    )

    sim_info = {
        "p_ps_limit_kw": round(p_ps_limit_kw, 1),
        "soc_arb_min_pct": round(soc_min * 100.0, 1),
        "max_res_kwh": round(float(np.max(e_res_sim)), 1),
        "da_lp_solves": da_lp_solves,
        "id_lp_solves": id_lp_solves,
    }
    return res_df, sim_info


def calculate_kpis_4path(
    results: pd.DataFrame,
    battery_params: dict,
    market_params: dict,
    capex_eur: float,
    opex_fix_eur_year: float,
    lifetime_years: int
) -> dict:
    """
    Exakte Abrechnung der FlexPower-Kaskade (DA fix + ID-Delta inkl. Financial Trade)
    + Terminvertrag + MiSpeL-Peak-Shaving gegen die Baseline ohne Speicher.
    """
    dt = 0.25
    cap_kwh = float(battery_params["capacity_kwh"])
    eta_rt = float(battery_params.get("eta_rt", float(battery_params["eta_c"]) * float(battery_params["eta_d"])))
    loss_factor = (1.0 / eta_rt) - 1.0 if eta_rt > 0 else 0.0

    c_auto = float(market_params["c_auto_laden"])
    c_termin_inkl_su = float(market_params["c_termin_inkl_su"])
    c_ap = float(market_params["c_arbeitspreis"])
    c_su = float(market_params["c_su"])
    c_termin_energie = max(0.0, c_termin_inkl_su - c_su)
    c_nk_ev = c_su + c_ap
    c_netz_auto_ges = c_termin_inkl_su + c_ap
    dv_fee_pct = float(market_params["dv_fee_pct"])
    c_peak = float(market_params["c_leistungspreis"])

    yearly_rows = []
    baseline_rows = []

    for year, df_y in results.groupby(results.index.year):
        lam_da = df_y["price_da_eur_kwh"]
        lam_id = df_y["price_id_eur_kwh"]

        # --- BASELINE: LADEPARK OHNE SPEICHER (FIXER TERMINVERTRAG + NETZENTGELT) ---
        e_last_kwh = float((df_y["p_load_kw"] * dt).sum())
        peak_ohne_kw = float(df_y["p_load_kw"].max())
        ev_umsatz_eur = float((c_auto * df_y["p_load_kw"] * dt).sum())
        arbeit_kosten_ohne_eur = float((c_netz_auto_ges * df_y["p_load_kw"] * dt).sum())
        leistung_kosten_ohne_eur = c_peak * peak_ohne_kw
        stromkosten_gesamt_ohne_eur = arbeit_kosten_ohne_eur + leistung_kosten_ohne_eur
        gewinn_ohne_bess_eur = ev_umsatz_eur - stromkosten_gesamt_ohne_eur
        avg_strompreis_ohne_ct = (
            (stromkosten_gesamt_ohne_eur / e_last_kwh) * 100.0 if e_last_kwh > 0 else 0.0
        )

        baseline_rows.append({
            "Jahr": int(year),
            "Lademenge (MWh)": round(e_last_kwh / 1000.0, 1),
            "Max. Last (kW)": round(peak_ohne_kw, 1),
            "Ladeumsatz (€)": round(ev_umsatz_eur, 2),
            "Arbeitsstromkosten (€)": round(arbeit_kosten_ohne_eur, 2),
            "Leistungspreiskosten (€)": round(leistung_kosten_ohne_eur, 2),
            "Stromkosten gesamt (€)": round(stromkosten_gesamt_ohne_eur, 2),
            "Ø Strompreis (ct/kWh)": round(avg_strompreis_ohne_ct, 2),
            "Jahresgewinn ohne Speicher (€)": round(gewinn_ohne_bess_eur, 2),
        })

                # --- MIT SPEICHER (DA + ID-DELTA + MISPEL PEAK-SHAVING) ---
        peak_mit_ev_kw = float(df_y["p_netz_auto_kw"].max())
        peak_ersparnis_eur = max(0.0, (peak_ohne_kw - peak_mit_ev_kw) * c_peak)

        da_erloes_eur = float(((-df_y["p_da_plan_kw"]) * dt * lam_da).sum())
        id_delta_erloes_eur = float(((-df_y["delta_p_id_kw"]) * dt * lam_id).sum())
        energie_arbitrage_brutto_eur = da_erloes_eur + id_delta_erloes_eur

        ev_termin_ersparnis_eur = 0.0
        ev_verlust_nk_eur = 0.0

        dv_kosten_eur = max(0.0, energie_arbitrage_brutto_eur) * (dv_fee_pct / 100.0)
        opex_gesamt_eur = float(opex_fix_eur_year) + dv_kosten_eur

        bess_netto_cashflow_eur = peak_ersparnis_eur + energie_arbitrage_brutto_eur - opex_gesamt_eur
        ladepark_gesamtgewinn_eur = gewinn_ohne_bess_eur + bess_netto_cashflow_eur

        e_netz_auto_mwh = float((df_y["p_netz_auto_kw"] * dt).sum()) / 1000.0
        e_bess_auto_kwh = float((df_y["p_dis_auto_kw"] * dt).sum())
        e_bess_auto_mwh = e_bess_auto_kwh / 1000.0
        e_bess_netz_mwh = float((df_y["p_dis_grid_kw"] * dt).sum()) / 1000.0
        e_netz_bess_mwh = float((df_y["p_charge_kw"] * dt).sum()) / 1000.0
        full_cycles = float((df_y["p_discharge_kw"] * dt).sum()) / cap_kwh if cap_kwh > 0 else 0.0


        yearly_rows.append({
            "Jahr": int(year),
            "Peak_ohne_kW": round(peak_ohne_kw, 1),
            "Peak_mit_kW": round(peak_mit_ev_kw, 1),
            "Peak_Ersparnis_EUR": round(peak_ersparnis_eur, 2),
            "DA_Erlös_EUR": round(da_erloes_eur, 2),
            "ID_Delta_Erlös_EUR": round(id_delta_erloes_eur, 2),
            "EV_Termin_Ersparnis_EUR": round(ev_termin_ersparnis_eur, 2),
            "EV_Verlust_NK_EUR": round(ev_verlust_nk_eur, 2),
            "Energie_Arbitrage_EUR": round(energie_arbitrage_brutto_eur, 2),
            "DV_Kosten_EUR": round(dv_kosten_eur, 2),
            "OPEX_Gesamt_EUR": round(opex_gesamt_eur, 2),
            "BESS_Netto_Cashflow_EUR": round(bess_netto_cashflow_eur, 2),
            "Ladepark_Gesamtgewinn_EUR": round(ladepark_gesamtgewinn_eur, 2),
            "Netz_zu_Auto_MWh": round(e_netz_auto_mwh, 1),
            "BESS_zu_Auto_MWh": round(e_bess_auto_mwh, 1),
            "BESS_zu_Netz_MWh": round(e_bess_netz_mwh, 1),
            "Netz_zu_BESS_MWh": round(e_netz_bess_mwh, 1),
            "Vollzyklen": round(full_cycles, 1),
        })

    yearly_df = pd.DataFrame(yearly_rows).set_index("Jahr")
    baseline_yearly_df = pd.DataFrame(baseline_rows).set_index("Jahr")

    avg_cf = float(yearly_df["BESS_Netto_Cashflow_EUR"].mean())
    avg_ladepark_mit = float(yearly_df["Ladepark_Gesamtgewinn_EUR"].mean())
    avg_gewinn_ohne = float(baseline_yearly_df["Jahresgewinn ohne Speicher (€)"].mean())
    avg_cycles_year = float(yearly_df["Vollzyklen"].mean())
    capex_val = float(capex_eur)
    n_years = int(lifetime_years)

    summary = {
        "capex_gesamt_eur": round(capex_val, 2),
        "betriebsdauer_jahre": n_years,
        "durchschnitt_peak_ersparnis_eur": round(float(yearly_df["Peak_Ersparnis_EUR"].mean()), 2),
        "durchschnitt_da_erloes_eur": round(float(yearly_df["DA_Erlös_EUR"].mean()), 2),
        "durchschnitt_id_delta_eur": round(float(yearly_df["ID_Delta_Erlös_EUR"].mean()), 2),
        "durchschnitt_ev_termin_ersparnis_eur": round(float(yearly_df["EV_Termin_Ersparnis_EUR"].mean()), 2),
        "durchschnitt_energie_arbitrage_eur": round(float(yearly_df["Energie_Arbitrage_EUR"].mean()), 2),
        "durchschnitt_dv_kosten_eur": round(float(yearly_df["DV_Kosten_EUR"].mean()), 2),
        "durchschnitt_opex_gesamt_eur": round(float(yearly_df["OPEX_Gesamt_EUR"].mean()), 2),
        "durchschnitt_bess_netto_cf_eur": round(avg_cf, 2),
        "durchschnitt_ladepark_gewinn_eur": round(avg_ladepark_mit, 2),
        "durchschnitt_vollzyklen": round(avg_cycles_year, 1),
        "durchschnitt_zyklen_pro_tag": round(avg_cycles_year / 365.25, 2),
        "amortisation_jahre": (
            round(capex_val / avg_cf, 1) if capex_val > 0 and avg_cf > 0 else None
        ),
        "gesamtgewinn_bess_eur": round((avg_cf * n_years) - capex_val, 2),
    }

    baseline_summary = {
        "durchschnitt_lademenge_mwh": round(float(baseline_yearly_df["Lademenge (MWh)"].mean()), 1),
        "durchschnitt_peak_ohne_kw": round(float(baseline_yearly_df["Max. Last (kW)"].mean()), 1),
        "durchschnitt_ladeumsatz_eur": round(float(baseline_yearly_df["Ladeumsatz (€)"].mean()), 2),
        "durchschnitt_arbeit_kosten_eur": round(float(baseline_yearly_df["Arbeitsstromkosten (€)"].mean()), 2),
        "durchschnitt_leistung_kosten_eur": round(float(baseline_yearly_df["Leistungspreiskosten (€)"].mean()), 2),
        "durchschnitt_stromkosten_gesamt_eur": round(float(baseline_yearly_df["Stromkosten gesamt (€)"].mean()), 2),
        "durchschnitt_strompreis_ct": round(float(baseline_yearly_df["Ø Strompreis (ct/kWh)"].mean()), 2),
        "durchschnitt_gewinn_ohne_bess_eur": round(avg_gewinn_ohne, 2),
        "gesamtgewinn_ohne_bess_eur": round(avg_gewinn_ohne * n_years, 2),
        "gesamtgewinn_mit_bess_inkl_capex_eur": round((avg_ladepark_mit * n_years) - capex_val, 2),
    }

    return {
        "yearly": yearly_df,
        "baseline_yearly": baseline_yearly_df,
        "summary": summary,
        "baseline_summary": baseline_summary,
    }


def optimize_peak_shaving_limit(
    df: pd.DataFrame,
    battery_params: dict,
    market_params: dict,
    capex_eur: float,
    opex_fix_eur_year: float,
    lifetime_years: int,
    status_callback=None
) -> Tuple[float, dict, pd.DataFrame]:
    """
    Ermittelt direkt aus der Erlösfunktion, ob und wie viel Peak-Shaving sich rentiert:
    - Vergleicht 'Kein Peak-Shaving' gegen gestaffelte Spitzenlast-Ziele.
    - Berücksichtigt dabei automatisch die jeweils nötige saisonale Energiereserve und
      wählt das Peak-Shaving-Ziel mit maximalem Netto-Cashflow.
    """
    p_nap = float(battery_params["p_nap_kw"])
    p_dis_max = float(battery_params["max_discharge_kw"])
    p_load_max = float(df.loc["2023":"2025", "p_load_kw"].max())
    c_peak = float(market_params["c_leistungspreis"])

    p_ps_upper = round(min(p_nap, p_load_max), 1)
    p_ps_lower = round(max(0.0, p_load_max - p_dis_max), 1)

    if c_peak <= 1e-6 or p_ps_upper <= p_ps_lower + 1.0:
        prof = prepare_seasonal_reserve(df, battery_params, p_ps_upper)
        screen_df = pd.DataFrame([{
            "Peak-Shaving-Ziel (kW)": p_ps_upper,
            "Status": "Optimum (kein Leistungspreis)",
            "Max. Reserve (kWh)": round(float(np.max(prof["e_res_kwh_4x96"])), 1),
            "EV-Spitze 2025 (kW)": np.nan,
            "Peak-Shaving 2025 (€)": 0.0,
            "Arbitrage & EV 2025 (€)": np.nan,
            "Netto-Cashflow 2025 (€)": np.nan,
        }])
        return p_ps_upper, prof, screen_df

    candidates = [p_ps_upper]
    for frac in PS_SCREEN_FRACTIONS:
        val = round((p_load_max * frac) / 10.0) * 10.0
        if p_ps_lower < val < p_ps_upper - 5.0:
            candidates.append(float(val))
    if p_ps_lower < p_ps_upper - 5.0:
        candidates.append(p_ps_lower)

    candidates = sorted({round(c, 1) for c in candidates}, reverse=True)

    best_cf = -np.inf
    best_p_ps = candidates[0]
    best_prof = prepare_seasonal_reserve(df, battery_params, best_p_ps)
    rows = []

    for idx_c, p_ps_cand in enumerate(candidates):
        if status_callback is not None:
            status_callback(idx_c + 1, len(candidates), p_ps_cand)

        prof = prepare_seasonal_reserve(df, battery_params, p_ps_cand)
        cand_bparams = dict(battery_params)
        cand_bparams["p_ps_limit_kw"] = float(p_ps_cand)
        cand_bparams["soc_ps_reserve"] = 0.0

        res_2025, _ = run_4path_simulation(
            df=df,
            battery_params=cand_bparams,
            market_params=market_params,
            seasonal_prof=prof,
            years_range=(2025, 2025),
            progress_callback=None,
        )
        kpis_25 = calculate_kpis_4path(
            results=res_2025,
            battery_params=cand_bparams,
            market_params=market_params,
            capex_eur=capex_eur,
            opex_fix_eur_year=opex_fix_eur_year,
            lifetime_years=lifetime_years,
        )
        s25 = kpis_25["summary"]
        cf_25 = float(s25["durchschnitt_bess_netto_cf_eur"])
        peak_mit_25 = float(kpis_25["yearly"]["Peak_mit_kW"].iloc[0])

        is_no_ps = abs(p_ps_cand - p_load_max) < 1.0
        rows.append({
            "Peak-Shaving-Ziel (kW)": p_ps_cand,
            "Status": "Kein Peak-Shaving" if is_no_ps else "Geprüft",
            "Max. Reserve (kWh)": round(float(np.max(prof["e_res_kwh_4x96"])), 1),
            "EV-Spitze 2025 (kW)": round(peak_mit_25, 1),
            "Peak-Shaving 2025 (€)": s25["durchschnitt_peak_ersparnis_eur"],
            "Arbitrage & EV 2025 (€)": s25["durchschnitt_energie_arbitrage_eur"],
            "Netto-Cashflow 2025 (€)": cf_25,
        })

        if cf_25 > best_cf + 1e-6:
            best_cf = cf_25
            best_p_ps = p_ps_cand
            best_prof = prof

    screen_df = pd.DataFrame(rows)
    opt_mask = screen_df["Peak-Shaving-Ziel (kW)"] == best_p_ps
    screen_df.loc[opt_mask, "Status"] = [
        "Optimum (kein Peak-Shaving)" if st_val == "Kein Peak-Shaving" else "Erlösoptimum"
        for st_val in screen_df.loc[opt_mask, "Status"]
    ]
    return best_p_ps, best_prof, screen_df


df_base = get_base_data()


# ==============================================================================
# SEITE 1: PROJEKTDATEN, NETZANSCHLUSS, STROMPREISE, SPEICHER & KOSTEN
# ==============================================================================
def render_input_page():
    st.title("Batteriespeicher-Potenzialanalyse")
    p_load_max_data = float(df_base["p_load_kw"].max())
    st.caption(
        f"Datengrundlage: {len(df_base):,} Viertelstunden (2023–2025 | Day-Ahead 15-Min + Intraday-Re-Optimierung | "
        f"Max. EV-Lastspitze: {p_load_max_data:.1f} kW) | "
        f"Zyklenlimit: max. {MAX_DAILY_CYCLES:.1f} Zyklen/Tag | Peak-Shaving & saisonale Reserve automatisch erlösoptimal".replace(",", ".")
    )

    # --- 1. PROJEKTDATEN & LAUFZEIT ---
    st.subheader("1. Projektdaten & Laufzeit")
    col1, col2, col3, col4 = st.columns([1.2, 1.2, 1.4, 0.8])
    with col1:
        project_name = st.text_input("Projektname", value=st.session_state.get("project_name", "Ladepark Am Listholze 64"))
    with col2:
        customer = st.text_input("Kunde", value=st.session_state.get("customer", "enercity Elektromobilität"))
    with col3:
        address = st.text_input("Adresse", value=st.session_state.get("address", "Am Listholze 64, Hannover"))
    with col4:
        lifetime_years = st.number_input(
            "Laufzeit (Jahre)",
            min_value=1, max_value=30,
            value=int(st.session_state.get("lifetime_years", 15)), step=1
        )

    st.divider()

    # --- 2. NETZANSCHLUSS & STROMPREISE ---
    st.subheader("2. Netzanschluss & Strompreise")
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        s_nap_kva = st.number_input(
            "Netzanschluss (kVA)",
            min_value=100.0, max_value=20000.0,
            value=float(st.session_state.get("s_nap_kva", 1600.0)), step=100.0
        )
    with m2:
        c_auto_ct = st.number_input(
            "Ladetarif E-Autos (ct/kWh, netto)",
            min_value=0.0, max_value=150.0,
            value=float(st.session_state.get("c_auto_ct", 49.0)), step=1.0
        )
    with m3:
        c_peak_eur_kw = st.number_input(
            "Leistungspreis (€/kW/Jahr)",
            min_value=0.0, max_value=500.0,
            value=float(st.session_state.get("c_peak_eur_kw", 120.0)), step=10.0
        )
    with m4:
        c_ap_ct = st.number_input(
            "Arbeitspreis Netz (ct/kWh)",
            min_value=0.0, max_value=30.0,
            value=float(st.session_state.get("c_ap_ct", 3.5)), step=0.1, format="%.2f"
        )

    p_nap_kw = round(s_nap_kva * COS_PHI_FIXED, 1)
    c_termin_ct = C_TERMIN_CT_FIXED
    c_su_ct = C_SU_CT_FIXED
    c_termin_energie_ct = max(0.0, c_termin_ct - c_su_ct)
    st.caption(
        f"**Wirkleistung Netzanschluss (cos φ = {COS_PHI_FIXED:.2f} fix):** {p_nap_kw:,.1f} kW  |  "
        f"**Terminpreis Strom (fix):** {c_termin_ct:.2f} ct/kWh "
        f"*(inkl. {c_su_ct:.2f} ct/kWh Steuern & Umlagen; Energieanteil: {c_termin_energie_ct:.2f} ct/kWh)*  |  "
        f"**EV-Netzbezug gesamt:** {c_termin_ct + c_ap_ct:.2f} ct/kWh  |  "
        f"**Rampe:** {RAMP_RATE_PCT_PER_MIN:.0f} %/min  |  **Intraday:** Tages-Re-Optimierung ({ID_BID_ASK_EUR_MWH:.0f} €/MWh Bid-Ask)".replace(",", ".")
    )

    st.divider()

    # --- 3. BATTERIESPEICHER ---
    st.subheader("3. Batteriespeicher")
    p1, p2, p3 = st.columns(3)
    with p1:
        capacity_kwh = st.number_input(
            "Speicherkapazität (kWh)", min_value=50.0,
            value=float(st.session_state.get("capacity_kwh", 2400.0)), step=50.0
        )
    with p2:
        p_ch_max = st.number_input(
            "Ladeleistung (kW)", min_value=25.0,
            value=float(st.session_state.get("p_ch_max", 1200.0)), step=25.0
        )
    with p3:
        p_dis_max = st.number_input(
            "Entladeleistung (kW)", min_value=25.0,
            value=float(st.session_state.get("p_dis_max", 1200.0)), step=25.0
        )

    s1, s2 = st.columns(2)
    with s1:
        eta_rt_pct = st.slider(
            "Roundtrip-Wirkungsgrad (%)", min_value=60, max_value=98,
            value=int(st.session_state.get("eta_rt_pct", 85))
        )
    with s2:
        soc_range = st.slider(
            "SoC-Grenzen (%)", min_value=0, max_value=100,
            value=tuple(st.session_state.get("soc_range", (10, 90)))
        )

    eta_rt = eta_rt_pct / 100.0
    eta_one_way = float(np.sqrt(eta_rt))

    battery_params = {
        "capacity_kwh": float(capacity_kwh),
        "max_charge_kw": float(p_ch_max),
        "max_discharge_kw": float(p_dis_max),
        "eta_rt": eta_rt,
        "eta_c": eta_one_way,
        "eta_d": eta_one_way,
        "soc_min": soc_range[0] / 100.0,
        "soc_max": soc_range[1] / 100.0,
        "soc_ps_reserve": 0.0,
        "p_nap_kw": float(p_nap_kw),
        "p_ps_limit_kw": float(min(p_nap_kw, p_load_max_data)),
    }

    st.divider()

    # --- 4. KOSTENSTRUKTUR (CAPEX & OPEX) ---
    st.subheader("4. Kostenstruktur (CAPEX & OPEX)")
    st.caption("Trage Beträge direkt in die Tabellen ein. Über die unterste Zeile lassen sich weitere Positionen ergänzen.")

    col_capex, col_opex = st.columns(2)
    with col_capex:
        st.markdown("**CAPEX – Einmalige Investitionskosten**")
        edited_capex = st.data_editor(
            st.session_state.capex_table,
            key="capex_editor",
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True,
            height=390,
            column_config={
                "Position": st.column_config.TextColumn("Position", width="large"),
                "Betrag (€)": st.column_config.NumberColumn("Betrag (€)", min_value=0.0, step=1000.0, format="%.0f €"),
            },
        )
        capex_breakdown = _df_to_cost_dict(edited_capex, "Betrag (€)", "Weitere CAPEX-Position")
        capex_total = float(sum(capex_breakdown.values()))
        netz_fee_val = float(capex_breakdown.get(NETZ_FEE_KEY, 0.0))
        st.markdown(f"**CAPEX gesamt:** {fmt_eur(capex_total)}")
        if netz_fee_val > 0:
            st.caption(
                f"Im Netzanschluss-Vergleich wird die eingetragene Netzanschlusspauschale "
                f"({fmt_eur(netz_fee_val)} bei {s_nap_kva:,.0f} kVA) proportional skaliert.".replace(",", ".")
            )
        else:
            st.caption("Keine Netzanschlusspauschale eingetragen – alle Netzanschluss-Varianten nutzen denselben CAPEX.")

    with col_opex:
        st.markdown("**OPEX – Laufende jährliche Kosten**")
        edited_opex = st.data_editor(
            st.session_state.opex_table,
            key="opex_editor",
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True,
            height=390,
            column_config={
                "Position": st.column_config.TextColumn("Position", width="large"),
                "Betrag (€/Jahr)": st.column_config.NumberColumn("Betrag (€/Jahr)", min_value=0.0, step=250.0, format="%.0f €"),
            },
        )
        dv_fee_pct = st.number_input(
            "Direktvermarktung (% vom Erlös)",
            min_value=0.0, max_value=100.0,
            value=float(st.session_state.get("dv_fee_pct", 2.0)), step=0.5
        )
        opex_fix_total = float(
            pd.to_numeric(edited_opex["Betrag (€/Jahr)"], errors="coerce").fillna(0.0).clip(lower=0.0).sum()
        )
        st.markdown(f"**Fixe OPEX:** {fmt_eur(opex_fix_total)} / Jahr  + **{dv_fee_pct:.1f} %** Direktvermarktung")

    st.divider()

    if st.button("Simulation starten", type="primary", use_container_width=True):
        opex_breakdown = _df_to_cost_dict(edited_opex, "Betrag (€/Jahr)", "Weitere OPEX-Position")
        market_params = {
            "c_auto_laden": c_auto_ct / 100.0,
            "c_termin_inkl_su": c_termin_ct / 100.0,
            "c_arbeitspreis": c_ap_ct / 100.0,
            "c_su": c_su_ct / 100.0,
            "c_leistungspreis": float(c_peak_eur_kw),
            "dv_fee_pct": float(dv_fee_pct),
        }

        st.session_state.project_name = project_name
        st.session_state.customer = customer
        st.session_state.address = address
        st.session_state.lifetime_years = int(lifetime_years)
        st.session_state.s_nap_kva = float(s_nap_kva)
        st.session_state.p_nap_kw = float(p_nap_kw)
        st.session_state.c_auto_ct = float(c_auto_ct)
        st.session_state.c_peak_eur_kw = float(c_peak_eur_kw)
        st.session_state.c_ap_ct = float(c_ap_ct)
        st.session_state.dv_fee_pct = float(dv_fee_pct)

        st.session_state.capacity_kwh = float(capacity_kwh)
        st.session_state.p_ch_max = float(p_ch_max)
        st.session_state.p_dis_max = float(p_dis_max)
        st.session_state.eta_rt_pct = int(eta_rt_pct)
        st.session_state.soc_range = tuple(soc_range)

        st.session_state.battery_params = battery_params
        st.session_state.market_params = market_params
        st.session_state.capex_table = edited_capex.copy()
        st.session_state.opex_table = edited_opex.copy()
        st.session_state.capex_breakdown = capex_breakdown
        st.session_state.opex_breakdown = opex_breakdown
        st.session_state.capex_eur = float(capex_total)
        st.session_state.capex_netz_fee_eur = float(netz_fee_val)
        st.session_state.opex_fix_eur_year = float(opex_fix_total)

        st.session_state.page = "calculating"
        st.rerun()


# ==============================================================================
# SEITE 2: SCHEMABILD & BERECHNUNG
# ==============================================================================
def render_calculating_page():
    st.title("Optimierung & Simulation läuft...")
    st.caption(
        f"Projekt: {st.session_state.project_name} | Kunde: {st.session_state.customer} | "
        f"Netzanschluss: {st.session_state.s_nap_kva:,.0f} kVA ({st.session_state.p_nap_kw:,.1f} kW bei cos φ = {COS_PHI_FIXED:.2f}) | "
        f"Max. {MAX_DAILY_CYCLES:.1f} Zyklen/Tag | Terminpreis: {C_TERMIN_CT_FIXED:.0f} ct/kWh".replace(",", ".")
    )

    svg_schematic = """
<div style="display:flex; justify-content:center; padding:20px 0;">
<svg viewBox="0 0 860 290" width="100%" style="max-width:820px; background:#f8fafc; border:1px solid #e2e8f0; border-radius:14px;">
  <line x1="210" y1="125" x2="340" y2="125" stroke="#0284c7" stroke-width="4" stroke-dasharray="8,5" />
  <line x1="350" y1="165" x2="220" y2="165" stroke="#ea580c" stroke-width="4" stroke-dasharray="8,5" />
  <line x1="525" y1="145" x2="650" y2="145" stroke="#059669" stroke-width="4" stroke-dasharray="8,5" />
  <path d="M 125 80 Q 435 12 740 80" fill="none" stroke="#64748b" stroke-width="3" stroke-dasharray="6,5" />

  <polygon points="335,118 350,125 335,132" fill="#0284c7" />
  <polygon points="225,158 210,165 225,172" fill="#ea580c" />
  <polygon points="645,138 660,145 645,152" fill="#059669" />

  <rect x="40" y="80" width="170" height="130" rx="12" fill="#ffffff" stroke="#334155" stroke-width="2.5" />
  <text x="125" y="130" text-anchor="middle" font-family="sans-serif" font-size="16" font-weight="bold" fill="#0f172a">Netzanschluss</text>
  <text x="125" y="154" text-anchor="middle" font-family="sans-serif" font-size="12" fill="#475569">Day-Ahead → Intraday</text>

  <rect x="345" y="65" width="180" height="160" rx="12" fill="#ecfdf5" stroke="#059669" stroke-width="3" />
  <text x="435" y="132" text-anchor="middle" font-family="sans-serif" font-size="16" font-weight="bold" fill="#065f46">Batteriespeicher</text>
  <text x="435" y="156" text-anchor="middle" font-family="sans-serif" font-size="12" fill="#047857">Tages-Re-Opt + Glattstellung</text>
  <text x="435" y="175" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#047857">Max. 2 Zyklen/Tag | Reserve</text>

  <rect x="660" y="80" width="160" height="130" rx="12" fill="#ffffff" stroke="#334155" stroke-width="2.5" />
  <text x="740" y="135" text-anchor="middle" font-family="sans-serif" font-size="16" font-weight="bold" fill="#0f172a">Ladesäulen</text>
  <text x="740" y="159" text-anchor="middle" font-family="sans-serif" font-size="12" fill="#475569">18 ct Terminvertrag</text>

  <text x="435" y="38" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#475569">Netz → Auto</text>
  <text x="275" y="115" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#0284c7">Laden (DA/ID)</text>
  <text x="275" y="185" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#ea580c">Rückspeisung</text>
  <text x="590" y="135" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#059669">Peak-Shaving / EV</text>
</svg>
</div>
"""
    st.markdown(svg_schematic, unsafe_allow_html=True)

    progress_bar = st.progress(0.0)
    status_text = st.empty()

    base_bparams = dict(st.session_state.battery_params)
    mparams = st.session_state.market_params
    s_nap_base = round(float(st.session_state.s_nap_kva), 1)
    p_ch_max = float(base_bparams["max_charge_kw"])
    p_dis_max = float(base_bparams["max_discharge_kw"])
    p_load_max = float(df_base.loc["2023":"2025", "p_load_kw"].max())

    snap_variants = generate_snap_variants(s_nap_base, p_load_max, p_dis_max)
    unconstrained_cap = max(p_ch_max + p_load_max, p_dis_max)
    eff_keys = [round(min(round(s * COS_PHI_FIXED, 1), unconstrained_cap), 2) for s in snap_variants]
    unique_sim_total = max(1, len(set(eff_keys)))
    sim_cache = {}
    sim_done_count = 0

    sensitivity_rows = []
    base_results_3y = None
    base_kpis = None
    base_sim_info = None
    base_seasonal_prof = None
    base_ps_screening_df = None
    base_bparams_final = None

    for s_nap_var in snap_variants:
        p_nap_var = round(float(s_nap_var) * COS_PHI_FIXED, 1)
        eff_key = round(min(p_nap_var, unconstrained_cap), 2)
        capex_var = calc_variant_capex(
            capex_base_total=st.session_state.capex_eur,
            netz_fee_base=st.session_state.capex_netz_fee_eur,
            s_nap_base=s_nap_base,
            s_nap_var=s_nap_var,
        )

        if eff_key not in sim_cache:
            var_bparams = dict(base_bparams)
            var_bparams["p_nap_kw"] = float(p_nap_var)
            sim_idx = sim_done_count

            def ps_status(c_idx: int, c_total: int, p_ps_cand: float):
                overall = (sim_idx + 0.30 * (c_idx / max(c_total, 1))) / unique_sim_total
                progress_bar.progress(min(overall, 1.0))
                status_text.text(
                    f"Netzanschluss {s_nap_var:,.0f} kVA ({p_nap_var:,.0f} kW) – "
                    f"Optimiere Peak-Shaving-Ziel ({c_idx}/{c_total}: {p_ps_cand:.0f} kW)...".replace(",", ".")
                )

            opt_p_ps, opt_prof, ps_screen_df = optimize_peak_shaving_limit(
                df=df_base,
                battery_params=var_bparams,
                market_params=mparams,
                capex_eur=capex_var,
                opex_fix_eur_year=st.session_state.opex_fix_eur_year,
                lifetime_years=st.session_state.lifetime_years,
                status_callback=ps_status,
            )
            var_bparams["p_ps_limit_kw"] = float(opt_p_ps)
            var_bparams["soc_ps_reserve"] = 0.0

            def update_progress(day: int, total: int, year: int, current_peak: float):
                overall = (sim_idx + 0.30 + 0.70 * (day / max(total, 1))) / unique_sim_total
                progress_bar.progress(min(overall, 1.0))
                status_text.text(
                    f"Simuliere {s_nap_var:,.0f} kVA ({p_nap_var:,.0f} kW | Opt. Peak-Shaving: {opt_p_ps:.0f} kW | "
                    f"Lauf {sim_idx + 1}/{unique_sim_total} | Jahr {year} | EV-Spitze: {current_peak:.1f} kW)...".replace(",", ".")
                )

            raw_res, sim_info = run_4path_simulation(
                df=df_base,
                battery_params=var_bparams,
                market_params=mparams,
                seasonal_prof=opt_prof,
                years_range=(2023, 2025),
                progress_callback=update_progress,
            )
            sim_cache[eff_key] = (raw_res.loc["2023":"2025"], sim_info, opt_p_ps, opt_prof, ps_screen_df)
            sim_done_count += 1

        res_3y_var, sim_info_var, opt_p_ps_var, opt_prof_var, ps_screen_var = sim_cache[eff_key]

        var_bparams_kpi = dict(base_bparams)
        var_bparams_kpi["p_nap_kw"] = float(p_nap_var)
        var_bparams_kpi["p_ps_limit_kw"] = float(opt_p_ps_var)
        var_bparams_kpi["soc_ps_reserve"] = 0.0

        kpis_var = calculate_kpis_4path(
            results=res_3y_var,
            battery_params=var_bparams_kpi,
            market_params=mparams,
            capex_eur=capex_var,
            opex_fix_eur_year=st.session_state.opex_fix_eur_year,
            lifetime_years=st.session_state.lifetime_years,
        )
        s_var = kpis_var["summary"]
        is_base = abs(s_nap_var - s_nap_base) < 1e-3

        sensitivity_rows.append({
            "Netzanschluss (kVA)": float(s_nap_var),
            "Wirkleistung (kW)": float(p_nap_var),
            "Status": "Basis" if is_base else "Variation",
            "Opt. Peak-Shaving (kW)": float(opt_p_ps_var),
            "CAPEX gesamt (€)": round(capex_var, 2),
            "Ø Arbitrage & EV (€/J.)": s_var["durchschnitt_energie_arbitrage_eur"],
            "Ø Peak-Shaving (€/J.)": s_var["durchschnitt_peak_ersparnis_eur"],
            "Ø OPEX (€/J.)": s_var["durchschnitt_opex_gesamt_eur"],
            "Ø Netto-Cashflow (€/J.)": s_var["durchschnitt_bess_netto_cf_eur"],
            "Amortisation (J.)": s_var["amortisation_jahre"],
            f"Gesamtgewinn ({s_var['betriebsdauer_jahre']} J.) (€)": s_var["gesamtgewinn_bess_eur"],
            "Ø Vollzyklen / J.": s_var["durchschnitt_vollzyklen"],
        })

        if is_base:
            base_results_3y = res_3y_var
            base_kpis = kpis_var
            base_sim_info = sim_info_var
            base_seasonal_prof = opt_prof_var
            base_ps_screening_df = ps_screen_var
            base_bparams_final = var_bparams_kpi

    progress_bar.progress(1.0)
    val_report_df, val_kpis = validate_4path_simulation(
        res_df=base_results_3y,
        battery_params=base_bparams_final,
        sim_info=base_sim_info,
    )

    st.session_state.battery_params = base_bparams_final
    st.session_state.results_df = base_results_3y
    st.session_state.kpis = base_kpis
    st.session_state.sim_info = base_sim_info
    st.session_state.seasonal_prof = base_seasonal_prof
    st.session_state.ps_screening_df = base_ps_screening_df
    st.session_state.validation_report_df = val_report_df
    st.session_state.validation_kpis = val_kpis
    st.session_state.pnap_sensitivity_df = pd.DataFrame(sensitivity_rows)
    st.session_state.page = "dashboard"
    st.rerun()


# ==============================================================================
# SEITE 3: ERGEBNIS-DASHBOARD
# ==============================================================================
def _style_timeseries_fig(
    fig: go.Figure,
    title: str,
    y_title: str,
    x_range=None,
    y_range=None
) -> go.Figure:
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=15),
            x=0.0,
            xanchor="left",
            y=0.97,
            yanchor="top",
            yref="container",
        ),
        height=320,
        hovermode="x unified",
        hoverlabel=dict(bgcolor="white", font_size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
        margin=dict(l=80, r=80, t=75, b=40),
        xaxis=dict(
            range=x_range,
            automargin=False,
            showspikes=True,
            spikemode="across",
            spikesnap="cursor",
            spikethickness=1,
            spikecolor="#64748b",
            spikedash="dot",
        ),
        yaxis=dict(
            title=dict(text=y_title, standoff=10),
            range=y_range,
            automargin=False,
        ),
    )
    return fig


def render_dashboard_page():
    params = st.session_state.battery_params
    mparams = st.session_state.market_params
    kpis = st.session_state.kpis
    summary = kpis["summary"]
    df_res = st.session_state.results_df
    seasonal_prof = st.session_state.seasonal_prof
    eta_rt_display = params.get("eta_rt", params["eta_c"] * params["eta_d"]) * 100.0

    head_left, head_right = st.columns([4, 1])
    with head_left:
        st.title(f"Ergebnis-Dashboard: {st.session_state.project_name}")
        st.caption(
            f"Kunde: {st.session_state.customer} | Adresse: {st.session_state.address} | "
            f"Netzanschluss: {st.session_state.s_nap_kva:,.0f} kVA ({params['p_nap_kw']:,.1f} kW bei cos φ = {COS_PHI_FIXED:.2f}) | "
            f"Opt. Peak-Shaving-Ziel: {params['p_ps_limit_kw']:,.0f} kW | "
            f"Speicher: {params['capacity_kwh']:,.0f} kWh / {params['max_charge_kw']:,.0f} kW Laden / "
            f"{params['max_discharge_kw']:,.0f} kW Entladen ({eta_rt_display:.0f} % Wirkungsgrad) | "
            f"Max. {MAX_DAILY_CYCLES:.1f} Zyklen/Tag | Terminpreis: {C_TERMIN_CT_FIXED:.0f} ct/kWh".replace(",", ".")
        )
    with head_right:
        if st.button("Neue Berechnung", use_container_width=True):
            st.session_state.page = "input"
            st.rerun()

    # 1. KPI-Kacheln (3x3-Raster)
    st.subheader("Wirtschaftliche Kennzahlen (Ø 2023–2025)")
    amort = f"{summary['amortisation_jahre']:.1f} Jahre" if summary["amortisation_jahre"] else "nicht erreicht"

    st.caption("**Investition & Rentabilität (Speicher)**")
    r1_1, r1_2, r1_3 = st.columns(3)
    with r1_1:
        with st.container(border=True):
            st.metric("Investitionskosten (CAPEX)", fmt_eur(summary["capex_gesamt_eur"]))
            st.caption("Einmalige Gesamtinvestition")
    with r1_2:
        with st.container(border=True):
            st.metric("Amortisationszeit", amort)
            st.caption("Statisch (CAPEX / Ø Netto-Cashflow)")
    with r1_3:
        with st.container(border=True):
            st.metric(
                f"Gesamtgewinn Speicher ({summary['betriebsdauer_jahre']} J.)",
                fmt_eur(summary["gesamtgewinn_bess_eur"]),
            )
            st.caption("Kumulierter Netto-Cashflow abzgl. CAPEX")

    st.caption("**Jährliche Erlöse & Kosten (Ø / Jahr)**")
    r2_1, r2_2, r2_3 = st.columns(3)
    with r2_1:
        with st.container(border=True):
         st.metric("Ø Spot-Arbitrage-Erlös / J.", fmt_eur(summary["durchschnitt_energie_arbitrage_eur"]))
         st.caption(
             f"Day-Ahead: {fmt_eur(summary['durchschnitt_da_erloes_eur'])} | "
             f"Intraday-Delta: {fmt_eur(summary['durchschnitt_id_delta_eur'])}"
         )

    with r2_2:
        with st.container(border=True):
            st.metric("Ø Peak-Shaving-Ersparnis / J.", fmt_eur(summary["durchschnitt_peak_ersparnis_eur"]))
            st.caption(f"Automatisch gewähltes Ziel: {params['p_ps_limit_kw']:.0f} kW")
    with r2_3:
        with st.container(border=True):
            st.metric("Ø Betriebskosten (OPEX) / J.", fmt_eur(summary["durchschnitt_opex_gesamt_eur"]))
            st.caption(f"davon Direktvermarktung: {fmt_eur(summary['durchschnitt_dv_kosten_eur'])}")

    st.caption("**Jahresergebnis & Speicherbetrieb (Ø / Jahr)**")
    r3_1, r3_2, r3_3 = st.columns(3)
    with r3_1:
        with st.container(border=True):
            st.metric("Ø Netto-Cashflow / J.", fmt_eur(summary["durchschnitt_bess_netto_cf_eur"]))
            st.caption("Arbitrage & EV + Peak-Shaving − OPEX")
    with r3_2:
        with st.container(border=True):
            st.metric("Ø Ladepark-Gewinn / J.", fmt_eur(summary["durchschnitt_ladepark_gewinn_eur"]))
            st.caption("Basisgewinn Ladepark + Netto-Cashflow Speicher")
    with r3_3:
        with st.container(border=True):
            st.metric("Ø Vollzyklen / Jahr", f"{summary['durchschnitt_vollzyklen']:.1f}")
            avg_cycles_day = summary.get(
                "durchschnitt_zyklen_pro_tag",
                summary["durchschnitt_vollzyklen"] / 365.25
            )
            st.caption(
                f"Ø {avg_cycles_day:.2f} Zyklen/Tag (Limit: {MAX_DAILY_CYCLES:.1f}) | "
                f"Max. Reserve: {float(np.max(seasonal_prof['e_res_kwh_4x96'])):.0f} kWh"
            )


    # 2. Jahrestabelle (2023–2025)
    yearly_display_cols = {
        "Peak_ohne_kW": "Lastspitze ohne BESS (kW)",
        "Peak_mit_kW": "EV-Lastspitze mit BESS (kW)",
        "Peak_Ersparnis_EUR": "Peak-Shaving (€)",
        "DA_Erlös_EUR": "Day-Ahead-Erlös (€)",
        "ID_Delta_Erlös_EUR": "Intraday-Delta (€)",
        "EV_Termin_Ersparnis_EUR": "EV-Terminersparnis (€)",
        "EV_Verlust_NK_EUR": "Nebenkosten Verlust EV (€)",
        "Energie_Arbitrage_EUR": "Arbitrage- & EV-Erlös (€)",
        "DV_Kosten_EUR": "Direktvermarktung (€)",
        "OPEX_Gesamt_EUR": "OPEX gesamt (€)",
        "BESS_Netto_Cashflow_EUR": "Netto-Cashflow (€)",
        "Ladepark_Gesamtgewinn_EUR": "Ladepark-Gewinn (€)",
        "Netz_zu_Auto_MWh": "Netz → Auto (MWh)",
        "BESS_zu_Auto_MWh": "Speicher → Auto (MWh)",
        "BESS_zu_Netz_MWh": "Speicher → Netz (MWh)",
        "Netz_zu_BESS_MWh": "Netz → Speicher (MWh)",
        "Vollzyklen": "Vollzyklen",
    }
    df_yearly_display = kpis["yearly"].rename(columns=yearly_display_cols)

    with st.expander("Jahresübersicht & Energiemengen (2023–2025)", expanded=True):
        st.dataframe(
            df_yearly_display,
            use_container_width=True,
            column_config={
                "Lastspitze ohne BESS (kW)": st.column_config.NumberColumn(format="%.1f kW"),
                "EV-Lastspitze mit BESS (kW)": st.column_config.NumberColumn(format="%.1f kW"),
                "Peak-Shaving (€)": st.column_config.NumberColumn(format="%.0f €"),
                "Day-Ahead-Erlös (€)": st.column_config.NumberColumn(format="%.0f €"),
                "Intraday-Delta (€)": st.column_config.NumberColumn(format="%.0f €"),
                "EV-Terminersparnis (€)": st.column_config.NumberColumn(format="%.0f €"),
                "Nebenkosten Verlust EV (€)": st.column_config.NumberColumn(format="%.0f €"),
                "Arbitrage- & EV-Erlös (€)": st.column_config.NumberColumn(format="%.0f €"),
                "Direktvermarktung (€)": st.column_config.NumberColumn(format="%.0f €"),
                "OPEX gesamt (€)": st.column_config.NumberColumn(format="%.0f €"),
                "Netto-Cashflow (€)": st.column_config.NumberColumn(format="%.0f €"),
                "Ladepark-Gewinn (€)": st.column_config.NumberColumn(format="%.0f €"),
                "Netz → Auto (MWh)": st.column_config.NumberColumn(format="%.1f MWh"),
                "Speicher → Auto (MWh)": st.column_config.NumberColumn(format="%.1f MWh"),
                "Speicher → Netz (MWh)": st.column_config.NumberColumn(format="%.1f MWh"),
                "Netz → Speicher (MWh)": st.column_config.NumberColumn(format="%.1f MWh"),
                "Vollzyklen": st.column_config.NumberColumn(format="%.1f"),
            },
        )

    # Baseline-Vergleich (ohne Speicher)
    base_sum = kpis["baseline_summary"]
    with st.expander("Vergleich: Ladepark ohne Speicher (Baseline)", expanded=False):
        st.caption("**Wirtschaftliche Kennzahlen ohne Batteriespeicher (Ø 2023–2025, 18-ct-Terminvertrag)**")
        b1_1, b1_2, b1_3, b1_4 = st.columns(4)
        with b1_1:
            with st.container(border=True):
                st.metric("Ø Ladeumsatz / J.", fmt_eur(base_sum["durchschnitt_ladeumsatz_eur"]))
                st.caption(f"Ø Lademenge: {base_sum['durchschnitt_lademenge_mwh']:.1f} MWh / J.")
        with b1_2:
            with st.container(border=True):
                st.metric("Ø Arbeitsstromkosten / J.", fmt_eur(base_sum["durchschnitt_arbeit_kosten_eur"]))
                st.caption("18-ct-Terminvertrag + Arbeitspreis Netz")
        with b1_3:
            with st.container(border=True):
                st.metric("Ø Leistungspreiskosten / J.", fmt_eur(base_sum["durchschnitt_leistung_kosten_eur"]))
                st.caption(f"Ø Jahreshöchstlast: {base_sum['durchschnitt_peak_ohne_kw']:.1f} kW")
        with b1_4:
            with st.container(border=True):
                st.metric("Ø Strombezugspreis", f"{base_sum['durchschnitt_strompreis_ct']:.2f} ct/kWh")
                st.caption(f"Stromkosten gesamt: {fmt_eur(base_sum['durchschnitt_stromkosten_gesamt_eur'])} / J.")

        st.caption(f"**Direktvergleich: ohne vs. mit Batteriespeicher ({summary['betriebsdauer_jahre']} Jahre)**")
        b2_1, b2_2, b2_3, b2_4 = st.columns(4)
        with b2_1:
            with st.container(border=True):
                st.metric("Ø Jahresgewinn ohne Speicher", fmt_eur(base_sum["durchschnitt_gewinn_ohne_bess_eur"]))
                st.caption("Ladeumsatz − Stromkosten gesamt")
        with b2_2:
            with st.container(border=True):
                st.metric("Ø Jahresgewinn mit Speicher", fmt_eur(summary["durchschnitt_ladepark_gewinn_eur"]))
                st.caption(f"Differenz / J.: {fmt_eur(summary['durchschnitt_bess_netto_cf_eur'])}")
        with b2_3:
            with st.container(border=True):
                st.metric(
                    f"Gesamtgewinn ohne Speicher ({summary['betriebsdauer_jahre']} J.)",
                    fmt_eur(base_sum["gesamtgewinn_ohne_bess_eur"]),
                )
                st.caption("Ohne Speicher-CAPEX / -OPEX")
        with b2_4:
            with st.container(border=True):
                st.metric(
                    f"Gesamtgewinn mit Speicher ({summary['betriebsdauer_jahre']} J.)",
                    fmt_eur(base_sum["gesamtgewinn_mit_bess_inkl_capex_eur"]),
                )
                st.caption(f"Speicher-Nettovorteil (nach CAPEX): {fmt_eur(summary['gesamtgewinn_bess_eur'])}")

        st.dataframe(
            kpis["baseline_yearly"],
            use_container_width=True,
            column_config={
                "Lademenge (MWh)": st.column_config.NumberColumn(format="%.1f MWh"),
                "Max. Last (kW)": st.column_config.NumberColumn(format="%.1f kW"),
                "Ladeumsatz (€)": st.column_config.NumberColumn(format="%.0f €"),
                "Arbeitsstromkosten (€)": st.column_config.NumberColumn(format="%.0f €"),
                "Leistungspreiskosten (€)": st.column_config.NumberColumn(format="%.0f €"),
                "Stromkosten gesamt (€)": st.column_config.NumberColumn(format="%.0f €"),
                "Ø Strompreis (ct/kWh)": st.column_config.NumberColumn(format="%.2f ct/kWh"),
                "Jahresgewinn ohne Speicher (€)": st.column_config.NumberColumn(format="%.0f €"),
            },
        )

    # Netzanschluss-Vergleich (Sensitivität)
    df_pnap = st.session_state.get("pnap_sensitivity_df")
    if df_pnap is not None and not df_pnap.empty:
        profit_col = f"Gesamtgewinn ({summary['betriebsdauer_jahre']} J.) (€)"
        best_idx = df_pnap[profit_col].idxmax()
        best_row = df_pnap.loc[best_idx]

        df_pnap_disp = df_pnap.copy()
        df_pnap_disp["Status"] = [
            "Basis & Optimum" if (row["Status"] == "Basis" and idx == best_idx)
            else ("Optimum" if idx == best_idx else row["Status"])
            for idx, row in df_pnap_disp.iterrows()
        ]

        with st.expander("Netzanschluss-Vergleich (Sensitivität)", expanded=True):
            capex_note = (
                "Die eingetragene Netzanschlusspauschale wird proportional zur Scheinleistung (kVA) skaliert."
                if st.session_state.get("capex_netz_fee_eur", 0.0) > 0
                else "Da keine Netzanschlusspauschale eingetragen ist, bleibt der CAPEX über alle Varianten gleich."
            )
            st.caption(
                f"Optimum für die gewählte Speicherkonfiguration: "
                f"**{best_row['Netzanschluss (kVA)']:,.0f} kVA ({best_row['Wirkleistung (kW)']:,.0f} kW)** "
                f"mit **{fmt_eur(best_row[profit_col])}** Gesamtgewinn "
                f"(CAPEX: {fmt_eur(best_row['CAPEX gesamt (€)'])} | "
                f"Ø Netto-Cashflow: {fmt_eur(best_row['Ø Netto-Cashflow (€/J.)'])} / J.). {capex_note}".replace(",", ".")
            )

            bar_colors = [
                "#059669" if idx == best_idx else ("#2563eb" if row["Status"] == "Basis" else "#94a3b8")
                for idx, row in df_pnap.iterrows()
            ]
            fig_pnap = go.Figure()
            fig_pnap.add_trace(
                go.Bar(
                    x=df_pnap["Netzanschluss (kVA)"],
                    y=df_pnap[profit_col],
                    name=profit_col,
                    marker_color=bar_colors,
                    hovertemplate="Netzanschluss: %{x:.0f} kVA<br>Gesamtgewinn: %{y:,.0f} €<extra></extra>",
                )
            )
            fig_pnap.add_trace(
                go.Scatter(
                    x=df_pnap["Netzanschluss (kVA)"],
                    y=df_pnap["Ø Netto-Cashflow (€/J.)"],
                    mode="lines+markers",
                    name="Ø Netto-Cashflow (€/J.)",
                    yaxis="y2",
                    line=dict(color="#ea580c", width=2.2),
                    hovertemplate="Netzanschluss: %{x:.0f} kVA<br>Ø Netto-Cashflow: %{y:,.0f} €/J.<extra></extra>",
                )
            )
            fig_pnap.update_layout(
                height=310,
                margin=dict(l=60, r=60, t=35, b=40),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                xaxis=dict(title="Netzanschluss (kVA)", type="category"),
                yaxis=dict(title=profit_col),
                yaxis2=dict(
                    title="Ø Netto-Cashflow (€/J.)",
                    overlaying="y",
                    side="right",
                    showgrid=False,
                ),
            )
            st.plotly_chart(fig_pnap, use_container_width=True)

            st.dataframe(
                df_pnap_disp,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Netzanschluss (kVA)": st.column_config.NumberColumn(format="%.0f kVA"),
                    "Wirkleistung (kW)": st.column_config.NumberColumn(format="%.1f kW"),
                    "Opt. Peak-Shaving (kW)": st.column_config.NumberColumn(format="%.0f kW"),
                    "CAPEX gesamt (€)": st.column_config.NumberColumn(format="%.0f €"),
                    "Ø Arbitrage & EV (€/J.)": st.column_config.NumberColumn(format="%.0f €"),
                    "Ø Peak-Shaving (€/J.)": st.column_config.NumberColumn(format="%.0f €"),
                    "Ø OPEX (€/J.)": st.column_config.NumberColumn(format="%.0f €"),
                    "Ø Netto-Cashflow (€/J.)": st.column_config.NumberColumn(format="%.0f €"),
                    "Amortisation (J.)": st.column_config.NumberColumn(format="%.1f J."),
                    profit_col: st.column_config.NumberColumn(format="%.0f €"),
                    "Ø Vollzyklen / J.": st.column_config.NumberColumn(format="%.1f"),
                },
            )

    # Peak-Shaving-Optimierung & saisonale Energiereserve
    with st.expander("Optimiertes Peak-Shaving & saisonale Energiereserve", expanded=False):
        st.caption(
            f"Aus der Erlösfunktion automatisch ermitteltes Peak-Shaving-Ziel: "
            f"**{params['p_ps_limit_kw']:.0f} kW** "
            f"(Peak-Shaving aktiv: {'Ja' if seasonal_prof['peak_shaving_active'] else 'Nein'})."
        )
        c_ps1, c_ps2 = st.columns([1.0, 1.2])
        with c_ps1:
            st.markdown("**Saisonaler Durchschnittslastgang & Energiereserve**")
            st.dataframe(seasonal_prof["season_summary_df"], use_container_width=True, hide_index=True)
        with c_ps2:
            st.markdown("**Geprüfte Peak-Shaving-Ziele (Erlösscreening auf Basisjahr 2025)**")
            ps_df = st.session_state.get("ps_screening_df")
            if ps_df is not None and not ps_df.empty:
                st.dataframe(
                    ps_df,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Peak-Shaving-Ziel (kW)": st.column_config.NumberColumn(format="%.0f kW"),
                        "Max. Reserve (kWh)": st.column_config.NumberColumn(format="%.1f kWh"),
                        "EV-Spitze 2025 (kW)": st.column_config.NumberColumn(format="%.1f kW"),
                        "Peak-Shaving 2025 (€)": st.column_config.NumberColumn(format="%.0f €"),
                        "Arbitrage & EV 2025 (€)": st.column_config.NumberColumn(format="%.0f €"),
                        "Netto-Cashflow 2025 (€)": st.column_config.NumberColumn(format="%.0f €"),
                    },
                )

    # Modell-Validierung
    val_df = st.session_state.get("validation_report_df")
    val_kpis = st.session_state.get("validation_kpis")
    if val_df is not None and val_kpis is not None:
        n_err = int(val_kpis["Fehler_gesamt"])
        with st.expander(
            f"Modell-Validierung & Plausibilitätsprüfung ({'Alle Checks OK' if n_err == 0 else f'{n_err} Auffälligkeiten'})",
            expanded=(n_err > 0),
        ):
            if n_err == 0:
                st.success(
                    f"Alle {len(val_df)} physikalischen, regulatorischen und ökonomischen Prüfungen über "
                    f"{val_kpis['Gepruefte_Intervalle']:,} Viertelstunden bestanden "
                    f"(Empirischer Wirkungsgrad: {val_kpis['Empirischer_Wirkungsgrad_pct']:.2f} % | "
                    f"DA-LPs: {val_kpis['DA_LP_Loesungen']:,} | ID-LPs: {val_kpis['ID_LP_Loesungen']:,}).".replace(",", ".")
                )
            else:
                st.warning(f"{n_err} von {len(val_df)} Prüfungen zeigen eine Abweichung.")
            st.dataframe(val_df, use_container_width=True, hide_index=True)

    # Hinterlegte Kosten & Strompreise
    with st.expander("Hinterlegte Kosten & Strompreise", expanded=False):
        c_cap, c_op, c_mk = st.columns(3)
        with c_cap:
            st.markdown("**CAPEX-Positionen (€)**")
            df_cap = pd.DataFrame([
                {"Position": k, "Betrag (€)": v}
                for k, v in st.session_state.capex_breakdown.items()
                if v > 0
            ])
            if not df_cap.empty:
                st.dataframe(df_cap, use_container_width=True, hide_index=True)
            else:
                st.caption("Keine CAPEX-Beträge eingetragen.")
        with c_op:
            st.markdown("**OPEX-Positionen (€/Jahr)**")
            opex_rows = [
                {"Position": k, "Betrag (€/Jahr)": v}
                for k, v in st.session_state.opex_breakdown.items()
                if v > 0
            ]
            if mparams["dv_fee_pct"] > 0:
                opex_rows.append({
                    "Position": f"Direktvermarktung ({mparams['dv_fee_pct']:.1f} %, Ø)",
                    "Betrag (€/Jahr)": summary["durchschnitt_dv_kosten_eur"],
                })
            df_op = pd.DataFrame(opex_rows)
            if not df_op.empty:
                st.dataframe(df_op, use_container_width=True, hide_index=True)
            else:
                st.caption("Keine OPEX-Beträge eingetragen.")
        with c_mk:
            st.markdown("**Strompreis- & Netzparameter**")
            df_mk = pd.DataFrame([
                {"Parameter": "Leistungsfaktor (fix)", "Wert": f"{COS_PHI_FIXED:.2f}"},
                {"Parameter": "Zyklenlimit (fix)", "Wert": f"{MAX_DAILY_CYCLES:.1f} Vollzyklen/Tag"},
                {"Parameter": "Terminpreis Strom (fix)", "Wert": f"{C_TERMIN_CT_FIXED:.2f} ct/kWh"},
                {"Parameter": "Steuern & Umlagen (im Terminpreis)", "Wert": f"{mparams['c_su'] * 100:.2f} ct/kWh"},
                {"Parameter": "Arbeitspreis Netz", "Wert": f"{mparams['c_arbeitspreis'] * 100:.2f} ct/kWh"},
                {"Parameter": "Leistungspreis", "Wert": f"{mparams['c_leistungspreis']:.0f} €/kW/Jahr"},
                {"Parameter": "Ladetarif E-Autos (netto)", "Wert": f"{mparams['c_auto_laden'] * 100:.2f} ct/kWh"},
            ])
            st.dataframe(df_mk, use_container_width=True, hide_index=True)

    # 3. Zeitreihenanalyse (Täglich, Wöchentlich, Monatlich, Jährlich)
    st.divider()
    st.subheader("Zeitreihenanalyse")

    ctrl1, ctrl2, ctrl3 = st.columns([1.6, 0.7, 1.2])
    with ctrl1:
        horizon = st.radio(
            "Zeitraum",
            options=["Täglich", "Wöchentlich", "Monatlich", "Jährlich"],
            index=0,
            horizontal=True,
        )
    with ctrl2:
        selected_year = st.selectbox("Jahr", options=[2023, 2024, 2025])

    df_year = df_res[df_res.index.year == selected_year]
    naive_idx = _to_naive_index(df_year.index)

    if horizon == "Täglich":
        min_day = naive_idx.min().date()
        max_day = naive_idx.max().date()
        with ctrl3:
            selected_day = st.date_input(
                "Tag auswählen",
                value=min_day,
                min_value=min_day,
                max_value=max_day,
                format="DD.MM.YYYY",
                key=f"day_picker_{selected_year}",
            )
        df_plot = df_year[naive_idx.date == selected_day]
        period_title = selected_day.strftime("%d.%m.%Y")

    elif horizon == "Wöchentlich":
        week_starts = naive_idx.normalize() - pd.to_timedelta(naive_idx.weekday, unit="D")
        unique_weeks = sorted(week_starts.unique())
        week_labels = {}
        for ws in unique_weeks:
            sub_idx = naive_idx[week_starts == ws]
            kw = int(sub_idx[0].isocalendar()[1])
            week_labels[ws] = f"KW {kw:02d} ({sub_idx.min().strftime('%d.%m.')} – {sub_idx.max().strftime('%d.%m.')})"
        with ctrl3:
            selected_week = st.selectbox(
                "Kalenderwoche",
                options=unique_weeks,
                format_func=lambda w: week_labels[w],
            )
        df_plot = df_year[week_starts == selected_week]
        period_title = f"{week_labels[selected_week]} {selected_year}"

    elif horizon == "Monatlich":
        months_de = {
            1: "Januar", 2: "Februar", 3: "März", 4: "April",
            5: "Mai", 6: "Juni", 7: "Juli", 8: "August",
            9: "September", 10: "Oktober", 11: "November", 12: "Dezember",
        }
        with ctrl3:
            selected_month = st.selectbox(
                "Monat",
                options=list(months_de.keys()),
                format_func=lambda m: months_de[m],
            )
        df_plot = df_year[df_year.index.month == selected_month]
        period_title = f"{months_de[selected_month]} {selected_year}"

    else:
        df_plot = df_year
        period_title = f"Gesamtjahr {selected_year}"

    if df_plot.empty:
        st.warning("Für den gewählten Zeitraum liegen keine Daten vor.")
        return

    trace_cls = go.Scattergl if horizon == "Jährlich" else go.Scatter
    price_da_mwh = df_plot["price_da_eur_kwh"] * 1000.0
    price_id_mwh = df_plot["price_id_eur_kwh"] * 1000.0
    c_sp_mwh = df_plot["c_speicher_eur_kwh"] * 1000.0
    p_bess_kw = df_plot["p_charge_kw"] - df_plot["p_discharge_kw"]
    x_range = [df_plot.index.min(), df_plot.index.max()]

    # --- GRAPH 1: LASTGANG, SAISONALER Ø-LASTGANG, EV-NETZBEZUG & GESAMT-NETZFLUSS ---
    col_g1, col_s1 = st.columns([3.2, 1.8], vertical_alignment="center")
    with col_g1:
        fig_load = go.Figure()
        fig_load.add_trace(trace_cls(
            x=df_plot.index, y=df_plot["p_load_kw"], mode="lines",
            name="EV-Last ohne Speicher", line=dict(color="#94a3b8", width=1.4),
            hovertemplate="EV-Last: %{y:.1f} kW<extra></extra>",
        ))
        if "p_load_season_avg_kw" in df_plot.columns:
            fig_load.add_trace(trace_cls(
                x=df_plot.index, y=df_plot["p_load_season_avg_kw"], mode="lines",
                name="Saisonaler Ø-Lastgang", line=dict(color="#7c3aed", width=1.3, dash="dash"),
                hovertemplate="Saisonaler Ø-Lastgang: %{y:.1f} kW<extra></extra>",
            ))
        fig_load.add_trace(trace_cls(
            x=df_plot.index, y=df_plot["p_netz_auto_kw"], mode="lines",
            name="EV-Netzbezug (MiSpeL)", line=dict(color="#2563eb", width=1.6),
            hovertemplate="EV-Netzbezug: %{y:.1f} kW<extra></extra>",
        ))
        fig_load.add_trace(trace_cls(
            x=df_plot.index, y=df_plot["p_netz_kw"], mode="lines",
            name="Gesamt-Netzfluss (NAP)", line=dict(color="#059669", width=1.7),
            hovertemplate="Netzfluss NAP: %{y:.1f} kW<extra></extra>",
        ))
        _style_timeseries_fig(
            fig_load,
            f"Lastgang, Peak-Shaving & Netzfluss ({period_title})",
            "Leistung (kW)",
            x_range=x_range,
        )
        st.plotly_chart(fig_load, use_container_width=True)
    with col_s1:
        c_min, c_max = st.columns(2)
        with c_min:
            with st.container(border=True):
                st.metric("Max. EV-Netzbezug", f"{df_plot['p_netz_auto_kw'].max():.1f} kW")
                st.caption(f"Ohne Speicher: {df_plot['p_load_kw'].max():.1f} kW")
        with c_max:
            with st.container(border=True):
                st.metric("Max. Bezug / Einsp.", f"{df_plot['p_netz_bezug_kw'].max():.0f} / {df_plot['p_netz_einsp_kw'].max():.0f} kW")
                st.caption(f"Limit Netzanschluss: {params['p_nap_kw']:.0f} kW")

    # --- GRAPH 2: DAY-AHEAD, INTRADAY & Ø SPEICHERPREIS ---
    col_g2, col_s2 = st.columns([3.2, 1.8], vertical_alignment="center")
    with col_g2:
        fig_price = go.Figure()
        fig_price.add_trace(trace_cls(
            x=df_plot.index, y=price_da_mwh, mode="lines",
            name="Day-Ahead-Preis", line=dict(color="#ea580c", width=1.5),
            hovertemplate="Day-Ahead: %{y:.2f} €/MWh<extra></extra>",
        ))
        fig_price.add_trace(trace_cls(
            x=df_plot.index, y=price_id_mwh, mode="lines",
            name="Intraday-Preis (15-Min-Ø)", line=dict(color="#7c3aed", width=1.3),
            hovertemplate="Intraday: %{y:.2f} €/MWh<extra></extra>",
        ))
        fig_price.add_trace(trace_cls(
            x=df_plot.index, y=c_sp_mwh, mode="lines",
            name="Ø Speicherpreis", line=dict(color="#0f766e", width=1.5, dash="dash"),
            hovertemplate="Ø Speicherpreis: %{y:.2f} €/MWh<extra></extra>",
        ))
        _style_timeseries_fig(
            fig_price,
            f"Börsenpreise & Speicherpreis ({period_title})",
            "Preis (€/MWh)",
            x_range=x_range,
        )
        st.plotly_chart(fig_price, use_container_width=True)
    with col_s2:
        c_min, c_max = st.columns(2)
        with c_min:
            with st.container(border=True):
                st.metric("Min / Max Day-Ahead", f"{price_da_mwh.min():.0f} / {price_da_mwh.max():.0f} €/MWh")
                st.caption(f"Ø Day-Ahead: {price_da_mwh.mean():.1f} €/MWh")
        with c_max:
            with st.container(border=True):
                st.metric("Min / Max Intraday", f"{price_id_mwh.min():.0f} / {price_id_mwh.max():.0f} €/MWh")
                st.caption(f"Ø Intraday: {price_id_mwh.mean():.1f} €/MWh")

    # --- GRAPH 3: LADEZUSTAND (SoC), SAISONALE ENERGIERESERVE & SPEICHERLEISTUNG ---
    e_res_series = (
        df_plot["e_res_kwh"]
        if "e_res_kwh" in df_plot.columns
        else (df_plot["soc_res_kwh"] - params["soc_min"] * params["capacity_kwh"]).clip(lower=0.0)
    )

    col_g3, col_s3 = st.columns([3.2, 1.8], vertical_alignment="center")
    with col_g3:
        fig_soc = go.Figure()
        fig_soc.add_trace(trace_cls(
            x=df_plot.index, y=df_plot["soc_pct"], mode="lines",
            name="Ladezustand (SoC)", fill="tozeroy",
            line=dict(color="#2563eb", width=1.6),
            customdata=df_plot["soc_kwh"],
            hovertemplate="SoC: %{y:.1f} % (%{customdata:.1f} kWh)<extra></extra>",
        ))
        fig_soc.add_trace(trace_cls(
            x=df_plot.index, y=df_plot["soc_res_pct"], mode="lines",
            name="Saisonale Energiereserve",
            line=dict(color="#dc2626", width=1.6, dash="dash"),
            customdata=np.column_stack((e_res_series, df_plot["soc_res_kwh"])),
            hovertemplate="Reserve-Grenze: %{y:.1f} % (+%{customdata[0]:.1f} kWh Reserve | %{customdata[1]:.1f} kWh ges.)<extra></extra>",
        ))
        fig_soc.add_trace(trace_cls(
            x=df_plot.index, y=p_bess_kw, mode="lines",
            name="Speicherleistung (+Laden / −Entladen)",
            yaxis="y2",
            line=dict(color="#d97706", width=1.6),
            hovertemplate="Speicherleistung: %{y:+.1f} kW<extra></extra>",
        ))
        _style_timeseries_fig(
            fig_soc,
            f"Ladezustand, Reserve & Speicherleistung ({period_title})",
            "SoC (%)",
            x_range=x_range,
            y_range=[0, 105],
        )
        fig_soc.update_layout(
            yaxis2=dict(
                title=dict(text="Speicherleistung (kW)", standoff=10),
                overlaying="y",
                side="right",
                showgrid=False,
                automargin=False,
                zeroline=True,
                zerolinecolor="#cbd5e1",
                zerolinewidth=1,
            ),
        )
        st.plotly_chart(fig_soc, use_container_width=True)
    with col_s3:
        c_min, c_max = st.columns(2)
        with c_min:
            with st.container(border=True):
                st.metric("Min. SoC", f"{df_plot['soc_pct'].min():.1f} %")
                st.caption(f"{df_plot['soc_kwh'].min():.1f} kWh")
        with c_max:
            with st.container(border=True):
                st.metric("Max. SoC", f"{df_plot['soc_pct'].max():.1f} %")
                st.caption(f"{df_plot['soc_kwh'].max():.1f} kWh")

        p_min, p_max = st.columns(2)
        with p_min:
            with st.container(border=True):
                st.metric("Max. Laden", f"{df_plot['p_charge_kw'].max():.1f} kW")
                st.caption("Positiv in Kurve")
        with p_max:
            with st.container(border=True):
                st.metric("Max. Entladen", f"{df_plot['p_discharge_kw'].max():.1f} kW")
                st.caption("Negativ in Kurve")

        period_cycles = (
            float((df_plot["p_discharge_kw"] * 0.25).sum()) / params["capacity_kwh"]
            if params["capacity_kwh"] > 0 else 0.0
        )
        st.caption(
            f"**Vollzyklen im Zeitraum:** {period_cycles:.2f} | "
            f"**Max. Energiereserve:** {e_res_series.max():.1f} kWh "
            f"(SoC-Grenze bis {df_plot['soc_res_pct'].max():.1f} %)"
        )


# --- ROUTING ---
required_dashboard_keys = ("results_df", "kpis", "seasonal_prof", "battery_params", "market_params")
if st.session_state.page == "dashboard" and not all(k in st.session_state for k in required_dashboard_keys):
    st.session_state.page = "input"

if st.session_state.page == "input":
    render_input_page()
elif st.session_state.page == "calculating":
    render_calculating_page()
else:
    render_dashboard_page()
