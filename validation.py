from __future__ import annotations

import datetime as dt
import io
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from typing import Any, Callable, Sequence

import matplotlib.dates as mdates
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from bess_model import BatteryConfig, ElectricityPriceConfig, run_simulation


# =============================================================================
# HILFSFUNKTIONEN FÜR PLOTS & EXPORTE (PUBLIKATIONSREIF, 300 DPI / SVG)
# =============================================================================

def _create_figure(figsize: tuple[float, float]) -> Figure:
    """Erzeugt eine Matplotlib-Figure mit Agg-Canvas (thread-sicher für Streamlit)."""
    fig = Figure(figsize=figsize, dpi=150, facecolor="white")
    FigureCanvasAgg(fig)
    return fig


def fig_to_bytes(fig: Figure, fmt: str = "png", dpi: int = 300) -> bytes:
    """Exportiert eine Matplotlib-Figure als hochauflösendes PNG (300 dpi) oder SVG."""
    buf = io.BytesIO()
    fmt_clean = fmt.lower().strip(".")
    save_kwargs: dict[str, Any] = {"format": fmt_clean, "bbox_inches": "tight", "facecolor": "white"}
    if fmt_clean == "png":
        save_kwargs["dpi"] = dpi
    fig.savefig(buf, **save_kwargs)
    buf.seek(0)
    return buf.getvalue()


def _to_naive_index(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return idx.tz_localize(None) if idx.tz is not None else idx


def build_validation_excel_bytes(
    df_verify: pd.DataFrame | None = None,
    df_extreme: pd.DataFrame | None = None,
    sens_results: dict[str, Any] | None = None,
    df_trace_days: pd.DataFrame | None = None,
) -> bytes:
    """Bündelt alle verfügbaren Validierungs- und Prüftabellen in einer Excel-Arbeitsmappe."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        if df_verify is not None and not df_verify.empty:
            df_verify.to_excel(writer, sheet_name="1_Bilanzpruefung", index=False)
        if df_extreme is not None and not df_extreme.empty:
            df_extreme.to_excel(writer, sheet_name="2_Grenzwerttests", index=False)
        if df_trace_days is not None and not df_trace_days.empty:
            df_trace_days.to_excel(writer, sheet_name="3_Beispieltage_KPIs", index=False)
        if sens_results is not None:
            if "monotonie_df" in sens_results:
                sens_results["monotonie_df"].to_excel(writer, sheet_name="4_Monotonie_Checks", index=False)
            if "df_cr" in sens_results:
                sens_results["df_cr"].to_excel(writer, sheet_name="4a_Sensitivitaet_Cr", index=False)
            if "df_eta" in sens_results:
                sens_results["df_eta"].to_excel(writer, sheet_name="4b_Sensitivitaet_Eta", index=False)
            if "df_ps" in sens_results:
                sens_results["df_ps"].to_excel(writer, sheet_name="4c_Sensitivitaet_PS", index=False)
    buf.seek(0)
    return buf.getvalue()


# =============================================================================
# METHODE 1: AUTOMATISIERTE BILANZ- & RESTRIKTIONSPRÜFUNG (CODE VERIFICATION)
# =============================================================================

def verify_simulation_results(
    df_res: pd.DataFrame,
    cfg: BatteryConfig,
    prices: ElectricityPriceConfig,
    tol: float = 1e-5,
) -> pd.DataFrame:
    """
    Prüft alle physikalischen, technischen und marktlichen Nebenbedingungen über
    sämtliche Zeitschritte von df_res (unterstützt Einzeljahr und Mehrjahres-DataFrames).
    """
    if df_res.empty:
        raise ValueError("df_res ist leer und kann nicht verifiziert werden.")

    n = len(df_res)
    idx_naive = _to_naive_index(pd.DatetimeIndex(df_res.index))
    years = idx_naive.year.to_numpy()
    year_starts = np.zeros(n, dtype=bool)
    year_starts[0] = True
    if n > 1:
        year_starts[1:] = years[1:] != years[:-1]

    dam = df_res["dam_eur_mwh"].to_numpy(dtype=float)
    idm = df_res["idm_eur_mwh"].to_numpy(dtype=float)
    p_last = df_res["p_last_lp_kw"].to_numpy(dtype=float)
    p_da_lad = df_res["p_b_da_laden_kw"].to_numpy(dtype=float)
    p_da_ent = df_res["p_b_da_entladen_kw"].to_numpy(dtype=float)
    p_lad = df_res["p_b_laden_kw"].to_numpy(dtype=float)
    p_ent_n = df_res["p_b_entladen_netz_kw"].to_numpy(dtype=float)
    p_ent_lp = df_res["p_b_entladen_lp_kw"].to_numpy(dtype=float)
    p_ent_ges = df_res["p_b_entladen_ges_kw"].to_numpy(dtype=float)
    dp_kauf = df_res["dp_id_kauf_kw"].to_numpy(dtype=float)
    dp_verk = df_res["dp_id_verkauf_kw"].to_numpy(dtype=float)
    p_netz = df_res["p_netz_kw"].to_numpy(dtype=float)
    soc = df_res["soc"].to_numpy(dtype=float)
    p_ps_verlauf = df_res["p_ps_max_verlauf_kw"].to_numpy(dtype=float)

    checks: list[dict[str, Any]] = []

    def _add(name: str, dev_arr: np.ndarray, tol_val: float, einheit: str) -> None:
        max_dev = float(np.max(dev_arr)) if len(dev_arr) > 0 else 0.0
        n_viol = int(np.sum(dev_arr > tol_val))
        checks.append(
            {
                "Prüfpunkt": name,
                "Max_Abweichung": max_dev,
                "Einheit": einheit,
                "Anzahl_Verletzungen": n_viol,
                "Toleranz": float(tol_val),
                "Status": "BESTANDEN" if n_viol == 0 else "FEHLGESCHLAGEN",
            }
        )

    # 1. SoC-Grenzen
    dev_soc = np.maximum(0.0, cfg.soc_min - soc) + np.maximum(0.0, soc - cfg.soc_max)
    _add("1. SoC-Grenzen (SoC_min ≤ SoC ≤ SoC_max)", dev_soc, tol, "-")

    # 2. Leistungsgrenzen Speicher
    dev_p_bess = np.maximum.reduce(
        [
            np.maximum(0.0, -p_lad),
            np.maximum(0.0, p_lad - cfg.p_b_laden_max_kw),
            np.maximum(0.0, -p_ent_ges),
            np.maximum(0.0, p_ent_ges - cfg.p_b_entladen_max_kw),
        ]
    )
    _add("2. Leistungsgrenzen Speicher (Laden & Entladen)", dev_p_bess, tol, "kW")

    # 3. NAP-Grenzen (hart)
    dev_nap = np.maximum(0.0, np.abs(p_netz) - cfg.p_nap_max_kw)
    _add("3. NAP-Grenzen (hart, ±P*_NAP)", dev_nap, tol, "kW")

    # 4. Knotenbilanz am NAP
    dev_node = np.abs(p_netz - (p_last + p_lad - p_ent_ges))
    _add("4. Knotenbilanz am NAP", dev_node, tol, "kW")

    # 5. Entlade-Aufteilung & lokale Grenze
    dev_ent_split = np.maximum(
        np.abs(p_ent_ges - (p_ent_n + p_ent_lp)),
        np.maximum(0.0, p_ent_lp - p_last),
    )
    _add("5. Entlade-Aufteilung & lokale Lastgrenze", dev_ent_split, tol, "kW")

    # 6a. Schrittweise Energiebilanz (SoC)
    soc_prev = np.empty(n, dtype=float)
    soc_prev[0] = cfg.soc_init
    if n > 1:
        soc_prev[1:] = soc[:-1]
    soc_prev[year_starts] = cfg.soc_init

    soc_calc = soc_prev + (
        (p_lad * cfg.eta_laden - p_ent_ges / cfg.eta_entladen) * cfg.dt_h / cfg.e_nenn_kwh
    )
    dev_soc_step = np.abs(soc - soc_calc)
    _add("6a. Energiebilanz schrittweise (SoC)", dev_soc_step, tol, "-")

    # 6b. Globale Energiebilanz (je Kalenderjahr im Datensatz)
    glob_devs: list[float] = []
    glob_viols = 0
    glob_tol_max = tol * n
    for yr in np.unique(years):
        m = years == yr
        e_delta_soc = (soc[m][-1] - cfg.soc_init) * cfg.e_nenn_kwh
        e_netto_sum = float(np.sum((p_lad[m] * cfg.eta_laden - p_ent_ges[m] / cfg.eta_entladen) * cfg.dt_h))
        d_glob = abs(e_delta_soc - e_netto_sum)
        tol_yr = tol * int(np.sum(m))
        glob_devs.append(d_glob)
        glob_tol_max = min(glob_tol_max, tol_yr)
        if d_glob > tol_yr:
            glob_viols += 1
    checks.append(
        {
            "Prüfpunkt": "6b. Energiebilanz global (Gesamtjahr)",
            "Max_Abweichung": max(glob_devs) if glob_devs else 0.0,
            "Einheit": "kWh",
            "Anzahl_Verletzungen": glob_viols,
            "Toleranz": float(glob_tol_max),
            "Status": "BESTANDEN" if glob_viols == 0 else "FEHLGESCHLAGEN",
        }
    )

    # 7. Kein gleichzeitiges Laden & Entladen
    tol_excl = 1e-3
    sim_bess_mask = (p_lad > tol_excl) & (p_ent_ges > tol_excl)
    dev_sim_bess = np.where(sim_bess_mask, np.minimum(p_lad, p_ent_ges), 0.0)
    _add("7. Kein gleichzeitiges Laden & Entladen", dev_sim_bess, tol_excl, "kW")

    # 8. Kein gleichzeitiger IDM-Kauf & -Verkauf
    sim_idm_mask = (dp_kauf > tol_excl) & (dp_verk > tol_excl)
    dev_sim_idm = np.where(sim_idm_mask, np.minimum(dp_kauf, dp_verk), 0.0)
    _add("8. Kein gleichzeitiger IDM-Kauf & -Verkauf", dev_sim_idm, tol_excl, "kW")

    # 9. IDM-Kopplungsgleichung
    dev_idm_cpl = np.abs((dp_kauf - dp_verk) - ((p_lad - p_ent_n) - (p_da_lad - p_da_ent)))
    _add("9. IDM-Kopplungsgleichung (DAM ↔ IDM)", dev_idm_cpl, tol, "kW")

    # 10. Negativpreis-Regel (DAM & IDM <= 0)
    dev_neg_idm = np.where(idm <= 0.0, np.maximum(0.0, p_ent_n), 0.0)
    dev_neg_dam = np.where(dam <= 0.0, np.maximum(0.0, p_da_ent), 0.0)
    dev_neg = np.maximum(dev_neg_idm, dev_neg_dam)
    _add("10. Negativpreis-Regel (keine Netzeinspeisung ≤ 0 €/MWh)", dev_neg, tol, "kW")

    # 11. Monotone Peak-Fortschreibung & Einhaltung P_Netz <= P_PS,max,verlauf
    dev_mono = np.zeros(n, dtype=float)
    for yr in np.unique(years):
        pos_y = np.where(years == yr)[0]
        if len(pos_y) > 1:
            diffs = np.diff(p_ps_verlauf[pos_y])
            dev_mono[pos_y[1:]] = np.maximum(0.0, -diffs)
    dev_ps_bound = np.maximum(0.0, p_netz - p_ps_verlauf)
    dev_ps_all = np.maximum(dev_mono, dev_ps_bound)
    _add("11. Monotone Peak-Fortschreibung (P_Netz ≤ P_PS,max)", dev_ps_all, tol, "kW")

    return pd.DataFrame(checks)


# =============================================================================
# METHODE 2: GRENZWERT- & ENTARTUNGSTESTS (EXTREME CONDITION & DEGENERACY TESTS)
# =============================================================================

def run_extreme_condition_tests(
    df_input: pd.DataFrame,
    cfg: BatteryConfig,
    prices: ElectricityPriceConfig,
    test_days: int | None = 14,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> pd.DataFrame:
    """
    Prüft drei analytisch bekannte Grenzfälle direkt über run_simulation():
      1. Konstantpreis-Test (50 €/MWh, ohne PS)
      2. Null-Speicher-Test (P_laden = P_entladen = 0 kW)
      3. Unendliche Verschleißkosten (C_r = 10.000 €/MWh, ohne PS)
    """
    if test_days is not None and test_days > 0:
        n_steps = min(len(df_input), int(test_days) * 96)
        df_sub = df_input.iloc[:n_steps].copy()
        zeitraum_label = f"{test_days} Tage ({n_steps} Schritte)"
    else:
        df_sub = df_input.copy()
        zeitraum_label = f"Volljahr ({len(df_sub)} Schritte)"

    results: list[dict[str, Any]] = []

    # Test 1: Konstantpreis-Test
    if progress_callback is not None:
        progress_callback(0, 3, "Starte Test 1/3: Konstantpreis-Test...")
    df_t1 = df_sub.copy()
    df_t1["dam_eur_mwh"] = 50.0
    df_t1["idm_eur_mwh"] = 50.0
    cfg_t1 = replace(cfg, soc_init=0.5, soc_end=0.5)
    prices_t1 = replace(prices, beschaffung_modus_lp="spot_dam", c_vertrieb_ct_kwh=0.0)
    df_res_1, kpi_1 = run_simulation(
        df_input=df_t1,
        p_ps_start_kw=cfg_t1.p_nap_max_kw,
        cfg=cfg_t1,
        prices=prices_t1,
    )
    max_diff_1 = float(np.max(np.abs(df_res_1["p_netz_kw"] - df_res_1["p_last_lp_kw"])))
    ok_1 = (kpi_1["vollzyklen"] <= 1e-4) and (abs(kpi_1["r_ges_eur"]) <= 1e-2)
    results.append(
        {
            "Testfall": "1. Konstantpreis-Test",
            "Zeitraum": zeitraum_label,
            "Setup": "DAM=IDM=50 €/MWh, P_PS=P*_NAP, Spot-DAM, C_Vertrieb=0",
            "Soll_Kriterium": "Vollzyklen ≤ 1e-4 & |R_ges| ≤ 0,01 €",
            "Ist_Vollzyklen": float(kpi_1["vollzyklen"]),
            "Ist_R_ges_EUR": float(kpi_1["r_ges_eur"]),
            "Ist_Max_Netzdiff_kW": max_diff_1,
            "Status": "BESTANDEN" if ok_1 else "FEHLGESCHLAGEN",
        }
    )

    # Test 2: Null-Speicher-Test
    if progress_callback is not None:
        progress_callback(1, 3, "Starte Test 2/3: Null-Speicher-Test...")
    cfg_t2 = replace(cfg, p_b_laden_max_kw=0.0, p_b_entladen_max_kw=0.0, soc_init=0.5, soc_end=0.5)
    df_res_2, kpi_2 = run_simulation(
        df_input=df_sub,
        p_ps_start_kw=cfg_t2.p_nap_max_kw,
        cfg=cfg_t2,
        prices=prices,
    )
    max_diff_2 = float(np.max(np.abs(df_res_2["p_netz_kw"] - df_res_2["p_last_lp_kw"])))
    ok_2 = (max_diff_2 <= 1e-5) and (kpi_2["vollzyklen"] <= 1e-6) and (abs(kpi_2["r_ges_eur"]) <= 1e-2)
    results.append(
        {
            "Testfall": "2. Null-Speicher-Test",
            "Zeitraum": zeitraum_label,
            "Setup": "P*_laden=0 kW, P*_entladen=0 kW, SoC_init=SoC_end=50 %",
            "Soll_Kriterium": "max|P_Netz-P_Last| ≤ 1e-5 kW, Zyklen ≤ 1e-6, |R_ges| ≤ 0,01 €",
            "Ist_Vollzyklen": float(kpi_2["vollzyklen"]),
            "Ist_R_ges_EUR": float(kpi_2["r_ges_eur"]),
            "Ist_Max_Netzdiff_kW": max_diff_2,
            "Status": "BESTANDEN" if ok_2 else "FEHLGESCHLAGEN",
        }
    )

    # Test 3: Unendliche Verschleißkosten (C_r -> sehr hoch)
    if progress_callback is not None:
        progress_callback(2, 3, "Starte Test 3/3: Unendliche Verschleißkosten (C_r = 10.000 €/MWh)...")
    prices_t3 = replace(prices, c_r_eur_mwh=10_000.0)
    df_res_3, kpi_3 = run_simulation(
        df_input=df_sub,
        p_ps_start_kw=cfg.p_nap_max_kw,
        cfg=cfg,
        prices=prices_t3,
    )
    max_diff_3 = float(np.max(np.abs(df_res_3["p_netz_kw"] - df_res_3["p_last_lp_kw"])))
    ok_3 = kpi_3["vollzyklen"] <= 1e-4
    results.append(
        {
            "Testfall": "3. Unendliche Verschleißkosten",
            "Zeitraum": zeitraum_label,
            "Setup": "C_r=10.000 €/MWh (10 €/kWh), P_PS=P*_NAP, reale Preise",
            "Soll_Kriterium": "Vollzyklen ≤ 1e-4 (keine Arbitrage)",
            "Ist_Vollzyklen": float(kpi_3["vollzyklen"]),
            "Ist_R_ges_EUR": float(kpi_3["r_ges_eur"]),
            "Ist_Max_Netzdiff_kW": max_diff_3,
            "Status": "BESTANDEN" if ok_3 else "FEHLGESCHLAGEN",
        }
    )

    if progress_callback is not None:
        progress_callback(3, 3, "Alle 3 Grenzwerttests abgeschlossen.")

    return pd.DataFrame(results)


# =============================================================================
# METHODE 3: ABLAUFVERFOLGUNG & BEISPIELTAGE (TRACE ANALYSIS)
# =============================================================================

def find_representative_days(
    df_res: pd.DataFrame,
    cfg: BatteryConfig,
    p_ps_start_kw: float | None = None,
) -> dict[str, dict[str, Any]]:
    """
    Erkennt automatisch 3–4 charakteristische Beispieltage in df_res:
      - arbitrage:    Hoher DAM-Spread inkl. Negativpreise
      - peak_shaving: Höchste Spitzenkappung über P_PS,Start bzw. höchste EV-Last
      - intraday:     Größte kumulierte |IDM - DAM|-Abweichung bei aktivem IDM-Handel
      - konflikt:     Unterschreitung der PS-Reserve oder erster Anstieg von P_PS,max
    """
    idx_naive = _to_naive_index(pd.DatetimeIndex(df_res.index))
    dates = idx_naive.date
    p_start = float(df_res["p_ps_max_verlauf_kw"].iloc[0]) if p_ps_start_kw is None else float(p_ps_start_kw)

    df_d = pd.DataFrame(
        {
            "date": dates,
            "dam": df_res["dam_eur_mwh"].to_numpy(dtype=float),
            "idm": df_res["idm_eur_mwh"].to_numpy(dtype=float),
            "p_last": df_res["p_last_lp_kw"].to_numpy(dtype=float),
            "p_netz": df_res["p_netz_kw"].to_numpy(dtype=float),
            "dp_sum": (
                df_res["dp_id_kauf_kw"].to_numpy(dtype=float)
                + df_res["dp_id_verkauf_kw"].to_numpy(dtype=float)
            ),
            "soc": df_res["soc"].to_numpy(dtype=float),
            "soc_res": df_res["soc_res"].to_numpy(dtype=float),
            "p_ps_verlauf": df_res["p_ps_max_verlauf_kw"].to_numpy(dtype=float),
        }
    )
    df_d["neg_price"] = (df_d["dam"] <= 0.0) | (df_d["idm"] <= 0.0)
    df_d["abs_diff_price"] = np.abs(df_d["idm"] - df_d["dam"])
    df_d["shaving_kw"] = np.where(df_d["p_last"] > p_start, np.maximum(0.0, df_d["p_last"] - df_d["p_netz"]), 0.0)
    df_d["res_undercut"] = np.maximum(0.0, (cfg.soc_min + df_d["soc_res"]) - df_d["soc"])
    ps_inc = np.zeros(len(df_d), dtype=float)
    if len(df_d) > 1:
        ps_inc[1:] = np.maximum(0.0, np.diff(df_d["p_ps_verlauf"].to_numpy()))
    df_d["ps_inc"] = ps_inc

    grp = df_d.groupby("date")

    # Tag 1: Arbitrage-Tag inkl. Negativpreise
    dam_spread = grp["dam"].max() - grp["dam"].min()
    has_neg = grp["neg_price"].any()
    if bool(has_neg.any()):
        d1 = dam_spread[has_neg].idxmax()
        b1 = f"DAM-Spread {dam_spread.loc[d1]:.1f} €/MWh inkl. {int(grp['neg_price'].sum().loc[d1])} Negativpreis-Intervalle"
    else:
        d1 = dam_spread.idxmax()
        b1 = f"Höchster DAM-Spread ({dam_spread.loc[d1]:.1f} €/MWh; keine Negativpreise im Zeitraum)"

    # Tag 2: Peak-Shaving-Tag
    max_shave = grp["shaving_kw"].max()
    if float(max_shave.max()) > 1e-2:
        d2 = max_shave.idxmax()
        b2 = f"Max. Spitzenkappung {max_shave.loc[d2]:.1f} kW über Startschwelle ({p_start:.0f} kW)"
    else:
        max_load_day = grp["p_last"].max()
        d2 = max_load_day.idxmax()
        b2 = f"Höchste EV-Lastspitze ({max_load_day.loc[d2]:.1f} kW; keine Überschreitung von {p_start:.0f} kW)"

    # Tag 3: Volatiler Intraday-Tag
    sum_price_diff = grp["abs_diff_price"].sum()
    active_idm = grp["dp_sum"].sum() > 1e-2
    if bool(active_idm.any()):
        d3 = sum_price_diff[active_idm].idxmax()
        b3 = f"Kumulierte |IDM−DAM|-Abweichung {sum_price_diff.loc[d3]:.0f} €/MWh bei aktivem IDM-Handel"
    else:
        d3 = sum_price_diff.idxmax()
        b3 = f"Größte |IDM−DAM|-Abweichung ({sum_price_diff.loc[d3]:.0f} €/MWh)"

    # Tag 4 (optional): Grenz-/Konflikttag
    max_undercut = grp["res_undercut"].max()
    max_ps_inc = grp["ps_inc"].max()
    inc_days = max_ps_inc[max_ps_inc > 1e-2]
    undercut_days = max_undercut[max_undercut > 1e-3]

    if len(inc_days) > 0:
        d4 = inc_days.index[0]
        b4 = f"Erster Anstieg von P_PS,max um +{inc_days.iloc[0]:.1f} kW"
        has_d4 = True
    elif len(undercut_days) > 0:
        d4 = undercut_days.idxmax()
        b4 = f"Tiefste PS-Reserve-Unterschreitung ({undercut_days.loc[d4] * 100:.1f} %-Punkte)"
        has_d4 = True
    else:
        d4 = None
        b4 = "Kein Konflikt- oder Reserveunterschreitungstag im Zeitraum aufgetreten."
        has_d4 = False

    return {
        "arbitrage": {
            "label": "Tag 1 – Arbitrage & Negativpreise",
            "datum": d1,
            "begruendung": b1,
            "verfuegbar": True,
        },
        "peak_shaving": {
            "label": "Tag 2 – Peak-Shaving-Tag",
            "datum": d2,
            "begruendung": b2,
            "verfuegbar": True,
        },
        "intraday": {
            "label": "Tag 3 – Volatiler Intraday-Tag",
            "datum": d3,
            "begruendung": b3,
            "verfuegbar": True,
        },
        "konflikt": {
            "label": "Tag 4 – Grenz-/Konflikttag",
            "datum": d4,
            "begruendung": b4,
            "verfuegbar": has_d4,
        },
    }


def compute_day_kpis(
    df_res: pd.DataFrame,
    datum: dt.date | str | pd.Timestamp,
    cfg: BatteryConfig,
    p_ps_start_kw: float,
) -> dict[str, Any]:
    """Berechnet kompakte Tageskennzahlen für die Trace-Analyse."""
    target_date = pd.Timestamp(datum).date()
    idx_naive = _to_naive_index(pd.DatetimeIndex(df_res.index))
    df_day = df_res.loc[idx_naive.date == target_date]
    if df_day.empty:
        raise ValueError(f"Keine Daten für {target_date}.")

    dt_h = cfg.dt_h
    p_last = df_day["p_last_lp_kw"].to_numpy(dtype=float)
    p_netz = df_day["p_netz_kw"].to_numpy(dtype=float)
    p_lad = df_day["p_b_laden_kw"].to_numpy(dtype=float)
    p_ent_n = df_day["p_b_entladen_netz_kw"].to_numpy(dtype=float)
    p_ent_lp = df_day["p_b_entladen_lp_kw"].to_numpy(dtype=float)
    p_ent_ges = df_day["p_b_entladen_ges_kw"].to_numpy(dtype=float)
    p_da_lad = df_day["p_b_da_laden_kw"].to_numpy(dtype=float)
    p_da_ent = df_day["p_b_da_entladen_kw"].to_numpy(dtype=float)
    dp_kauf = df_day["dp_id_kauf_kw"].to_numpy(dtype=float)
    dp_verk = df_day["dp_id_verkauf_kw"].to_numpy(dtype=float)
    dam = df_day["dam_eur_mwh"].to_numpy(dtype=float)
    idm = df_day["idm_eur_mwh"].to_numpy(dtype=float)

    neg_idm_mask = idm <= 0.0
    neg_dam_mask = dam <= 0.0
    neg_idm_cnt = int(np.sum(neg_idm_mask))
    neg_dam_cnt = int(np.sum(neg_dam_mask))
    neg_idm_ok = int(np.sum(neg_idm_mask & (p_ent_n <= 1e-5)))
    neg_dam_ok = int(np.sum(neg_dam_mask & (p_da_ent <= 1e-5)))
    max_ent_neg = float(
        max(
            np.max(p_ent_n[neg_idm_mask]) if neg_idm_cnt > 0 else 0.0,
            np.max(p_da_ent[neg_dam_mask]) if neg_dam_cnt > 0 else 0.0,
        )
    )

    peak_ohne = float(np.max(p_last))
    peak_mit = float(np.max(p_netz))
    durchsatz_kwh = float(0.5 * np.sum(p_lad + p_ent_ges) * dt_h)

    return {
        "Datum": target_date.strftime("%d.%m.%Y"),
        "Startschwelle_kW": float(p_ps_start_kw),
        "Tages_Peak_ohne_kW": peak_ohne,
        "Tages_Peak_mit_kW": peak_mit,
        "Spitzenkappung_kW": peak_ohne - peak_mit,
        "DAM_Kauf_kWh": float(np.sum(p_da_lad) * dt_h),
        "DAM_Verkauf_kWh": float(np.sum(p_da_ent) * dt_h),
        "IDM_Kauf_kWh": float(np.sum(dp_kauf) * dt_h),
        "IDM_Verkauf_kWh": float(np.sum(dp_verk) * dt_h),
        "Laden_kWh": float(np.sum(p_lad) * dt_h),
        "Entladen_Netz_kWh": float(np.sum(p_ent_n) * dt_h),
        "Entladen_LP_kWh": float(np.sum(p_ent_lp) * dt_h),
        "Durchsatz_kWh": durchsatz_kwh,
        "Tages_Vollzyklen": durchsatz_kwh / cfg.e_nenn_kwh,
        "Neg_DAM_Intervalle": neg_dam_cnt,
        "Neg_DAM_Verifiziert": neg_dam_ok,
        "Neg_IDM_Intervalle": neg_idm_cnt,
        "Neg_IDM_Verifiziert": neg_idm_ok,
        "Max_Netzeinspeisung_bei_NegPreis_kW": max_ent_neg,
    }


def plot_trace_day(
    df_res: pd.DataFrame,
    datum: dt.date | str | pd.Timestamp,
    cfg: BatteryConfig,
    p_ps_start_kw: float,
    title_prefix: str = "",
) -> Figure:
    """
    Erzeugt ein publikationsreifes 3-Panel-Tagesdiagramm (Legenden über den Achsen,
    keine Überlappung mit Kurven oder Titeln).
    """
    target_date = pd.Timestamp(datum).date()
    idx_naive = _to_naive_index(pd.DatetimeIndex(df_res.index))
    df_day = df_res.loc[idx_naive.date == target_date]
    if df_day.empty:
        raise ValueError(f"Keine Daten für {target_date}.")

    t = _to_naive_index(pd.DatetimeIndex(df_day.index))
    t_start = pd.Timestamp(target_date)
    t_end = t_start + pd.Timedelta(hours=24)

    fig = _create_figure(figsize=(11.5, 11.6))
    axes = fig.subplots(3, 1, sharex=True, gridspec_kw={"height_ratios": [1.0, 1.35, 1.0]})
    ax1, ax2, ax3 = axes

    date_str = target_date.strftime("%d.%m.%Y")
    main_title = f"{title_prefix} ({date_str})" if title_prefix else f"Detailanalyse Tagesverlauf ({date_str})"
    fig.suptitle(main_title, fontsize=13, fontweight="bold", y=0.992)

    # --- SUBPLOT 1: BÖRSENPREISE ---
    dam = df_day["dam_eur_mwh"].to_numpy(dtype=float)
    idm = df_day["idm_eur_mwh"].to_numpy(dtype=float)
    ax1.axhline(0.0, color="#0f172a", linewidth=1.2, linestyle="-", zorder=2, label="Nulllinie (0 €/MWh)")
    ax1.step(t, dam, where="post", color="#ea580c", linewidth=1.6, label="Day-Ahead-Preis (DAM)")
    ax1.step(t, idm, where="post", color="#7c3aed", linewidth=1.3, alpha=0.9, label="Intraday-Preis (IDM)")
    ax1.fill_between(t, np.minimum(dam, 0.0), 0.0, step="post", color="#fca5a5", alpha=0.25)
    ax1.fill_between(t, np.minimum(idm, 0.0), 0.0, step="post", color="#f87171", alpha=0.20)
    ax1.set_ylabel("Börsenpreis [€/MWh]", fontsize=10)
    ax1.margins(y=0.12)
    ax1.set_title("1. Strommarktpreise (Day-Ahead & Intraday)", loc="left", fontsize=10.5, fontweight="bold", pad=28)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3,
        frameon=True, facecolor="white", framealpha=0.95, fontsize=8.5,
    )

    # --- SUBPLOT 2: LEISTUNGEN ---
    p_last = df_day["p_last_lp_kw"].to_numpy(dtype=float)
    p_netz = df_day["p_netz_kw"].to_numpy(dtype=float)
    p_lad = df_day["p_b_laden_kw"].to_numpy(dtype=float)
    p_ent_n = df_day["p_b_entladen_netz_kw"].to_numpy(dtype=float)
    p_ent_lp = df_day["p_b_entladen_lp_kw"].to_numpy(dtype=float)
    p_ps_verl = df_day["p_ps_max_verlauf_kw"].to_numpy(dtype=float)

    ax2.axhline(0.0, color="#64748b", linewidth=0.9)
    ax2.fill_between(t, 0.0, p_lad, step="post", color="#16a34a", alpha=0.28, label="Speicher Laden (+)")
    ax2.fill_between(t, 0.0, -p_ent_n, step="post", color="#ea580c", alpha=0.35, label="Entladen Netz (−)")
    ax2.fill_between(t, 0.0, -p_ent_lp, step="post", color="#7c3aed", alpha=0.45, label="Entladen Ladepark (−)")
    ax2.step(t, p_last, where="post", color="#64748b", linewidth=1.4, label="Ungesteuerte EV-Last")
    ax2.step(t, p_netz, where="post", color="#047857", linewidth=1.9, label="Netzlast NAP")
    ax2.axhline(p_ps_start_kw, color="#2563eb", linewidth=1.2, linestyle=":", label=f"Startschwelle ({p_ps_start_kw:.0f} kW)")
    ax2.step(t, p_ps_verl, where="post", color="#dc2626", linewidth=1.4, linestyle="--", label="Laufende PS-Spitze")
    ax2.set_ylabel("Leistung [kW]", fontsize=10)
    ax2.margins(y=0.12)
    ax2.set_title("2. Leistungsflüsse am Netzanschlusspunkt & Batteriespeicher", loc="left", fontsize=10.5, fontweight="bold", pad=44)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=4,
        frameon=True, facecolor="white", framealpha=0.95, fontsize=8.2,
    )

    # --- SUBPLOT 3: LADEZUSTAND (SoC) ---
    soc_pct = df_day["soc"].to_numpy(dtype=float) * 100.0
    soc_da_pct = df_day["soc_da"].to_numpy(dtype=float) * 100.0
    soc_min_pct = cfg.soc_min * 100.0
    soc_max_pct = cfg.soc_max * 100.0
    soc_res_lim_pct = (cfg.soc_min + df_day["soc_res"].to_numpy(dtype=float)) * 100.0

    ax3.fill_between(
        t, soc_min_pct, soc_res_lim_pct, step="post",
        color="#fecaca", alpha=0.55, label="Dynamische PS-Energiereserve",
    )
    ax3.step(t, soc_res_lim_pct, where="post", color="#dc2626", linewidth=1.2, linestyle="--")
    ax3.step(t, soc_da_pct, where="post", color="#64748b", linewidth=1.3, linestyle=":", label="SoC Day-Ahead-Plan")
    ax3.step(t, soc_pct, where="post", color="#1d4ed8", linewidth=1.9, label="SoC real (Echtzeit)")
    ax3.axhline(soc_min_pct, color="#334155", linewidth=1.0, linestyle="-.", label=f"SoC_min / SoC_max ({soc_min_pct:.0f} / {soc_max_pct:.0f} %)")
    ax3.axhline(soc_max_pct, color="#334155", linewidth=1.0, linestyle="-.")
    ax3.set_ylim(0.0, 105.0)
    ax3.set_ylabel("Ladezustand [%]", fontsize=10)
    ax3.set_xlabel("Uhrzeit [HH:MM]", fontsize=10)
    ax3.set_title("3. Ladezustand (SoC) & vorgehaltene Peak-Shaving-Reserve", loc="left", fontsize=10.5, fontweight="bold", pad=42)
    ax3.grid(True, linestyle=":", alpha=0.6)
    ax3.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2,
        frameon=True, facecolor="white", framealpha=0.95, fontsize=8.5,
    )

    ax3.set_xlim(t_start, t_end)
    ax3.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 25, 3)))
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.965], h_pad=1.6)
    return fig



# =============================================================================
# METHODE 4: SENSITIVITÄTSANALYSE MIT MONOTONIE-PRÜFUNG
# =============================================================================

def _sensitivity_worker(
    args: tuple[str, float, pd.DataFrame, float, BatteryConfig, ElectricityPriceConfig]
) -> tuple[str, float, dict[str, float]]:
    group, param_val, df_sub, p_ps_start_kw, cfg, prices = args
    _, kpis = run_simulation(
        df_input=df_sub,
        p_ps_start_kw=p_ps_start_kw,
        cfg=cfg,
        prices=prices,
        progress_callback=None,
    )
    return group, param_val, kpis


def _build_ps_sensitivity_grid(df_sub: pd.DataFrame, cfg: BatteryConfig, n_points: int = 7) -> list[float]:
    """Erzeugt 6–8 sinnvolle Stützstellen von ca. 90-%-Perzentil der Last bis P*_NAP."""
    p_last = np.clip(df_sub["p_last_kw"].to_numpy(dtype=float), 0.0, cfg.p_nap_max_kw)
    p_q90 = float(np.percentile(p_last, 90))
    p_hi = float(cfg.p_nap_max_kw)
    p_lo = float(np.clip(round(p_q90 / 10.0) * 10.0, 50.0, p_hi * 0.90))
    if p_lo >= p_hi - 20.0:
        p_lo = max(50.0, 0.5 * p_hi)
    grid = np.linspace(p_lo, p_hi, max(4, int(n_points)))
    vals = sorted({round(float(v), 1) for v in grid})
    if abs(vals[-1] - p_hi) > 1e-2:
        vals[-1] = round(p_hi, 1)
    return vals


def run_sensitivity_analysis(
    df_input: pd.DataFrame,
    cfg: BatteryConfig,
    prices: ElectricityPriceConfig,
    p_ps_start_base_kw: float,
    c_r_values: Sequence[float] = (0.0, 5.0, 15.0, 30.0, 60.0),
    eta_rt_values: Sequence[float] = (0.75, 0.82, 0.88, 0.94),
    n_ps_points: int = 7,
    test_days: int | None = None,
    parallel: bool = True,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """
    Führt systematische Sensitivitätsanalysen für C_r, eta_RT und P_PS,Start durch
    inklusive automatischer Monotonie-Prüfung.
    """
    if test_days is not None and test_days > 0:
        n_steps = min(len(df_input), int(test_days) * 96)
        df_sub = df_input.iloc[:n_steps].copy()
        zeitraum_label = f"{test_days} Tage ({n_steps} Schritte)"
    else:
        df_sub = df_input.copy()
        zeitraum_label = f"Volljahr ({len(df_sub)} Schritte)"

    cr_list = sorted({float(v) for v in c_r_values})
    eta_list = sorted({float(v) for v in eta_rt_values})
    ps_list = _build_ps_sensitivity_grid(df_sub, cfg, n_points=n_ps_points)

    jobs: list[tuple[str, float, pd.DataFrame, float, BatteryConfig, ElectricityPriceConfig]] = []
    for cr in cr_list:
        jobs.append(("cr", cr, df_sub, float(p_ps_start_base_kw), cfg, replace(prices, c_r_eur_mwh=cr)))
    for eta in eta_list:
        jobs.append(("eta", eta, df_sub, float(p_ps_start_base_kw), replace(cfg, eta_rt=eta), prices))
    for ps_val in ps_list:
        jobs.append(("ps", ps_val, df_sub, ps_val, cfg, prices))

    total_jobs = len(jobs)
    raw_results: dict[str, list[tuple[float, dict[str, float]]]] = {"cr": [], "eta": [], "ps": []}

    n_workers = max(1, min(total_jobs, (os.cpu_count() or 2) - 1, 8))
    use_parallel = parallel and n_workers > 1 and total_jobs > 1

    if use_parallel:
        try:
            done = 0
            with ProcessPoolExecutor(max_workers=n_workers) as ex:
                futs = [ex.submit(_sensitivity_worker, job) for job in jobs]
                for fut in as_completed(futs):
                    grp, val, kpis = fut.result()
                    raw_results[grp].append((val, kpis))
                    done += 1
                    if progress_callback is not None:
                        progress_callback(done, total_jobs, f"Sensitivitätslauf {done}/{total_jobs} abgeschlossen...")
        except Exception:
            raw_results = {"cr": [], "eta": [], "ps": []}
            use_parallel = False

    if not use_parallel:
        for i, job in enumerate(jobs):
            grp, val, kpis = _sensitivity_worker(job)
            raw_results[grp].append((val, kpis))
            if progress_callback is not None:
                progress_callback(i + 1, total_jobs, f"Sensitivitätslauf {i + 1}/{total_jobs} abgeschlossen...")

    def _to_df(items: list[tuple[float, dict[str, float]]], col_name: str) -> pd.DataFrame:
        rows = []
        for val, kpis in sorted(items, key=lambda x: x[0]):
            r_spot = float(kpis["r_dam_eur"] + kpis["r_idm_eur"])
            r_ev = float(kpis["r_eigenversorgung_netto_eur"])
            rows.append(
                {
                    col_name: val,
                    "r_dam_eur": float(kpis["r_dam_eur"]),
                    "r_idm_eur": float(kpis["r_idm_eur"]),
                    "r_spot_eur": r_spot,
                    "r_ps_eur": float(kpis["r_ps_eur"]),
                    "r_eigenversorgung_netto_eur": r_ev,
                    "r_energie_ges_eur": r_spot + r_ev,
                    "r_ges_eur": float(kpis["r_ges_eur"]),
                    "vollzyklen": float(kpis["vollzyklen"]),
                    "p_ps_max_neu_kw": float(kpis["p_ps_max_neu_kw"]),
                }
            )
        return pd.DataFrame(rows)

    df_cr = _to_df(raw_results["cr"], "c_r_eur_mwh")
    df_eta = _to_df(raw_results["eta"], "eta_rt")
    df_ps = _to_df(raw_results["ps"], "p_ps_start_kw")

    # Monotonie-Prüfungen
    diff_cr_cyc = np.diff(df_cr["vollzyklen"].to_numpy(dtype=float))
    cr_mono_ok = bool(np.all(diff_cr_cyc <= 1e-3))
    cr_max_viol = float(np.max(np.maximum(0.0, diff_cr_cyc))) if len(diff_cr_cyc) > 0 else 0.0

    diff_eta_spot = np.diff(df_eta["r_spot_eur"].to_numpy(dtype=float))
    eta_spot_ok = bool(np.all(diff_eta_spot >= -1e-2))
    eta_spot_viol = float(np.max(np.maximum(0.0, -diff_eta_spot))) if len(diff_eta_spot) > 0 else 0.0

    diff_eta_ges = np.diff(df_eta["r_ges_eur"].to_numpy(dtype=float))
    eta_ges_ok = bool(np.all(diff_eta_ges >= -1e-2))
    eta_ges_viol = float(np.max(np.maximum(0.0, -diff_eta_ges))) if len(diff_eta_ges) > 0 else 0.0

    monotonie_df = pd.DataFrame(
        [
            {
                "Prüfung": "Verschleißkosten C_r ↑ → Vollzyklen ↓ (monoton fallend)",
                "Max_Gegenbewegung": cr_max_viol,
                "Einheit": "Zyklen",
                "Status": "BESTANDEN" if cr_mono_ok else "FEHLGESCHLAGEN",
            },
            {
                "Prüfung": "Wirkungsgrad η_RT ↑ → Spotmarkterlös (DAM+IDM) ↑ (monoton steigend)",
                "Max_Gegenbewegung": eta_spot_viol,
                "Einheit": "€",
                "Status": "BESTANDEN" if eta_spot_ok else "FEHLGESCHLAGEN",
            },
            {
                "Prüfung": "Wirkungsgrad η_RT ↑ → Gesamterlös R_ges ↑ (monoton steigend)",
                "Max_Gegenbewegung": eta_ges_viol,
                "Einheit": "€",
                "Status": "BESTANDEN" if eta_ges_ok else "FEHLGESCHLAGEN",
            },
        ]
    )

    opt_idx = int(df_ps["r_ges_eur"].idxmax())
    ps_optimum_kw = float(df_ps.loc[opt_idx, "p_ps_start_kw"])

    return {
        "zeitraum_label": zeitraum_label,
        "df_cr": df_cr,
        "df_eta": df_eta,
        "df_ps": df_ps,
        "monotonie_df": monotonie_df,
        "ps_optimum_kw": ps_optimum_kw,
    }


def plot_sensitivity_cr(df_cr: pd.DataFrame, zeitraum_label: str = "") -> Figure:
    """Zwei-Achsen-Plot: Verschleißkosten C_r vs. Vollzyklen und Gesamterlös."""
    fig = _create_figure(figsize=(9.0, 5.2))
    ax1 = fig.add_subplot(111)
    ax2 = ax1.twinx()

    x = df_cr["c_r_eur_mwh"].to_numpy(dtype=float)
    y_cyc = df_cr["vollzyklen"].to_numpy(dtype=float)
    y_rev = df_cr["r_ges_eur"].to_numpy(dtype=float)

    l1 = ax1.plot(x, y_cyc, marker="o", linewidth=2.2, color="#1d4ed8", label="Vollzyklen")
    l2 = ax2.plot(x, y_rev, marker="s", linewidth=2.2, linestyle="--", color="#ea580c", label="Gesamterlös $R_{\\mathrm{ges}}$")

    ax1.set_xlabel("Kalkulatorische Verschleißkosten $C_r$ [€/MWh]", fontsize=10)
    ax1.set_ylabel("Vollzyklen [-]", fontsize=10, color="#1d4ed8")
    ax2.set_ylabel("Gesamterlös $R_{\\mathrm{ges}}$ [€]", fontsize=10, color="#ea580c")
    ax1.tick_params(axis="y", labelcolor="#1d4ed8")
    ax2.tick_params(axis="y", labelcolor="#ea580c")
    ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", ".")))
    ax1.margins(y=0.14)
    ax2.margins(y=0.14)
    ax1.grid(True, linestyle=":", alpha=0.6)

    title = "Sensitivitätsanalyse: Verschleißkosten $C_r$"
    if zeitraum_label:
        title += f" ({zeitraum_label})"
    ax1.set_title(title, fontsize=11.5, fontweight="bold", pad=32)

    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax1.legend(
        lines, labels, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2,
        frameon=True, facecolor="white", framealpha=0.95, fontsize=9.0,
    )
    fig.tight_layout()
    return fig


def plot_sensitivity_eta(df_eta: pd.DataFrame, zeitraum_label: str = "") -> Figure:
    """Plot: Round-Trip-Wirkungsgrad vs. Spotmarkterlös und Gesamterlös."""
    fig = _create_figure(figsize=(9.0, 5.2))
    ax = fig.add_subplot(111)

    x_pct = df_eta["eta_rt"].to_numpy(dtype=float) * 100.0
    y_spot = df_eta["r_spot_eur"].to_numpy(dtype=float)
    y_ges = df_eta["r_ges_eur"].to_numpy(dtype=float)

    ax.plot(x_pct, y_spot, marker="o", linewidth=2.2, color="#0284c7", label="Spotmarkterlös (DAM + IDM)")
    ax.plot(x_pct, y_ges, marker="s", linewidth=2.2, color="#059669", label="Gesamterlös $R_{\\mathrm{ges}}$")
    ax.axhline(0.0, color="#64748b", linewidth=0.9)

    ax.set_xlabel("Round-Trip-Wirkungsgrad $\\eta_{\\mathrm{RT}}$ [%]", fontsize=10)
    ax.set_ylabel("Erlös [€]", fontsize=10)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", ".")))
    ax.margins(y=0.14)
    ax.grid(True, linestyle=":", alpha=0.6)

    title = "Sensitivitätsanalyse: Round-Trip-Wirkungsgrad $\\eta_{\\mathrm{RT}}$"
    if zeitraum_label:
        title += f" ({zeitraum_label})"
    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=32)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2,
        frameon=True, facecolor="white", framealpha=0.95, fontsize=9.0,
    )
    fig.tight_layout()
    return fig


def plot_sensitivity_ps_tradeoff(df_ps: pd.DataFrame, zeitraum_label: str = "") -> Figure:
    """
    Trade-off-Kurve über P_PS,Start: Gestapelte Balken + R_ges-Linie + Optimum-Box
    mit fester Kopffreiheit und externer Legende ohne Überlappung.
    """
    fig = _create_figure(figsize=(9.8, 5.8))
    ax = fig.add_subplot(111)

    x_labels = [f"{v:,.0f}".replace(",", ".") for v in df_ps["p_ps_start_kw"]]
    x_pos = np.arange(len(x_labels), dtype=float)
    width = 0.56

    series_spec = [
        ("r_ps_eur", "Peak-Shaving ($R_{\\mathrm{PS}}$)", "#059669"),
        ("r_spot_eur", "Spotmarkt (DAM + IDM)", "#0284c7"),
        ("r_eigenversorgung_netto_eur", "Eigenversorgung ($R_{\\mathrm{EV}}$)", "#7c3aed"),
    ]

    pos_bottom = np.zeros(len(x_pos), dtype=float)
    neg_bottom = np.zeros(len(x_pos), dtype=float)

    for col, label, color in series_spec:
        vals = df_ps[col].to_numpy(dtype=float)
        bottoms = np.where(vals >= 0.0, pos_bottom, neg_bottom)
        ax.bar(x_pos, vals, width=width, bottom=bottoms, color=color, alpha=0.88, label=label)
        pos_bottom += np.maximum(vals, 0.0)
        neg_bottom += np.minimum(vals, 0.0)

    r_ges = df_ps["r_ges_eur"].to_numpy(dtype=float)
    ax.plot(x_pos, r_ges, marker="o", linewidth=2.4, color="#ea580c", zorder=5, label="Gesamterlös ($R_{\\mathrm{ges}}$)")

    opt_idx = int(np.argmax(r_ges))
    opt_val = float(r_ges[opt_idx])
    opt_kw = float(df_ps["p_ps_start_kw"].iloc[opt_idx])
    ax.scatter([x_pos[opt_idx]], [opt_val], s=110, color="#dc2626", zorder=6, label="Wirtschaftliches Optimum")

    y_hi = max(float(np.max(pos_bottom)), float(np.max(r_ges)), 1.0)
    y_lo = min(float(np.min(neg_bottom)), float(np.min(r_ges)), 0.0)
    span = max(y_hi - y_lo, 1.0)
    ax.set_ylim(y_lo - 0.08 * span if y_lo < 0.0 else 0.0, y_hi + 0.25 * span)

    ax.annotate(
        f"Optimum: {opt_kw:,.0f} kW\n({opt_val:,.0f} €)".replace(",", "."),
        xy=(x_pos[opt_idx], opt_val),
        xytext=(0, 14),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=8.5,
        fontweight="bold",
        color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fef2f2", edgecolor="#dc2626", lw=1.0),
    )

    ax.axhline(0.0, color="#334155", linewidth=0.9)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels)
    ax.set_xlabel("Peak-Shaving-Startschwelle $P_{\\mathrm{PS,Start}}$ [kW]", fontsize=10)
    ax.set_ylabel("Erlös [€]", fontsize=10)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", ".")))
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)

    title = "Trade-off-Analyse: Peak-Shaving-Startschwelle vs. Erlösstruktur"
    if zeitraum_label:
        title += f" ({zeitraum_label})"
    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=46)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3,
        frameon=True, facecolor="white", framealpha=0.95, fontsize=8.5,
    )
    fig.tight_layout()
    return fig



