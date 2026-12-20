from __future__ import annotations

from dataclasses import asdict, fields
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from bess_model import (
    BatteryConfig,
    ElectricityPriceConfig,
    berechne_dam_standalone_benchmark,
    run_config_screening,
    run_mode_comparison,
    run_scenario_sweep,
)

from src.data_loader import (
    CONFIG_EXCEL_FILE,
    LOAD_FILES,
    load_model_timeseries,
    load_storage_configurations,
)
from validation import (
    compute_day_kpis,
    find_representative_days,
    plot_sensitivity_cr,
    plot_sensitivity_eta,
    plot_sensitivity_ps_tradeoff,
    plot_trace_day,
    run_extreme_condition_tests,
    run_sensitivity_analysis,
    verify_simulation_results,
)

# ==============================================================================
# 1. STANDARD-KOSTENTABELLEN
# ==============================================================================
DEFAULT_CAPEX_ROWS = [
    {"Position": "Batteriespeicher", "Betrag (€)": 400000.0},
    {"Position": "Netzanschlusspauschale", "Betrag (€)": 0.0},
    {"Position": "Elektroinstallation", "Betrag (€)": 0.0},
    {"Position": "Tiefbau", "Betrag (€)": 0.0},
    {"Position": "Zertifizierung", "Betrag (€)": 0.0},
    {"Position": "Planung & Statik", "Betrag (€)": 0.0},
    {"Position": "Vermarktungshardware", "Betrag (€)": 0.0},
    {"Position": "NSHV", "Betrag (€)": 0.0},
]

DEFAULT_OPEX_ROWS = [
    {"Position": "Eigenstromversorgung", "Betrag (€/Jahr)": 0.0},
    {"Position": "Wartung (O&M)", "Betrag (€/Jahr)": 0.0},
    {"Position": "Versicherung", "Betrag (€/Jahr)": 0.0},
    {"Position": "Betriebsführung", "Betrag (€/Jahr)": 0.0},
    {"Position": "Flächenpacht", "Betrag (€/Jahr)": 0.0},
    {"Position": "Jahresabschluss", "Betrag (€/Jahr)": 0.0},
    {"Position": "Umspannwerk", "Betrag (€/Jahr)": 0.0},
    {"Position": "Safety Monitoring", "Betrag (€/Jahr)": 0.0},
]

# ==============================================================================
# 2. SEITENKONFIGURATION, CACHING & HILFSFUNKTIONEN
# ==============================================================================
st.set_page_config(page_title="BESS Potenzialanalyse", layout="wide")


def fmt_eur(val: float) -> str:
    return f"{val:,.0f} €".replace(",", ".")


def _to_naive_index(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return idx.tz_localize(None) if idx.tz is not None else idx


def _fresh_cfg(cfg: BatteryConfig) -> BatteryConfig:
    """Erzeugt eine frische BatteryConfig-Instanz (verhindert PicklingError nach Hot-Reload)."""
    valid = {f.name for f in fields(BatteryConfig)}
    return BatteryConfig(**{k: v for k, v in asdict(cfg).items() if k in valid})


def _fresh_prices(prices: ElectricityPriceConfig) -> ElectricityPriceConfig:
    """Erzeugt eine frische ElectricityPriceConfig-Instanz (verhindert PicklingError nach Hot-Reload)."""
    valid = {f.name for f in fields(ElectricityPriceConfig)}
    return ElectricityPriceConfig(**{k: v for k, v in asdict(prices).items() if k in valid})


@st.cache_data(show_spinner="Lade Marktpreise und Lastgang (2023–2025)...")
def get_all_years_data(load_label: str) -> pd.DataFrame:
    return load_model_timeseries(load_label)


@st.cache_data(show_spinner="Lade Speicherkonfigurationen...")
def get_config_combinations(cos_phi: float = 0.95) -> pd.DataFrame:
    try:
        df = load_storage_configurations(CONFIG_EXCEL_FILE, cos_phi=cos_phi)
    except TypeError:
        df = load_storage_configurations(CONFIG_EXCEL_FILE)
    df = df.copy()
    if "s_leistung_kva" not in df.columns:
        df["s_leistung_kva"] = (df["p_leistung_kw"] / max(cos_phi, 0.1)).round(0).astype(int)
    if "c_rate_typ" not in df.columns:
        df["c_rate_typ"] = np.where((df["p_leistung_kw"] / df["e_nenn_kwh"].clip(lower=1.0)) < 0.75, "0.5C", "1C")
    return df


def _df_to_cost_dict(df_costs: pd.DataFrame, val_col: str, fallback_prefix: str) -> dict[str, float]:
    breakdown: dict[str, float] = {}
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


def build_p_ps_sweep_list(
    p_min_kw: float,
    p_max_kw: float,
    step_kw: float,
    p_nap_max_kw: float,
) -> list[float]:
    hi = min(float(p_max_kw), float(p_nap_max_kw))
    lo = min(float(p_min_kw), hi)
    step = max(20.0, float(step_kw))

    vals = list(np.arange(lo, hi + 1e-6, step))
    if not vals or abs(vals[-1] - hi) > 1e-3:
        vals.append(hi)
    return sorted({round(float(v), 1) for v in vals})


def compute_npv_metrics(
    annual_cf_eur: float,
    capex_eur: float,
    lifetime_years: int,
    discount_rate_pct: float,
) -> dict[str, Any]:
    """Berechnet NPV, Annuität und Amortisation (strikt ohne Abzug von C_r)."""
    n = int(lifetime_years)
    r = float(discount_rate_pct) / 100.0
    cf = float(annual_cf_eur)
    i0 = float(capex_eur)

    years = np.arange(1, n + 1, dtype=int)
    if r > 0.0:
        disc_factors = (1.0 + r) ** (-years)
        pv_cfs = cf * disc_factors
        annuity_factor = (r * (1.0 + r) ** n) / (((1.0 + r) ** n) - 1.0)
    else:
        disc_factors = np.ones(n, dtype=float)
        pv_cfs = np.full(n, cf, dtype=float)
        annuity_factor = 1.0 / n if n > 0 else 0.0

    cum_nom = -i0 + np.cumsum(np.full(n, cf, dtype=float))
    cum_disc = -i0 + np.cumsum(pv_cfs)
    npv = float(cum_disc[-1]) if n > 0 else -i0

    stat_payback = round(i0 / cf, 1) if (i0 > 0 and cf > 0) else (0.0 if i0 == 0 and cf > 0 else None)
    dyn_payback = None
    if i0 == 0.0 and cf > 0:
        dyn_payback = 0.0
    else:
        for idx_y, val_cd in enumerate(cum_disc):
            if val_cd >= 0.0:
                prev_cd = -i0 if idx_y == 0 else float(cum_disc[idx_y - 1])
                frac = (-prev_cd) / float(pv_cfs[idx_y]) if pv_cfs[idx_y] > 0 else 0.0
                dyn_payback = round(idx_y + frac, 1)
                break

    df_cf = pd.DataFrame(
        {
            "Jahr": years,
            "Cashflow (€)": np.full(n, round(cf, 2)),
            "Abzinsung": np.round(disc_factors, 4),
            "Barwert (€)": np.round(pv_cfs, 2),
            "Kumuliert nominal (€)": np.round(cum_nom, 2),
            "Kapitalwert NPV (€)": np.round(cum_disc, 2),
        }
    )

    return {
        "npv_eur": round(npv, 2),
        "annuity_eur_a": round(npv * annuity_factor, 2),
        "static_payback_years": stat_payback,
        "dynamic_payback_years": dyn_payback,
        "cashflow_table": df_cf,
    }


# Session State initialisieren
if "page" not in st.session_state:
    st.session_state.page = "input"
if "capex_table" not in st.session_state:
    st.session_state.capex_table = pd.DataFrame(DEFAULT_CAPEX_ROWS)
if "opex_table" not in st.session_state:
    st.session_state.opex_table = pd.DataFrame(DEFAULT_OPEX_ROWS)


# ==============================================================================
# SEITE 1: PROJEKTSPEZIFISCHE EINGABEN & EXCEL-SCREENING
# ==============================================================================

def render_input_page():
    load_labels = list(LOAD_FILES.keys())
    default_load = st.session_state.get("load_label", load_labels[0])

    head_l, head_m, head_r = st.columns([2.8, 1.4, 1.0])
    with head_l:
        st.title("Batteriespeicher-Potenzialanalyse")
    with head_m:
        selected_load_label = st.selectbox(
            "Lastgang",
            options=load_labels,
            index=load_labels.index(default_load) if default_load in load_labels else 0,
        )
    with head_r:
        if "sweep_summary_df" in st.session_state:
            st.write("")
            if st.button("Zum Dashboard", use_container_width=True):
                st.session_state.page = "dashboard"
                st.rerun()

    df_all = get_all_years_data(selected_load_label)
    years_loaded = sorted(df_all.index.year.unique().tolist())
    year_span_str = f"{years_loaded[0]}–{years_loaded[-1]}" if len(years_loaded) > 1 else str(years_loaded[0])
    avg_energy_mwh = (df_all["p_last_kw"].sum() * 0.25) / 1000.0 / max(len(years_loaded), 1)
    max_load_kw = float(df_all["p_last_kw"].max())

    st.caption(
        f"Lastgang: **{selected_load_label}** | {year_span_str} ({len(df_all):,} Viertelstunden) | "
        f"Max. Lastspitze: {max_load_kw:.1f} kW | Ø Jahresarbeit: {avg_energy_mwh:.0f} MWh/a | "
        f"Alle Jahre werden simuliert und gemittelt".replace(",", ".")
    )

    # --- 1. PROJEKT & LAUFZEIT ---
    st.subheader("1. Projekt & Laufzeit")
    c1, c2, c3, c4 = st.columns([1.3, 1.3, 0.8, 0.8])
    with c1:
        project_name = st.text_input("Projektname", value=st.session_state.get("project_name", "Ladepark Am Listholze 64"))
    with c2:
        location = st.text_input("Standort", value=st.session_state.get("location", "Hannover"))
    with c3:
        lifetime_years = st.number_input(
            "Laufzeit (Jahre)", min_value=1, max_value=30,
            value=int(st.session_state.get("lifetime_years", 15)), step=1,
        )
    with c4:
        discount_rate_pct = st.number_input(
            "Kalkulationszins / Hurdle Rate (%)", min_value=0.0, max_value=25.0,
            value=float(st.session_state.get("discount_rate_pct", 6.0)), step=0.5, format="%.1f",
        )

    st.divider()

    # --- 2. SPEICHER & NETZANSCHLUSS ---
    st.subheader("2. Speicher & Netzanschluss")
    p1, p2, p3, p4 = st.columns(4)
    with p1:
        e_nenn_kwh = st.number_input(
            "Kapazität (kWh)", min_value=100.0, max_value=50000.0,
            value=float(st.session_state.get("e_nenn_kwh", 2000.0)), step=100.0,
        )
    with p2:
        p_lad_kw = st.number_input(
            "Ladeleistung (kW)", min_value=50.0, max_value=20000.0,
            value=float(st.session_state.get("p_lad_kw", 1000.0)), step=50.0,
        )
    with p3:
        p_ent_kw = st.number_input(
            "Entladeleistung (kW)", min_value=50.0, max_value=20000.0,
            value=float(st.session_state.get("p_ent_kw", 1000.0)), step=50.0,
        )
    with p4:
        s_nap_kva = st.number_input(
            "Netzanschluss (kVA)", min_value=100.0, max_value=20000.0,
            value=float(st.session_state.get("s_nap_kva", 1600.0)), step=100.0,
        )

    s1, s2 = st.columns(2)
    with s1:
        eta_rt_pct = st.slider(
            "Wirkungsgrad (%)", min_value=60, max_value=98,
            value=int(st.session_state.get("eta_rt_pct", 88)),
        )
    with s2:
        soc_min_pct, soc_max_pct = st.slider(
            "SoC-Fenster (%)", min_value=0, max_value=100,
            value=tuple(st.session_state.get("soc_range", (10, 90))),
        )

    p_nap_kw = s_nap_kva * 0.95
    st.caption(
        f"Wirkleistung Netzanschluss (cos φ = 0,95 fix): **{p_nap_kw:,.0f} kW** | "
        f"Start-/End-SoC: 50 % | PS-Reservefaktor: 1,10 | IDM-Horizont: 4 h".replace(",", ".")
    )

    st.divider()

    # --- 3. STROMPREIS & NETZENTGELTE (FESTPREIS) ---
    st.subheader("3. Strompreis & Netzentgelte")
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        c_fix_ct = st.number_input(
            "Festpreis Beschaffung (ct/kWh)", min_value=0.0, max_value=100.0,
            value=float(st.session_state.get("c_fix_ct", 10.0)), step=0.5, format="%.2f",
        )
    with m2:
        c_vertrieb_ct = st.number_input(
            "Vertriebsmarge (ct/kWh)", min_value=0.0, max_value=20.0,
            value=float(st.session_state.get("c_vertrieb_ct", 0.50)), step=0.05, format="%.2f",
        )
    with m3:
        c_ap_ct = st.number_input(
            "Arbeitspreis Netz (ct/kWh)", min_value=0.0, max_value=30.0,
            value=float(st.session_state.get("c_ap_ct", 2.50)), step=0.10, format="%.2f",
        )
    with m4:
        c_lp_eur_kw = st.number_input(
            "Leistungspreis (€/kW/a)", min_value=0.0, max_value=500.0,
            value=float(st.session_state.get("c_lp_eur_kw", 150.0)), step=5.0, format="%.0f",
        )

    default_prices = ElectricityPriceConfig()
    st.caption(
        f"Fixe Steuern & Umlagen (netto, ≤ 1 GWh/a): **{default_prices.c_su_gruppe_a_eur_kwh * 100:.2f} ct/kWh** | "
        f"Interne Filter im MILP: C_r = {default_prices.c_r_eur_mwh:.0f} €/MWh, C_BA = {default_prices.c_ba_eur_mwh:.2f} €/MWh "
        f"(C_r wird im Cashflow nicht abgezogen)."
    )

    st.divider()

    # --- 4. PEAK-SHAVING-SZENARIEN ---
    st.subheader("4. Peak-Shaving-Szenarien")
    sw1, sw2, sw3 = st.columns(3)
    with sw1:
        p_ps_min_kw = st.number_input(
            "Startschwelle min (kW)", min_value=100.0, max_value=float(p_nap_kw),
            value=max(100.0, min(float(st.session_state.get("p_ps_min_kw", 720.0)), float(p_nap_kw))),
            step=50.0, format="%.0f",
        )
    with sw2:
        p_ps_max_kw = st.number_input(
            "Startschwelle max (kW)", min_value=float(p_ps_min_kw), max_value=float(p_nap_kw),
            value=max(float(p_ps_min_kw), min(float(st.session_state.get("p_ps_max_kw", p_nap_kw)), float(p_nap_kw))),
            step=20.0, format="%.0f",
        )
    with sw3:
        p_ps_step_kw = st.number_input(
            "Schrittweite (kW)", min_value=20.0, max_value=1000.0,
            value=float(st.session_state.get("p_ps_step_kw", 200.0)),
            step=20.0, format="%.0f",
        )

    sweep_values = build_p_ps_sweep_list(p_ps_min_kw, p_ps_max_kw, p_ps_step_kw, p_nap_kw)
    st.caption(
        f"**{len(sweep_values)} Szenarien × {len(years_loaded)} Jahre:** "
        + ", ".join(f"{v:,.0f} kW".replace(",", ".") for v in sweep_values)
    )

    st.divider()

    # --- 5. INVESTITIONS- & BETRIEBSKOSTEN ---
    st.subheader("5. Investitions- & Betriebskosten")
    col_cap, col_op = st.columns(2)
    with col_cap:
        st.markdown("**CAPEX (€)**")
        edited_capex = st.data_editor(
            st.session_state.capex_table,
            key="capex_editor",
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True,
            height=320,
            column_config={
                "Position": st.column_config.TextColumn("Position", width="large"),
                "Betrag (€)": st.column_config.NumberColumn("Betrag (€)", min_value=0.0, step=1000.0, format="%.0f €"),
            },
        )
        capex_breakdown = _df_to_cost_dict(edited_capex, "Betrag (€)", "CAPEX")
        capex_total = float(sum(capex_breakdown.values()))
        st.markdown(f"**CAPEX gesamt:** {fmt_eur(capex_total)}")

    with col_op:
        st.markdown("**OPEX (€/Jahr)**")
        edited_opex = st.data_editor(
            st.session_state.opex_table,
            key="opex_editor",
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True,
            height=265,
            column_config={
                "Position": st.column_config.TextColumn("Position", width="large"),
                "Betrag (€/Jahr)": st.column_config.NumberColumn("Betrag (€/Jahr)", min_value=0.0, step=250.0, format="%.0f €"),
            },
        )
        dv_fee_pct = st.number_input(
            "Direktvermarktung (% vom Spot-Erlös)",
            min_value=0.0, max_value=100.0,
            value=float(st.session_state.get("dv_fee_pct", 0.0)), step=0.5, format="%.1f",
        )
        opex_breakdown = _df_to_cost_dict(edited_opex, "Betrag (€/Jahr)", "OPEX")
        opex_fix_total = float(sum(opex_breakdown.values()))
        st.markdown(f"**Fixe OPEX:** {fmt_eur(opex_fix_total)} / Jahr  +  **{dv_fee_pct:.1f} %** Direktvermarktung")

    st.divider()


    if st.button("Simulation starten", type="primary", use_container_width=True):
        cfg = BatteryConfig(
            e_nenn_kwh=float(e_nenn_kwh),
            p_b_laden_max_kw=float(p_lad_kw),
            p_b_entladen_max_kw=float(p_ent_kw),
            eta_rt=float(eta_rt_pct) / 100.0,
            soc_min=float(soc_min_pct) / 100.0,
            soc_max=float(soc_max_pct) / 100.0,
            s_nap_max_kva=float(s_nap_kva),
        )
        prices = ElectricityPriceConfig(
            beschaffung_modus_lp="festpreis",
            c_beschaffung_fix_ct_kwh=float(c_fix_ct),
            c_vertrieb_ct_kwh=float(c_vertrieb_ct),
            c_ap_ct_kwh=float(c_ap_ct),
            c_lp_eur_kw_a=float(c_lp_eur_kw),
        )

        for stale_key in (
            "val_extreme_df",
            "val_extreme_meta",
            "val_sens_res",
            "val_sens_meta",
            "mode_cmp_df",
            "mode_cmp_meta",
            "cfg_cmp_df",
            "cfg_cmp_meta",
        ):
            st.session_state.pop(stale_key, None)

        st.session_state.load_label = selected_load_label
        st.session_state.project_name = project_name
        st.session_state.location = location
        st.session_state.lifetime_years = int(lifetime_years)
        st.session_state.discount_rate_pct = float(discount_rate_pct)
        st.session_state.e_nenn_kwh = float(e_nenn_kwh)
        st.session_state.p_lad_kw = float(p_lad_kw)
        st.session_state.p_ent_kw = float(p_ent_kw)
        st.session_state.s_nap_kva = float(s_nap_kva)
        st.session_state.eta_rt_pct = int(eta_rt_pct)
        st.session_state.soc_range = (int(soc_min_pct), int(soc_max_pct))
        st.session_state.c_fix_ct = float(c_fix_ct)
        st.session_state.c_vertrieb_ct = float(c_vertrieb_ct)
        st.session_state.c_ap_ct = float(c_ap_ct)
        st.session_state.c_lp_eur_kw = float(c_lp_eur_kw)
        st.session_state.p_ps_min_kw = float(p_ps_min_kw)
        st.session_state.p_ps_max_kw = float(p_ps_max_kw)
        st.session_state.p_ps_step_kw = float(p_ps_step_kw)
        st.session_state.sweep_values = sweep_values
        st.session_state.dv_fee_pct = float(dv_fee_pct)
        st.session_state.capex_table = edited_capex.copy()
        st.session_state.opex_table = edited_opex.copy()
        st.session_state.capex_breakdown = capex_breakdown
        st.session_state.opex_breakdown = opex_breakdown
        st.session_state.capex_eur = capex_total
        st.session_state.opex_fix_eur_year = opex_fix_total
        st.session_state.cfg = cfg
        st.session_state.prices = prices
        st.session_state.years_loaded = years_loaded
        st.session_state.page = "calculating"
        st.rerun()


# ==============================================================================
# SEITE 2: BERECHNUNG (PARALLEL ÜBER ALLE JAHRE & SZENARIEN)
# ==============================================================================
def render_calculating_page():
    cfg: BatteryConfig = _fresh_cfg(st.session_state.cfg)
    prices: ElectricityPriceConfig = _fresh_prices(st.session_state.prices)
    sweep_values: list[float] = st.session_state.sweep_values
    years_loaded: list[int] = st.session_state.years_loaded
    df_all = get_all_years_data(st.session_state.load_label)

    st.title("Simulation läuft...")
    st.caption(
        f"{st.session_state.project_name} ({st.session_state.location}) | "
        f"Lastgang: {st.session_state.load_label} | "
        f"{len(sweep_values)} Szenarien × {len(years_loaded)} Jahre ({years_loaded[0]}–{years_loaded[-1]}) | "
        f"Parallelverarbeitung aktiv"
    )

    progress_bar = st.progress(0.0)
    status_text = st.empty()

    def on_progress(done: int, total: int, frac: float) -> None:
        pct = min(max(float(frac), 0.0), 1.0)
        progress_bar.progress(pct)
        status_text.text(f"Fortschritt: {pct * 100:.0f} %  ({done} von {total} Jahresläufen abgeschlossen)")

    df_summary_avg, df_yearly_all, zeitreihen_dict = run_scenario_sweep(
        df_input=df_all,
        p_ps_start_werte_kw=sweep_values,
        cfg=cfg,
        prices=prices,
        progress_callback=on_progress,
        parallel=True,
    )

    progress_bar.progress(1.0)
    status_text.text("Berechnung abgeschlossen.")

    st.session_state.sweep_summary_df = df_summary_avg
    st.session_state.yearly_all_df = df_yearly_all
    st.session_state.zeitreihen_dict = zeitreihen_dict
    st.session_state.page = "dashboard"
    st.rerun()


# ==============================================================================
# SEITE 3: ERGEBNIS-DASHBOARD, VALIDIERUNG & VERGLEICHE
# ==============================================================================
def _style_timeseries_fig(
    fig: go.Figure,
    title: str,
    y_title: str,
    x_range=None,
    y_range=None,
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
        height=315,
        hovermode="x unified",
        hoverlabel=dict(bgcolor="white", font_size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
        margin=dict(l=75, r=75, t=72, b=38),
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


def render_validation_tab(
    df_res_all: pd.DataFrame,
    years_loaded: list[int],
    cfg: BatteryConfig,
    prices: ElectricityPriceConfig,
    selected_p_start: float,
    load_label: str,
) -> None:
    """Tab 'Validierung & Verifizierung'."""
    st.subheader("Verifizierung & Validierung des Optimierungsmodells")

    c_yr, c_info = st.columns([0.8, 3.2])
    with c_yr:
        val_year = st.selectbox(
            "Referenzjahr für Prüfung",
            options=years_loaded,
            index=len(years_loaded) - 1,
            key="val_ref_year",
        )
    df_res_yr = df_res_all[df_res_all.index.year == val_year]
    df_input_all = get_all_years_data(load_label)
    df_input_yr = df_input_all[df_input_all.index.year == val_year]

    with c_info:
        st.write("")
        st.caption(
            f"Basis: Jahr **{val_year}** ({len(df_res_yr):,} Viertelstunden) | "
            f"Startschwelle: **{selected_p_start:,.0f} kW** | "
            f"Speicher: **{cfg.e_nenn_kwh:,.0f} kWh / {cfg.p_b_laden_max_kw:,.0f} kW** ({cfg.eta_rt * 100:.0f} %)".replace(",", ".")
        )

    sub1, sub2, sub3, sub4 = st.tabs(
        [
            "1. Bilanzprüfung",
            "2. Grenzwerttests",
            "3. Beispieltage (Trace)",
            "4. Sensitivitätsanalyse",
        ]
    )

    df_verify = verify_simulation_results(df_res_yr, cfg, prices, tol=1e-5)
    with sub1:
        n_total_checks = len(df_verify)
        n_passed = int((df_verify["Status"] == "BESTANDEN").sum())
        if n_passed == n_total_checks:
            st.success(f"Alle {n_total_checks} Bilanz- und Restriktionsprüfungen über {len(df_res_yr):,} Intervalle BESTANDEN.".replace(",", "."))
        else:
            st.error(f"{n_total_checks - n_passed} von {n_total_checks} Prüfungen FEHLGESCHLAGEN.")

        st.dataframe(
            df_verify,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Max_Abweichung": st.column_config.NumberColumn("Max. Abweichung", format="%.2e"),
                "Anzahl_Verletzungen": st.column_config.NumberColumn("Verletzungen", format="%d"),
                "Toleranz": st.column_config.NumberColumn("Toleranz", format="%.1e"),
            },
        )

    with sub2:
        g_col1, g_col2 = st.columns([1.4, 1.0])
        with g_col1:
            ext_scope = st.radio(
                "Testzeitraum Grenzwerttests",
                options=["Schnelltest (14 Tage)", "Volljahr (365 Tage)"],
                index=0,
                horizontal=True,
                key="val_ext_scope",
            )
        ext_days = 14 if ext_scope.startswith("Schnelltest") else None

        with g_col2:
            st.write("")
            run_ext = st.button("Grenzwerttests starten", type="primary", use_container_width=True, key="btn_run_ext")

        if run_ext:
            prog_ext = st.progress(0.0)
            stat_ext = st.empty()

            def _cb_ext(done: int, total: int, msg: str) -> None:
                prog_ext.progress(min(max(done / max(total, 1), 0.0), 1.0))
                stat_ext.text(msg)

            df_ext = run_extreme_condition_tests(
                df_input=df_input_yr,
                cfg=_fresh_cfg(cfg),
                prices=_fresh_prices(prices),
                test_days=ext_days,
                progress_callback=_cb_ext,
            )
            st.session_state.val_extreme_df = df_ext
            st.session_state.val_extreme_meta = f"Jahr {val_year} | {ext_scope}"
            prog_ext.empty()
            stat_ext.empty()

        if "val_extreme_df" in st.session_state:
            df_ext_show: pd.DataFrame = st.session_state.val_extreme_df
            st.caption(f"Gespeichertes Ergebnis: {st.session_state.get('val_extreme_meta', '')}")
            if (df_ext_show["Status"] == "BESTANDEN").all():
                st.success("Alle 3 Grenzwert- und Entartungstests BESTANDEN.")
            else:
                st.error("Mindestens ein Grenzwerttest ist FEHLGESCHLAGEN.")

            st.dataframe(
                df_ext_show,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Ist_Vollzyklen": st.column_config.NumberColumn("Ist Vollzyklen", format="%.2e"),
                    "Ist_R_ges_EUR": st.column_config.NumberColumn("Ist R_ges (€)", format="%.4f €"),
                    "Ist_Max_Netzdiff_kW": st.column_config.NumberColumn("Max |P_Netz−P_Last| (kW)", format="%.2e"),
                },
            )
        else:
            st.info("Klicke auf **„Grenzwerttests starten“**, um Konstantpreis-, Null-Speicher- und C_r → ∞-Test auszuführen.")

    rep_days = find_representative_days(df_res_yr, cfg, p_ps_start_kw=selected_p_start)
    with sub3:
        naive_yr = _to_naive_index(pd.DatetimeIndex(df_res_yr.index))
        min_d, max_d = naive_yr.min().date(), naive_yr.max().date()

        preset_options = list(rep_days.keys()) + ["manuell"]
        preset_labels = {
            k: f"{v['label']} ({v['datum'].strftime('%d.%m.%Y')})" if v["verfuegbar"] else f"{v['label']} (nicht aufgetreten)"
            for k, v in rep_days.items()
        }
        preset_labels["manuell"] = "Manuelle Datumsauswahl"

        t_col1, t_col2 = st.columns([1.8, 1.0])
        with t_col1:
            sel_preset = st.selectbox(
                "Beispieltag auswählen",
                options=preset_options,
                format_func=lambda k: preset_labels[k],
                key=f"trace_preset_{val_year}_{int(selected_p_start)}",
            )

        if sel_preset == "manuell":
            with t_col2:
                chosen_date = st.date_input(
                    "Datum",
                    value=rep_days["peak_shaving"]["datum"],
                    min_value=min_d,
                    max_value=max_d,
                    format="DD.MM.YYYY",
                    key=f"trace_manual_{val_year}_{int(selected_p_start)}",
                )
            trace_title = "Manuelle Detailanalyse"
            st.caption(f"Manuell gewählter Tag: **{chosen_date.strftime('%d.%m.%Y')}**")
        else:
            info_sel = rep_days[sel_preset]
            chosen_date = info_sel["datum"]
            trace_title = info_sel["label"]
            st.caption(f"Auswahlkriterium: **{info_sel['begruendung']}**")

        if chosen_date is None:
            st.info(rep_days[sel_preset]["begruendung"])
        else:
            kpi_day = compute_day_kpis(df_res_yr, chosen_date, cfg, selected_p_start)
            tk1, tk2, tk3, tk4 = st.columns(4)
            with tk1:
                with st.container(border=True):
                    st.metric("Tages-Peak (ohne → mit)", f"{kpi_day['Tages_Peak_ohne_kW']:.0f} → {kpi_day['Tages_Peak_mit_kW']:.0f} kW")
                    st.caption(f"Kappung: {kpi_day['Spitzenkappung_kW']:.1f} kW")
            with tk2:
                with st.container(border=True):
                    st.metric("DAM Kauf / Verkauf", f"{kpi_day['DAM_Kauf_kWh']:.0f} / {kpi_day['DAM_Verkauf_kWh']:.0f} kWh")
                    st.caption(f"IDM Kauf / Verkauf: {kpi_day['IDM_Kauf_kWh']:.0f} / {kpi_day['IDM_Verkauf_kWh']:.0f} kWh")
            with tk3:
                with st.container(border=True):
                    st.metric("Tages-Durchsatz", f"{kpi_day['Durchsatz_kWh']:.0f} kWh")
                    st.caption(f"Tages-Vollzyklen: {kpi_day['Tages_Vollzyklen']:.2f}")
            with tk4:
                with st.container(border=True):
                    tot_neg = kpi_day["Neg_DAM_Intervalle"] + kpi_day["Neg_IDM_Intervalle"]
                    tot_ok = kpi_day["Neg_DAM_Verifiziert"] + kpi_day["Neg_IDM_Verifiziert"]
                    st.metric("Negativpreis-Check", f"{tot_ok} / {tot_neg} OK")
                    st.caption(f"Max. Netzeinsp. ≤0 €: {kpi_day['Max_Netzeinspeisung_bei_NegPreis_kW']:.2e} kW")

            fig_trace = plot_trace_day(df_res_yr, chosen_date, cfg, selected_p_start, title_prefix=trace_title)
            st.pyplot(fig_trace, use_container_width=True)

    with sub4:
        sc1, sc2 = st.columns([1.6, 1.0])
        with sc1:
            sens_scope = st.radio(
                "Simulationszeitraum Sensitivität",
                options=["Kurztest (30 Tage)", "Quartal (90 Tage)", "Volljahr (365 Tage)"],
                index=0,
                horizontal=True,
                key="val_sens_scope",
            )
        sens_days = 30 if sens_scope.startswith("Kurztest") else (90 if sens_scope.startswith("Quartal") else None)

        with sc2:
            st.write("")
            run_sens = st.button("Sensitivitätsanalyse starten", type="primary", use_container_width=True, key="btn_run_sens")

        if run_sens:
            prog_s = st.progress(0.0)
            stat_s = st.empty()

            def _cb_sens(done: int, total: int, msg: str) -> None:
                prog_s.progress(min(max(done / max(total, 1), 0.0), 1.0))
                stat_s.text(msg)

            sens_res = run_sensitivity_analysis(
                df_input=df_input_yr,
                cfg=_fresh_cfg(cfg),
                prices=_fresh_prices(prices),
                p_ps_start_base_kw=selected_p_start,
                test_days=sens_days,
                parallel=True,
                progress_callback=_cb_sens,
            )
            st.session_state.val_sens_res = sens_res
            st.session_state.val_sens_meta = f"Jahr {val_year} | Basis P_PS={selected_p_start:.0f} kW | {sens_scope}"
            prog_s.empty()
            stat_s.empty()

        if "val_sens_res" in st.session_state:
            sres = st.session_state.val_sens_res
            st.caption(f"Gespeichertes Ergebnis: {st.session_state.get('val_sens_meta', '')}")

            st.markdown("**Monotonie-Prüfungen**")
            st.dataframe(
                sres["monotonie_df"],
                use_container_width=True,
                hide_index=True,
                column_config={"Max_Gegenbewegung": st.column_config.NumberColumn(format="%.4f")},
            )

            st.markdown("**4.1 Sensitivität Verschleißkosten (C_r)**")
            st.pyplot(plot_sensitivity_cr(sres["df_cr"], sres["zeitraum_label"]), use_container_width=True)

            st.markdown("**4.2 Sensitivität Round-Trip-Wirkungsgrad (η_RT)**")
            st.pyplot(plot_sensitivity_eta(sres["df_eta"], sres["zeitraum_label"]), use_container_width=True)

            st.markdown(f"**4.3 Trade-off Peak-Shaving-Startschwelle (Optimum: {sres['ps_optimum_kw']:,.0f} kW)**".replace(",", "."))
            st.pyplot(plot_sensitivity_ps_tradeoff(sres["df_ps"], sres["zeitraum_label"]), use_container_width=True)
        else:
            st.info("Klicke auf **„Sensitivitätsanalyse starten“** (16 Läufe parallel auf mehreren CPU-Kernen).")


def render_mode_comparison_tab(
    df_all: pd.DataFrame,
    years_loaded: list[int],
    load_label: str,
    cfg: BatteryConfig,
    prices: ElectricityPriceConfig,
    selected_p_start: float,
) -> None:
    """Tab 'Vergleich Betriebsweisen': 5 Modi + DAM-Referenz ohne Lastgang."""
    st.subheader("Vergleich der 5 Betriebsweisen")
    st.caption(
        f"Gewählter Speicher: **{cfg.e_nenn_kwh:,.0f} kWh / {cfg.p_b_laden_max_kw:,.0f} kW Laden / "
        f"{cfg.p_b_entladen_max_kw:,.0f} kW Entladen** ({cfg.eta_rt * 100:.0f} %) | "
        f"NAP: **{cfg.s_nap_max_kva:,.0f} kVA ({cfg.p_nap_max_kw:,.0f} kW)** | "
        f"PS-Schwelle Multi-Use: **{selected_p_start:,.0f} kW** | Nur PS: **auto-optimiert** | "
        f"Nur DAM: **Max-Hüllkurve P_Ref,max** | Lastgang: **{load_label}**".replace(",", ".")
    )

    c1, c2 = st.columns([0.9, 2.1])
    with c1:
        mode_year = st.selectbox("Auswertungsjahr", options=years_loaded, index=len(years_loaded) - 1, key="mc_year")
    with c2:
        st.write("")
        run_modes = st.button(
            f"Alle 5 Betriebsvarianten berechnen ({mode_year})",
            type="primary",
            use_container_width=True,
            key="btn_run_5_modes",
        )

    if run_modes:
        df_yr = df_all[df_all.index.year == mode_year].copy()
        cfg_f = _fresh_cfg(cfg)
        prices_f = _fresh_prices(prices)
        prog = st.progress(0.0)
        stat = st.empty()

        def _cb(done: int, total: int, frac: float) -> None:
            prog.progress(min(max(frac, 0.0), 1.0))
            stat.text(f"Betriebsweise {done} von {total} abgeschlossen ({frac * 100:.0f} %)")

        df_modes = run_mode_comparison(
            df_year=df_yr,
            p_ps_start_kw=float(selected_p_start),
            cfg=cfg_f,
            prices=prices_f,
            progress_callback=_cb,
        )
        dam_bench = berechne_dam_standalone_benchmark(df_yr, cfg_f, prices_f)

        st.session_state.mode_cmp_df = df_modes
        st.session_state.mode_cmp_dam_bench = dam_bench
        st.session_state.mode_cmp_meta = (
            f"Jahr {mode_year} | {cfg.e_nenn_kwh:,.0f} kWh / {cfg.p_b_entladen_max_kw:,.0f} kW | "
            f"Multi-Use PS-Schwelle {selected_p_start:,.0f} kW | Nur PS auto-optimiert | Nur DAM mit P_Ref,max".replace(",", ".")
        )
        prog.empty()
        stat.empty()

    if "mode_cmp_df" not in st.session_state or st.session_state.mode_cmp_df.empty:
        st.info("Klicke auf **„Alle 5 Betriebsvarianten berechnen“**, um alle 5 Betriebsweisen sowie die DAM-Referenz ohne Lastgang zu berechnen.")
        return

    df_m: pd.DataFrame = st.session_state.mode_cmp_df.copy()
    dam_bench: dict[str, float] | None = st.session_state.get("mode_cmp_dam_bench")
    st.caption(f"Berechnungsbasis: {st.session_state.get('mode_cmp_meta', '')}")

    row_ps = df_m.loc[df_m["mode"] == "ps_only"].iloc[0]
    row_dam = df_m.loc[df_m["mode"] == "dam_only"].iloc[0]
    r_multi = float(df_m.loc[df_m["mode"] == "multi_use", "r_ges_eur"].iloc[0])
    r_best_other = float(df_m.loc[df_m["mode"] != "multi_use", "r_ges_eur"].max())
    r_sum_ps_spot = float(df_m.loc[df_m["mode"].isin(["ps_only", "dam_idm"]), "r_ges_eur"].sum())

    # Haupt-KPIs der 5 Betriebsweisen
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        with st.container(border=True):
            st.metric("Multi-Use Jahreserlös", fmt_eur(r_multi))
            st.caption("PS + DAM + IDM + Eigenversorgung")
    with k2:
        with st.container(border=True):
            st.metric("Multi-Use-Mehrwert", f"{r_multi - r_best_other:+,.0f} €".replace(",", "."))
            st.caption("ggü. bestem Einzel- / Spot-Modus")
    with k3:
        with st.container(border=True):
            st.metric("Kannibalisierungseffekt", f"{r_multi - r_sum_ps_spot:+,.0f} €".replace(",", "."))
            st.caption("ggü. Summe (Nur PS + Spotmarkt)")
    with k4:
        with st.container(border=True):
            ps_opt_kw = float(row_ps["p_ps_start_kw"]) if "p_ps_start_kw" in df_m.columns else float(row_ps["p_ps_max_neu_kw"])
            st.metric("Opt. Schwelle (Nur PS)", f"{ps_opt_kw:,.0f} kW".replace(",", "."))
            st.caption(f"Peak-Reduktion: {row_ps['peak_reduktion_kw']:.1f} kW")

    # DAM-Referenzvergleich (kein 6. Modus, sondern Benchmark ohne EV-Lastgang)
    if dam_bench is not None:
        r_dam_max = float(dam_bench["r_dam_max_eur"])
        r_dam_env = float(row_dam["r_dam_eur"])
        diff_eur = r_dam_env - r_dam_max
        diff_pct = (diff_eur / r_dam_max * 100.0) if abs(r_dam_max) > 1e-6 else 0.0

        with st.container(border=True):
            st.markdown("**Day-Ahead-Referenzvergleich: Einfluss des EV-Lastgangs am Netzanschluss**")
            d1, d2, d3 = st.columns(3)
            with d1:
                st.metric("DAM-Maximum (ohne Lastgang)", fmt_eur(r_dam_max))
                st.caption(f"Standalone am NAP | {dam_bench['vollzyklen_max']:.1f} Vollzyklen/a")
            with d2:
                st.metric("DAM mit Max-Hüllkurve (P_Ref,max)", fmt_eur(r_dam_env))
                st.caption(f"Konservativ am Ladepark | {float(row_dam['vollzyklen']):.1f} Vollzyklen/a")
            with d3:
                st.metric("Erlöseinbuße durch EV-Last", f"{diff_eur:+,.0f} € ({diff_pct:+.1f} %)".replace(",", "."))
                st.caption("Differenz durch gemeinsame NAP-Nutzung")

    # Balkendiagramm der 5 Betriebsweisen + Referenzmarker über dem DAM-Balken
    fig_m = go.Figure()
    for col, lbl, clr in [
        ("r_ps_eur", "Peak-Shaving", "#059669"),
        ("r_dam_eur", "Day-Ahead (DAM)", "#0284c7"),
        ("r_idm_eur", "Intraday (IDM)", "#f59e0b"),
        ("r_eigenversorgung_netto_eur", "Eigenversorgung / Verluste (netto)", "#7c3aed"),
    ]:
        fig_m.add_trace(go.Bar(x=df_m["modus_label"], y=df_m[col], name=lbl, marker_color=clr))
    fig_m.add_trace(go.Scatter(
        x=df_m["modus_label"],
        y=df_m["r_ges_eur"],
        mode="markers+text",
        name="Jahreserlös gesamt",
        text=[fmt_eur(v) for v in df_m["r_ges_eur"]],
        textposition="top center",
        marker=dict(color="#0f172a", size=8),
    ))
    if dam_bench is not None:
        r_dam_max = float(dam_bench["r_dam_max_eur"])
        fig_m.add_trace(go.Scatter(
            x=[row_dam["modus_label"]],
            y=[r_dam_max],
            mode="markers+text",
            name="DAM-Referenz (ohne Lastgang)",
            text=[f"Max ohne Last: {fmt_eur(r_dam_max)}"],
            textposition="top center",
            textfont=dict(color="#dc2626", size=11),
            marker=dict(symbol="diamond", size=11, color="#dc2626", line=dict(color="white", width=1.2)),
        ))

    fig_m.update_layout(
        title="Jahreserlös nach Betriebsweise (inkl. DAM-Referenz ohne Lastgang)",
        barmode="relative",
        height=430,
        yaxis_title="Jahreserlös (€/a)",
        legend=dict(orientation="h", y=1.12),
        margin=dict(l=55, r=25, t=65, b=40),
    )
    st.plotly_chart(fig_m, use_container_width=True)

    # PS-Schwelle nur für Modi mit aktivem Peak-Shaving anzeigen
    if "p_ps_start_kw" in df_m.columns:
        df_m["ps_schwelle_disp"] = np.where(df_m["mode"].isin(["ps_only", "multi_use"]), df_m["p_ps_start_kw"], np.nan)
    else:
        df_m["ps_schwelle_disp"] = np.nan

    df_m_disp = df_m[
        [
            "modus_label", "ps_schwelle_disp", "r_ps_eur", "r_dam_eur", "r_idm_eur",
            "r_eigenversorgung_netto_eur", "r_ges_eur", "p_ps_max_neu_kw",
            "peak_reduktion_kw", "vollzyklen",
        ]
    ].rename(
        columns={
            "modus_label": "Betriebsweise",
            "ps_schwelle_disp": "PS-Schwelle (kW)",
            "r_ps_eur": "Peak-Shaving (€/a)",
            "r_dam_eur": "Day-Ahead (€/a)",
            "r_idm_eur": "Intraday (€/a)",
            "r_eigenversorgung_netto_eur": "Eigenvers. / Verluste (€/a)",
            "r_ges_eur": "Jahreserlös (€/a)",
            "p_ps_max_neu_kw": "Spitze mit BESS (kW)",
            "peak_reduktion_kw": "Peak-Reduktion (kW)",
            "vollzyklen": "Vollzyklen (/a)",
        }
    )
    st.dataframe(
        df_m_disp,
        use_container_width=True,
        hide_index=True,
        column_config={
            "PS-Schwelle (kW)": st.column_config.NumberColumn(format="%.1f kW"),
            "Peak-Shaving (€/a)": st.column_config.NumberColumn(format="%.0f €"),
            "Day-Ahead (€/a)": st.column_config.NumberColumn(format="%.0f €"),
            "Intraday (€/a)": st.column_config.NumberColumn(format="%.0f €"),
            "Eigenvers. / Verluste (€/a)": st.column_config.NumberColumn(format="%.0f €"),
            "Jahreserlös (€/a)": st.column_config.NumberColumn(format="%.0f €"),
            "Spitze mit BESS (kW)": st.column_config.NumberColumn(format="%.1f kW"),
            "Peak-Reduktion (kW)": st.column_config.NumberColumn(format="%.1f kW"),
            "Vollzyklen (/a)": st.column_config.NumberColumn(format="%.1f"),
        },
    )




def render_config_comparison_tab(
    df_all: pd.DataFrame,
    years_loaded: list[int],
    load_label: str,
    cfg: BatteryConfig,
    prices: ElectricityPriceConfig,
    selected_p_start: float,
) -> None:
    """Tab 'Konfigurationsvergleich': Bis zu 5 Socomec-Kombinationen auswählen -> Multi-Use Jahreserlös."""
    st.subheader("Vergleich ausgewählter Speicherkonfigurationen (Multi-Use)")

    try:
        df_cfgs = get_config_combinations(cos_phi=cfg.cos_phi)
    except Exception as exc:
        st.error(f"Konfigurationsdatei `{CONFIG_EXCEL_FILE}` konnte nicht geladen werden: {exc}")
        return

    st.caption(
        f"Lastgang: **{load_label}** | Netzanschluss: **{cfg.s_nap_max_kva:,.0f} kVA "
        f"({cfg.p_nap_max_kw:,.0f} kW, cos φ = {cfg.cos_phi:.2f})** | "
        f"**{len(df_cfgs)} Kombinationen** aus Excel verfügbar".replace(",", ".")
    )

    with st.expander(f"Vollständige Liste aller {len(df_cfgs)} Speicherkonfigurationen anzeigen", expanded=False):
        st.dataframe(
            df_cfgs[["konfiguration", "c_rate_typ", "s_leistung_kva", "p_leistung_kw", "e_nenn_kwh"]].rename(
                columns={
                    "konfiguration": "Kombination",
                    "c_rate_typ": "Typ",
                    "s_leistung_kva": "Leistung (kVA)",
                    "p_leistung_kw": "Wirkleistung (kW)",
                    "e_nenn_kwh": "Kapazität (kWh)",
                }
            ),
            use_container_width=True,
            hide_index=True,
            height=280,
            column_config={
                "Leistung (kVA)": st.column_config.NumberColumn(format="%.0f"),
                "Wirkleistung (kW)": st.column_config.NumberColumn(format="%.1f"),
                "Kapazität (kWh)": st.column_config.NumberColumn(format="%.0f"),
            },
        )

    c1, c2 = st.columns([0.9, 1.3])
    with c1:
        cmp_year = st.selectbox("Auswertungsjahr", options=years_loaded, index=len(years_loaded) - 1, key="cc_year")
    with c2:
        ps_mode_lbl = st.selectbox(
            "Peak-Shaving-Startschwelle",
            options=["Automatisch je Speichergröße", f"Fix ({selected_p_start:.0f} kW)"],
            key="cc_ps_mode",
        )

    option_indices = df_cfgs.index.tolist()

    def _fmt_cfg_opt(i: int) -> str:
        r = df_cfgs.loc[i]
        return f"{r['konfiguration']}  ({int(r['s_leistung_kva'])} kVA / {int(r['e_nenn_kwh'])} kWh · {r['c_rate_typ']})"

    selected_indices = st.multiselect(
        "Bis zu 5 Speicherkonfigurationen für den Multi-Use-Vergleich auswählen",
        options=option_indices,
        max_selections=5,
        format_func=_fmt_cfg_opt,
        placeholder="Kombinationen aus der Liste wählen (max. 5)...",
        key="cc_selected_cfgs",
    )

    n_sel = len(selected_indices)
    run_cmp = st.button(
        f"Multi-Use-Jahreserlös für {n_sel} ausgewählte Konfiguration(en) berechnen ({cmp_year})"
        if n_sel > 0
        else "Bitte oben mindestens 1 Konfiguration auswählen (max. 5)",
        type="primary",
        use_container_width=True,
        disabled=n_sel == 0,
        key="btn_run_cfg_cmp",
    )

    if run_cmp and n_sel > 0:
        df_sel = df_cfgs.loc[selected_indices].reset_index(drop=True)
        df_yr = df_all[df_all.index.year == cmp_year].copy()
        ps_mode = "auto" if ps_mode_lbl.startswith("Automatisch") else "fix"

        prog = st.progress(0.0)
        stat = st.empty()

        def _cb(done: int, total: int, frac: float) -> None:
            prog.progress(min(max(frac, 0.0), 1.0))
            stat.text(f"Konfiguration {done} von {total} abgeschlossen ({frac * 100:.0f} %)")

        df_res_cmp = run_config_screening(
            df_year=df_yr,
            df_configs=df_sel,
            base_cfg=_fresh_cfg(cfg),
            prices=_fresh_prices(prices),
            p_ps_mode=ps_mode,
            p_ps_fix_kw=float(selected_p_start),
            progress_callback=_cb,
            parallel=True,
            mode="multi_use",
        )
        # Zusatzinfos (kVA & C-Rate-Typ) sauber anfügen
        meta_cols = df_sel[["konfiguration", "s_leistung_kva", "c_rate_typ"]].drop_duplicates(subset=["konfiguration"])
        df_res_cmp = df_res_cmp.merge(meta_cols, on="konfiguration", how="left")
        df_res_cmp["r_ges_per_kwh"] = np.where(df_res_cmp["e_nenn_kwh"] > 0, df_res_cmp["r_ges_eur"] / df_res_cmp["e_nenn_kwh"], 0.0)
        df_res_cmp = df_res_cmp.sort_values("r_ges_eur", ascending=False).reset_index(drop=True)

        st.session_state.cfg_cmp_df = df_res_cmp
        st.session_state.cfg_cmp_meta = f"Jahr {cmp_year} | Modus: Multi-Use | PS-Schwelle: {ps_mode_lbl} | {len(df_res_cmp)} Konfigurationen"
        prog.empty()
        stat.empty()

    if "cfg_cmp_df" not in st.session_state or st.session_state.cfg_cmp_df.empty:
        return

    df_c: pd.DataFrame = st.session_state.cfg_cmp_df
    st.caption(f"Berechnungsbasis: {st.session_state.get('cfg_cmp_meta', '')}")

    top = df_c.iloc[0]
    st.success(
        f"**Höchster Multi-Use-Jahreserlös:** {top['konfiguration']} "
        f"({int(top['s_leistung_kva'])} kVA / {int(top['e_nenn_kwh'])} kWh · {top['c_rate_typ']}) — "
        f"**{fmt_eur(float(top['r_ges_eur']))}/a** "
        f"(PS: {fmt_eur(float(top['r_ps_eur']))} | DAM: {fmt_eur(float(top['r_dam_eur']))} | "
        f"IDM: {fmt_eur(float(top['r_idm_eur']))} | Eigenvers.: {fmt_eur(float(top['r_eigenversorgung_netto_eur']))})"
    )

    fig_c = go.Figure()
    for col, lbl, clr in [
        ("r_ps_eur", "Peak-Shaving", "#059669"),
        ("r_dam_eur", "Day-Ahead (DAM)", "#0284c7"),
        ("r_idm_eur", "Intraday (IDM)", "#f59e0b"),
        ("r_eigenversorgung_netto_eur", "Eigenversorgung (netto)", "#7c3aed"),
    ]:
        fig_c.add_trace(go.Bar(x=df_c["konfiguration"], y=df_c[col], name=lbl, marker_color=clr))
    fig_c.add_trace(go.Scatter(
        x=df_c["konfiguration"],
        y=df_c["r_ges_eur"],
        mode="markers+text",
        name="Jahreserlös gesamt",
        text=[fmt_eur(v) for v in df_c["r_ges_eur"]],
        textposition="top center",
        marker=dict(color="#0f172a", size=8),
    ))
    fig_c.update_layout(
        title="Multi-Use-Jahreserlös der ausgewählten Speicherkonfigurationen",
        barmode="relative",
        height=400,
        yaxis_title="Jahreserlös (€/a)",
        legend=dict(orientation="h", y=1.10),
        margin=dict(l=55, r=25, t=55, b=40),
    )
    st.plotly_chart(fig_c, use_container_width=True)

    df_c_disp = df_c[
        [
            "konfiguration", "c_rate_typ", "s_leistung_kva", "p_leistung_kw", "e_nenn_kwh",
            "p_ps_start_kw", "r_ps_eur", "r_dam_eur", "r_idm_eur",
            "r_eigenversorgung_netto_eur", "r_ges_eur", "r_ges_per_kwh", "vollzyklen",
        ]
    ].rename(
        columns={
            "konfiguration": "Kombination",
            "c_rate_typ": "Typ",
            "s_leistung_kva": "Leistung (kVA)",
            "p_leistung_kw": "Wirkleistung (kW)",
            "e_nenn_kwh": "Kapazität (kWh)",
            "p_ps_start_kw": "PS-Schwelle (kW)",
            "r_ps_eur": "Peak-Shaving (€/a)",
            "r_dam_eur": "Day-Ahead (€/a)",
            "r_idm_eur": "Intraday (€/a)",
            "r_eigenversorgung_netto_eur": "Eigenversorgung (€/a)",
            "r_ges_eur": "Jahreserlös (€/a)",
            "r_ges_per_kwh": "Spez. Erlös (€/kWh/a)",
            "vollzyklen": "Vollzyklen (/a)",
        }
    )
    st.dataframe(
        df_c_disp,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Leistung (kVA)": st.column_config.NumberColumn(format="%.0f"),
            "Wirkleistung (kW)": st.column_config.NumberColumn(format="%.1f"),
            "Kapazität (kWh)": st.column_config.NumberColumn(format="%.0f"),
            "PS-Schwelle (kW)": st.column_config.NumberColumn(format="%.0f"),
            "Peak-Shaving (€/a)": st.column_config.NumberColumn(format="%.0f €"),
            "Day-Ahead (€/a)": st.column_config.NumberColumn(format="%.0f €"),
            "Intraday (€/a)": st.column_config.NumberColumn(format="%.0f €"),
            "Eigenversorgung (€/a)": st.column_config.NumberColumn(format="%.0f €"),
            "Jahreserlös (€/a)": st.column_config.NumberColumn(format="%.0f €"),
            "Spez. Erlös (€/kWh/a)": st.column_config.NumberColumn(format="%.1f €"),
            "Vollzyklen (/a)": st.column_config.NumberColumn(format="%.1f"),
        },
    )


def render_dashboard_page():
    cfg: BatteryConfig = _fresh_cfg(st.session_state.cfg)
    prices: ElectricityPriceConfig = _fresh_prices(st.session_state.prices)
    df_summary: pd.DataFrame = st.session_state.sweep_summary_df
    zeitreihen_dict: dict[float, pd.DataFrame] = st.session_state.zeitreihen_dict
    years_loaded: list[int] = st.session_state.years_loaded
    year_span_str = f"{years_loaded[0]}–{years_loaded[-1]}" if len(years_loaded) > 1 else str(years_loaded[0])

    capex_eur = float(st.session_state.capex_eur)
    opex_fix_eur = float(st.session_state.opex_fix_eur_year)
    dv_fee_pct = float(st.session_state.dv_fee_pct)
    lifetime_years = int(st.session_state.lifetime_years)
    discount_rate_pct = float(st.session_state.discount_rate_pct)

    df_sweep = df_summary.copy()
    spot_brutto = (df_sweep["r_dam_eur"] + df_sweep["r_idm_eur"]).clip(lower=0.0)
    df_sweep["dv_kosten_eur"] = spot_brutto * (dv_fee_pct / 100.0)
    df_sweep["opex_gesamt_eur"] = opex_fix_eur + df_sweep["dv_kosten_eur"]
    df_sweep["bess_netto_cf_eur"] = df_sweep["r_ges_eur"] - df_sweep["opex_gesamt_eur"]
    df_sweep["npv_eur"] = [
        compute_npv_metrics(cf, capex_eur, lifetime_years, discount_rate_pct)["npv_eur"]
        for cf in df_sweep["bess_netto_cf_eur"]
    ]

    best_idx = int(df_sweep["bess_netto_cf_eur"].idxmax())
    best_p_start = float(df_sweep.loc[best_idx, "p_ps_start_kw"])

    # Kopfzeile
    head_l, head_m, head_r = st.columns([3.0, 1.3, 0.9])
    with head_l:
        st.title(f"Dashboard: {st.session_state.project_name}")
        st.caption(
            f"{st.session_state.location} | Lastgang: {st.session_state.get('load_label', '')} | "
            f"Ø {year_span_str} | "
            f"{cfg.e_nenn_kwh:,.0f} kWh / {cfg.p_b_laden_max_kw:,.0f} kW Laden / "
            f"{cfg.p_b_entladen_max_kw:,.0f} kW Entladen ({cfg.eta_rt * 100:.0f} %) | "
            f"NAP: {cfg.p_nap_max_kw:,.0f} kW".replace(",", ".")
        )
    with head_m:
        scen_options = df_sweep["p_ps_start_kw"].tolist()
        selected_p_start = st.selectbox(
            "Startschwelle Peak-Shaving",
            options=scen_options,
            index=scen_options.index(best_p_start),
            format_func=lambda p: (
                f"{p:,.0f} kW (Optimum)".replace(",", ".")
                if abs(p - best_p_start) < 1e-3
                else f"{p:,.0f} kW".replace(",", ".")
            ),
        )
    with head_r:
        st.write("")
        if st.button("Neue Berechnung", use_container_width=True):
            st.session_state.page = "input"
            st.rerun()

    row_sel = df_sweep[np.isclose(df_sweep["p_ps_start_kw"], selected_p_start)].iloc[0]
    p_key = float(row_sel["p_ps_start_kw"])
    df_res_all = zeitreihen_dict[p_key]

    npv_res = compute_npv_metrics(
        annual_cf_eur=float(row_sel["bess_netto_cf_eur"]),
        capex_eur=capex_eur,
        lifetime_years=lifetime_years,
        discount_rate_pct=discount_rate_pct,
    )

    tab_dash, tab_val, tab_modes, tab_cfgs = st.tabs([
        "Ergebnisse & Analyse",
        "Validierung & Verifizierung",
        "Vergleich Betriebsweisen",
        "Konfigurationsvergleich",
    ])

    # ==========================================================================
    # TAB 1: ERGEBNISSE & ANALYSE
    # ==========================================================================
    with tab_dash:
        st.subheader(f"Kennzahlen (Ø {year_span_str} | Startschwelle {selected_p_start:,.0f} kW)".replace(",", "."))

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            with st.container(border=True):
                st.metric("Day-Ahead-Erlös", fmt_eur(row_sel["r_dam_eur"]))
                st.caption("Ø pro Jahr (Stufe 1)")
        with k2:
            with st.container(border=True):
                st.metric("Intraday-Erlös", fmt_eur(row_sel["r_idm_eur"]))
                st.caption("Ø pro Jahr (Stufe 2 inkl. C_BA)")
        with k3:
            with st.container(border=True):
                st.metric("Peak-Shaving-Erlös", fmt_eur(row_sel["r_ps_eur"]))
                st.caption(f"Spitze: {row_sel['p_ps_ohne_kw']:.0f} → {row_sel['p_ps_max_neu_kw']:.0f} kW")
        with k4:
            with st.container(border=True):
                st.metric("Eigenversorgung", fmt_eur(row_sel["r_eigenversorgung_netto_eur"]))
                st.caption(f"Verlustabgaben: {fmt_eur(row_sel['mehrkosten_verlust_abgaben_eur'])}")

        k5, k6, k7, k8 = st.columns(4)
        with k5:
            with st.container(border=True):
                st.metric("Brutto-Erlös / Jahr", fmt_eur(row_sel["r_ges_eur"]))
                st.caption("Summe aller Erlösströme")
        with k6:
            with st.container(border=True):
                st.metric("Netto-Cashflow / Jahr", fmt_eur(row_sel["bess_netto_cf_eur"]))
                st.caption(f"OPEX: {fmt_eur(row_sel['opex_gesamt_eur'])} / Jahr")
        with k7:
            with st.container(border=True):
                st.metric(f"Kapitalwert ({lifetime_years} J.)", fmt_eur(npv_res["npv_eur"]))
                dyn_str = f"{npv_res['dynamic_payback_years']:.1f} J." if npv_res["dynamic_payback_years"] is not None else "–"
                st.caption(f"CAPEX: {fmt_eur(capex_eur)} | Amortisation: {dyn_str}")
        with k8:
            with st.container(border=True):
                st.metric("Vollzyklen / Jahr", f"{row_sel['vollzyklen']:.1f}")
                st.caption(f"Benutzungsdauer: {row_sel['t_benutzung_ohne_h']:.0f} → {row_sel['t_benutzung_mit_h']:.0f} h/a")

        with st.expander(f"Szenario-Vergleich Startschwellen (Ø {year_span_str})", expanded=True):
            fig_sweep = go.Figure()
            fig_sweep.add_trace(go.Bar(
                x=df_sweep["p_ps_start_kw"], y=df_sweep["r_dam_eur"] + df_sweep["r_idm_eur"],
                name="Spotmarkt (DAM + IDM)", marker_color="#0284c7",
            ))
            fig_sweep.add_trace(go.Bar(
                x=df_sweep["p_ps_start_kw"], y=df_sweep["r_ps_eur"],
                name="Peak-Shaving", marker_color="#059669",
            ))
            fig_sweep.add_trace(go.Bar(
                x=df_sweep["p_ps_start_kw"], y=df_sweep["r_eigenversorgung_netto_eur"],
                name="Eigenversorgung", marker_color="#7c3aed",
            ))
            fig_sweep.add_trace(go.Scatter(
                x=df_sweep["p_ps_start_kw"], y=df_sweep["r_ges_eur"],
                mode="lines+markers", name="Brutto-Erlös", line=dict(color="#ea580c", width=2.4),
            ))
            fig_sweep.update_layout(
                barmode="relative", height=300,
                margin=dict(l=55, r=35, t=35, b=35),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
                xaxis=dict(title="Startschwelle (kW)", type="category"),
                yaxis=dict(title="Ø Erlös (€/Jahr)"),
            )
            st.plotly_chart(fig_sweep, use_container_width=True)

            df_sweep_disp = df_sweep[
                [
                    "p_ps_start_kw", "p_ps_max_neu_kw", "peak_reduktion_kw",
                    "r_dam_eur", "r_idm_eur", "r_ps_eur", "r_eigenversorgung_netto_eur",
                    "r_ges_eur", "bess_netto_cf_eur", "npv_eur", "vollzyklen",
                ]
            ].rename(columns={
                "p_ps_start_kw": "Startschwelle (kW)",
                "p_ps_max_neu_kw": "Ø Spitze mit BESS (kW)",
                "peak_reduktion_kw": "Ø Peak-Reduktion (kW)",
                "r_dam_eur": "Day-Ahead (€/a)",
                "r_idm_eur": "Intraday (€/a)",
                "r_ps_eur": "Peak-Shaving (€/a)",
                "r_eigenversorgung_netto_eur": "Eigenversorgung (€/a)",
                "r_ges_eur": "Brutto-Erlös (€/a)",
                "bess_netto_cf_eur": "Netto-Cashflow (€/a)",
                "npv_eur": f"NPV {lifetime_years} J. (€)",
                "vollzyklen": "Vollzyklen (/a)",
            })
            st.dataframe(
                df_sweep_disp, use_container_width=True, hide_index=True,
                column_config={
                    "Startschwelle (kW)": st.column_config.NumberColumn(format="%.0f kW"),
                    "Ø Spitze mit BESS (kW)": st.column_config.NumberColumn(format="%.1f kW"),
                    "Ø Peak-Reduktion (kW)": st.column_config.NumberColumn(format="%.1f kW"),
                    "Day-Ahead (€/a)": st.column_config.NumberColumn(format="%.0f €"),
                    "Intraday (€/a)": st.column_config.NumberColumn(format="%.0f €"),
                    "Peak-Shaving (€/a)": st.column_config.NumberColumn(format="%.0f €"),
                    "Eigenversorgung (€/a)": st.column_config.NumberColumn(format="%.0f €"),
                    "Brutto-Erlös (€/a)": st.column_config.NumberColumn(format="%.0f €"),
                    "Netto-Cashflow (€/a)": st.column_config.NumberColumn(format="%.0f €"),
                    f"NPV {lifetime_years} J. (€)": st.column_config.NumberColumn(format="%.0f €"),
                    "Vollzyklen (/a)": st.column_config.NumberColumn(format="%.1f"),
                },
            )

        with st.expander("Fixe Modell- & Abgabenparameter", expanded=False):
            df_fix = pd.DataFrame([
                {"Parameter": "Wirkleistungsfaktor cos(φ)", "Wert": f"{cfg.cos_phi:.2f}"},
                {"Parameter": "Start- / End-SoC", "Wert": f"{cfg.soc_init * 100:.0f} %"},
                {"Parameter": "Sicherheitsfaktor PS-Reserve", "Wert": f"{cfg.k_ps:.2f}"},
                {"Parameter": "Rollierender IDM-Horizont", "Wert": f"{cfg.idm_horizon_steps * 0.25:.1f} h ({cfg.idm_horizon_steps} Schritte)"},
                {"Parameter": "Bid-Ask-Puffer C_BA", "Wert": f"{prices.c_ba_eur_mwh:.2f} €/MWh"},
                {"Parameter": "MILP-Filter Verschleiß C_r", "Wert": f"{prices.c_r_eur_mwh:.1f} €/MWh (nicht im Cashflow)"},
                {"Parameter": "Stromsteuer", "Wert": f"{prices.c_stromsteuer_ct_kwh:.3f} ct/kWh"},
                {"Parameter": "Bes. Netznutzung (≤ / > 1 GWh)", "Wert": f"{prices.c_bes_netz_a_ct_kwh:.3f} / {prices.c_bes_netz_b_ct_kwh:.3f} ct/kWh"},
                {"Parameter": "Offshore / KWKG / Konzession", "Wert": f"{prices.c_offshore_ct_kwh:.3f} / {prices.c_kwkg_ct_kwh:.3f} / {prices.c_konzession_ct_kwh:.3f} ct/kWh"},
            ])
            st.dataframe(df_fix, use_container_width=True, hide_index=True)

        # ZEITREIHENANALYSE
        st.divider()
        st.subheader("Zeitreihenanalyse")

        ctrl1, ctrl2, ctrl3 = st.columns([1.6, 0.7, 1.2])
        with ctrl1:
            horizon = st.radio("Zeitraum", options=["Täglich", "Wöchentlich", "Monatlich", "Jährlich"], index=0, horizontal=True)
        with ctrl2:
            selected_year = st.selectbox("Jahr", options=years_loaded, index=len(years_loaded) - 1)

        df_year = df_res_all[df_res_all.index.year == selected_year]
        naive_idx = _to_naive_index(df_year.index)

        if horizon == "Täglich":
            min_day, max_day = naive_idx.min().date(), naive_idx.max().date()
            with ctrl3:
                selected_day = st.date_input(
                    "Tag", value=min_day, min_value=min_day, max_value=max_day,
                    format="DD.MM.YYYY", key=f"day_pick_{selected_year}",
                )
            df_plot = df_year[naive_idx.date == selected_day]
            period_title = selected_day.strftime("%d.%m.%Y")
        elif horizon == "Wöchentlich":
            week_starts = naive_idx.normalize() - pd.to_timedelta(naive_idx.weekday, unit="D")
            unique_weeks = sorted(week_starts.unique())
            week_labels = {
                ws: f"KW {int(naive_idx[week_starts == ws][0].isocalendar()[1]):02d} "
                    f"({naive_idx[week_starts == ws].min().strftime('%d.%m.')} – {naive_idx[week_starts == ws].max().strftime('%d.%m.')})"
                for ws in unique_weeks
            }
            with ctrl3:
                selected_week = st.selectbox("Woche", options=unique_weeks, format_func=lambda w: week_labels[w])
            df_plot = df_year[week_starts == selected_week]
            period_title = f"{week_labels[selected_week]} {selected_year}"
        elif horizon == "Monatlich":
            months_de = {
                1: "Januar", 2: "Februar", 3: "März", 4: "April",
                5: "Mai", 6: "Juni", 7: "Juli", 8: "August",
                9: "September", 10: "Oktober", 11: "November", 12: "Dezember",
            }
            with ctrl3:
                selected_month = st.selectbox("Monat", options=list(months_de.keys()), format_func=lambda m: months_de[m])
            df_plot = df_year[df_year.index.month == selected_month]
            period_title = f"{months_de[selected_month]} {selected_year}"
        else:
            df_plot = df_year
            period_title = f"Jahr {selected_year}"

        if df_plot.empty:
            st.warning("Keine Daten für den gewählten Zeitraum.")
        else:
            trace_cls = go.Scattergl if horizon == "Jährlich" else go.Scatter
            x_range = [df_plot.index.min(), df_plot.index.max()]

            g1, s1 = st.columns([3.2, 1.8], vertical_alignment="center")
            with g1:
                fig_load = go.Figure()
                fig_load.add_trace(trace_cls(
                    x=df_plot.index, y=df_plot["p_last_lp_kw"], mode="lines",
                    name="EV-Last", line=dict(color="#94a3b8", width=1.4),
                    hovertemplate="EV-Last: %{y:.1f} kW<extra></extra>",
                ))
                fig_load.add_trace(trace_cls(
                    x=df_plot.index, y=df_plot["p_ref_kw"], mode="lines",
                    name="Quartalsprofil", line=dict(color="#7c3aed", width=1.2, dash="dot"),
                    hovertemplate="Quartalsprofil: %{y:.1f} kW<extra></extra>",
                ))
                fig_load.add_trace(trace_cls(
                    x=df_plot.index, y=df_plot["p_netz_kw"], mode="lines",
                    name="Netzlast NAP", line=dict(color="#059669", width=1.7),
                    hovertemplate="Netzlast: %{y:.1f} kW<extra></extra>",
                ))
                fig_load.add_trace(trace_cls(
                    x=df_plot.index, y=df_plot["p_ps_max_verlauf_kw"], mode="lines",
                    name="Laufende PS-Spitze", line=dict(color="#dc2626", width=1.4, dash="dash"),
                    hovertemplate="PS-Spitze: %{y:.1f} kW<extra></extra>",
                ))
                _style_timeseries_fig(fig_load, f"Lastgang & Netzfluss ({period_title})", "Leistung (kW)", x_range=x_range)
                st.plotly_chart(fig_load, use_container_width=True)
            with s1:
                ca, cb = st.columns(2)
                with ca:
                    with st.container(border=True):
                        st.metric("Max. EV-Last", f"{df_plot['p_last_lp_kw'].max():.1f} kW")
                        st.caption(f"Startschwelle: {selected_p_start:.0f} kW")
                with cb:
                    with st.container(border=True):
                        st.metric("Max. Netzbezug", f"{df_plot['p_netz_kw'].max():.1f} kW")
                        st.caption(f"NAP-Limit: {cfg.p_nap_max_kw:.0f} kW")

            g2, s2 = st.columns([3.2, 1.8], vertical_alignment="center")
            with g2:
                fig_price = go.Figure()
                fig_price.add_trace(trace_cls(
                    x=df_plot.index, y=df_plot["dam_eur_mwh"], mode="lines",
                    name="Day-Ahead", line=dict(color="#ea580c", width=1.5),
                    hovertemplate="DAM: %{y:.1f} €/MWh<extra></extra>",
                ))
                fig_price.add_trace(trace_cls(
                    x=df_plot.index, y=df_plot["idm_eur_mwh"], mode="lines",
                    name="Intraday", line=dict(color="#7c3aed", width=1.3),
                    hovertemplate="IDM: %{y:.1f} €/MWh<extra></extra>",
                ))
                _style_timeseries_fig(fig_price, f"Börsenpreise ({period_title})", "Preis (€/MWh)", x_range=x_range)
                st.plotly_chart(fig_price, use_container_width=True)
            with s2:
                ca, cb = st.columns(2)
                with ca:
                    with st.container(border=True):
                        st.metric("Min / Max DAM", f"{df_plot['dam_eur_mwh'].min():.0f} / {df_plot['dam_eur_mwh'].max():.0f} €/MWh")
                        st.caption(f"Ø DAM: {df_plot['dam_eur_mwh'].mean():.1f} €/MWh")
                with cb:
                    with st.container(border=True):
                        st.metric("Min / Max IDM", f"{df_plot['idm_eur_mwh'].min():.0f} / {df_plot['idm_eur_mwh'].max():.0f} €/MWh")
                        st.caption(f"Ø IDM: {df_plot['idm_eur_mwh'].mean():.1f} €/MWh")

            soc_res_pct = (cfg.soc_min + df_plot["soc_res"]) * 100.0
            g3, s3 = st.columns([3.2, 1.8], vertical_alignment="center")
            with g3:
                fig_soc = go.Figure()
                fig_soc.add_trace(trace_cls(
                    x=df_plot.index, y=df_plot["soc"] * 100.0, mode="lines",
                    name="SoC", fill="tozeroy", line=dict(color="#2563eb", width=1.6),
                    hovertemplate="SoC: %{y:.1f} %<extra></extra>",
                ))
                fig_soc.add_trace(trace_cls(
                    x=df_plot.index, y=soc_res_pct, mode="lines",
                    name="PS-Reserve", line=dict(color="#dc2626", width=1.6, dash="dash"),
                    hovertemplate="PS-Reserve: %{y:.1f} %<extra></extra>",
                ))
                fig_soc.add_trace(trace_cls(
                    x=df_plot.index, y=df_plot["p_b_laden_kw"], mode="lines",
                    name="Laden", yaxis="y2", line=dict(color="#16a34a", width=1.4),
                    hovertemplate="Laden: +%{y:.1f} kW<extra></extra>",
                ))
                fig_soc.add_trace(trace_cls(
                    x=df_plot.index, y=-df_plot["p_b_entladen_netz_kw"], mode="lines",
                    name="Entladen Netz", yaxis="y2", line=dict(color="#ea580c", width=1.4),
                    hovertemplate="Entladen Netz: %{y:.1f} kW<extra></extra>",
                ))
                fig_soc.add_trace(trace_cls(
                    x=df_plot.index, y=-df_plot["p_b_entladen_lp_kw"], mode="lines",
                    name="Entladen Ladepark", yaxis="y2", line=dict(color="#7c3aed", width=1.5),
                    hovertemplate="Entladen LP: %{y:.1f} kW<extra></extra>",
                ))
                _style_timeseries_fig(fig_soc, f"Ladezustand & Speicherleistung ({period_title})", "SoC (%)", x_range=x_range, y_range=[0, 105])
                fig_soc.update_layout(
                    yaxis2=dict(
                        title=dict(text="Leistung (kW)", standoff=10),
                        overlaying="y", side="right", showgrid=False, automargin=False,
                        zeroline=True, zerolinecolor="#cbd5e1", zerolinewidth=1,
                    )
                )
                st.plotly_chart(fig_soc, use_container_width=True)
            with s3:
                ca, cb = st.columns(2)
                with ca:
                    with st.container(border=True):
                        st.metric("Min / Max SoC", f"{df_plot['soc'].min() * 100:.1f} / {df_plot['soc'].max() * 100:.1f} %")
                        st.caption(f"Max. Reserve: {soc_res_pct.max():.1f} %")
                with cb:
                    with st.container(border=True):
                        st.metric("Entl. Netz / LP", f"{df_plot['p_b_entladen_netz_kw'].max():.0f} / {df_plot['p_b_entladen_lp_kw'].max():.0f} kW")
                        st.caption(f"Max. Laden: {df_plot['p_b_laden_kw'].max():.0f} kW")

    # ==========================================================================
    # TAB 2: VALIDIERUNG & VERIFIZIERUNG
    # ==========================================================================
    with tab_val:
        render_validation_tab(
            df_res_all=df_res_all,
            years_loaded=years_loaded,
            cfg=cfg,
            prices=prices,
            selected_p_start=selected_p_start,
            load_label=st.session_state.load_label,
        )

    # ==========================================================================
    # TAB 3: VERGLEICH BETRIEBSWEISEN (5 MODI, MANUELLER START)
    # ==========================================================================
    with tab_modes:
        render_mode_comparison_tab(
            df_all=get_all_years_data(st.session_state.load_label),
            years_loaded=years_loaded,
            load_label=st.session_state.load_label,
            cfg=cfg,
            prices=prices,
            selected_p_start=selected_p_start,
        )

    # ==========================================================================
    # TAB 4: KONFIGURATIONSVERGLEICH (BIS ZU 5 AUSWAHLEN -> MULTI-USE)
    # ==========================================================================
    with tab_cfgs:
        render_config_comparison_tab(
            df_all=get_all_years_data(st.session_state.load_label),
            years_loaded=years_loaded,
            load_label=st.session_state.load_label,
            cfg=cfg,
            prices=prices,
            selected_p_start=selected_p_start,
        )


# ==============================================================================
# 3. ROUTING
# ==============================================================================
required_calc_keys = ("cfg", "prices", "sweep_values", "years_loaded", "load_label")
required_dash_keys = ("sweep_summary_df", "yearly_all_df", "zeitreihen_dict", "cfg", "prices", "load_label")

if st.session_state.page == "calculating" and not all(k in st.session_state for k in required_calc_keys):
    st.session_state.page = "input"
elif st.session_state.page == "dashboard" and not all(k in st.session_state for k in required_dash_keys):
    st.session_state.page = "input"

if st.session_state.page == "input":
    render_input_page()
elif st.session_state.page == "calculating":
    render_calculating_page()
else:
    render_dashboard_page()
