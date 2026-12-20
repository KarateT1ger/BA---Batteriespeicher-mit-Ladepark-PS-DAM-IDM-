from typing import Dict, Any, Tuple, Optional
import numpy as np
import pandas as pd


def validate_4path_simulation(
    res_df: pd.DataFrame,
    battery_params: dict,
    sim_info: Optional[dict] = None,
    max_cycles_per_year: float = 550.0,
    tol: float = 1e-2,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Validiert die 2-Stufen-Simulation (DA + ID + Peak Shaving + Terminvertrag)
    auf Physik, 20-%/min-Rampe, MiSpeL-Peak-Shaving, 4-Pfad-Bilanzen und Marktlogik.
    """
    dt = 0.25
    cap_kwh = float(battery_params["capacity_kwh"])
    p_ch_max = float(battery_params["max_charge_kw"])
    p_dis_max = float(battery_params["max_discharge_kw"])
    p_rate = max(p_ch_max, p_dis_max)
    eta_c = float(battery_params["eta_c"])
    eta_d = float(battery_params["eta_d"])
    soc_min = float(battery_params["soc_min"])
    soc_max = float(battery_params["soc_max"])
    p_nap = float(battery_params["p_nap_kw"])

    p_load = res_df["p_load_kw"].to_numpy(dtype=float)
    p_ch = res_df["p_charge_kw"].to_numpy(dtype=float)
    p_dis = res_df["p_discharge_kw"].to_numpy(dtype=float)
    p_dis_auto = res_df["p_dis_auto_kw"].to_numpy(dtype=float)
    p_dis_grid = res_df["p_dis_grid_kw"].to_numpy(dtype=float)
    p_netz_auto = res_df["p_netz_auto_kw"].to_numpy(dtype=float)
    p_netz_bezug = res_df["p_netz_bezug_kw"].to_numpy(dtype=float)
    p_netz_einsp = res_df["p_netz_einsp_kw"].to_numpy(dtype=float)
    p_netz = res_df["p_netz_kw"].to_numpy(dtype=float)
    p_da = res_df["p_da_plan_kw"].to_numpy(dtype=float)
    delta_p_id = res_df["delta_p_id_kw"].to_numpy(dtype=float)
    soc = res_df["soc_pct"].to_numpy(dtype=float) / 100.0
    price_id = res_df["price_id_eur_kwh"].to_numpy(dtype=float)

    checks = []

    def add_check(kategorie: str, pruefung: str, passed: bool, messwert: str, grenzwert: str):
        checks.append({
            "Kategorie": kategorie,
            "Prüfung": pruefung,
            "Status": "OK" if passed else "FEHLER",
            "Messwert": messwert,
            "Soll / Grenze": grenzwert,
        })

    # 1. Nicht-Negativität
    min_val = float(min(
        p_ch.min(), p_dis.min(), p_dis_auto.min(),
        p_dis_grid.min(), p_netz_auto.min(), p_netz_bezug.min(), p_netz_einsp.min()
    ))
    add_check(
        "Physik", "Nicht-Negativität aller Leistungsflüsse",
        min_val >= -tol,
        f"min = {min_val:.4f} kW", f">= {-tol}"
    )

    # 2. BESS-Leistungsgrenzen
    max_c, max_d = float(p_ch.max()), float(p_dis.max())
    add_check(
        "Physik", "BESS-Leistungsgrenzen (P_Laden*, P_Entladen*)",
        (max_c <= p_ch_max + tol) and (max_d <= p_dis_max + tol),
        f"Laden {max_c:.1f} kW | Entladen {max_d:.1f} kW",
        f"<= {p_ch_max:.0f} / {p_dis_max:.0f} kW"
    )

    # 3. Kein gleichzeitiges Laden & Entladen
    simul = p_ch * p_dis
    n_simul = int(np.sum(simul > tol))
    add_check(
        "Physik", "Kein gleichzeitiges Laden & Entladen",
        n_simul == 0,
        f"{n_simul} Verstöße (max = {simul.max():.3f})",
        "0 Verstöße"
    )

    # 4. SoC-Grenzen
    soc_min_obs, soc_max_obs = float(soc.min()), float(soc.max())
    add_check(
        "Physik", "SoC-Grenzen [SoC_min, SoC_max]",
        (soc_min_obs >= soc_min - 1e-4) and (soc_max_obs <= soc_max + 1e-4),
        f"[{soc_min_obs * 100:.2f} %, {soc_max_obs * 100:.2f} %]",
        f"[{soc_min * 100:.1f} %, {soc_max * 100:.1f} %]"
    )

    # 5. Energieerhaltung
    soc_init = min(max(0.5, soc_min), soc_max)
    soc_prev = np.concatenate([[soc_init], soc[:-1]])
    soc_expected = soc_prev + (p_ch * eta_c - p_dis / eta_d) * (dt / cap_kwh)
    max_soc_err_kwh = float(np.abs(soc - soc_expected).max() * cap_kwh)
    add_check(
        "Physik", "Energieerhaltung (SoC-Dynamik je 15 Min.)",
        max_soc_err_kwh <= tol * 5,
        f"max Abw. = {max_soc_err_kwh:.4f} kWh",
        f"<= {tol * 5:.3f} kWh"
    )

    # 6. Empirischer Roundtrip-Wirkungsgrad
    e_ch_kwh = float(p_ch.sum() * dt)
    e_dis_kwh = float(p_dis.sum() * dt)
    delta_e_soc = (soc[-1] - soc_init) * cap_kwh
    denom = e_ch_kwh - (delta_e_soc / eta_c)
    eta_emp = (e_dis_kwh / denom) * 100.0 if denom > 1.0 else np.nan
    eta_soll = eta_c * eta_d * 100.0
    add_check(
        "Physik", "Empirischer Roundtrip-Wirkungsgrad",
        (not np.isnan(eta_emp)) and (abs(eta_emp - eta_soll) <= 0.5),
        f"{eta_emp:.2f} %" if not np.isnan(eta_emp) else "n/a",
        f"{eta_soll:.2f} % (±0,5 %)"
    )

    # 7. 20 %/min-Rampengrenze (marktseitige Leistung am NAP: P_Laden - P_Entladen,Netz)
    p_bess_grid = p_ch - p_dis_grid
    p_prev = np.concatenate([[0.0], p_bess_grid[:-1]])
    r_cap = (5.0 / 6.0) * p_rate
    ramp_viol = max(
        float((p_bess_grid - (1.0 / 6.0) * p_prev - r_cap).max()),
        float((p_bess_grid - 0.5 * p_prev - r_cap).max()),
        float((-p_bess_grid + (1.0 / 6.0) * p_prev - r_cap).max()),
        float((-p_bess_grid + 0.5 * p_prev - r_cap).max()),
    )
    add_check(
        "Netzbetreiber", "20 %/min-Leistungsrampe am NAP (Trapez-Limit)",
        ramp_viol <= tol,
        f"max Überschreitung = {max(0.0, ramp_viol):.4f} kW",
        f"<= {tol} kW"
    )

    # 8. Physische Netzanschlussgrenze P_NAP*
    max_bezug = float(p_netz_bezug.max())
    max_einsp = float(p_netz_einsp.max())
    add_check(
        "Netzanschluss", "Physische Netzanschlussgrenze P_NAP*",
        (max_bezug <= p_nap + tol) and (max_einsp <= p_nap + tol),
        f"Bezug {max_bezug:.1f} kW | Einsp. {max_einsp:.1f} kW",
        f"<= {p_nap:.0f} kW"
    )

    # 9. 4-Pfad-Knotenbilanzen
    err_load = float(np.abs((p_netz_auto + p_dis_auto) - p_load).max())
    err_dis = float(np.abs((p_dis_auto + p_dis_grid) - p_dis).max())
    err_grid = float(np.abs((p_netz_bezug - p_netz_einsp) - p_netz).max())
    max_bal_err = max(err_load, err_dis, err_grid)
    add_check(
        "4-Pfad-Bilanz", "Knotenbilanzen (EV-Last, Entladung, NAP)",
        max_bal_err <= tol,
        f"max Abw. = {max_bal_err:.4f} kW",
        f"<= {tol} kW"
    )

    # 10. DA + ID-Delta Abrechnungsbilanz
    err_da_id = float(np.abs((p_da + delta_p_id) - p_bess_grid).max())
    add_check(
        "Marktlogik", "Bilanzkonsistenz (P_DA + ΔP_ID = P_BESS,Netz)",
        err_da_id <= tol,
        f"max Abw. = {err_da_id:.4f} kW",
        f"<= {tol} kW"
    )

    # 11. Keine Netzeinspeisung bei Intraday-Preisen <= 0 €
    n_neg_dis = int(np.sum((price_id <= 0.0) & (p_dis_grid > tol)))
    add_check(
        "Marktlogik", "Keine Netzeinspeisung bei ID-Preisen <= 0 €",
        n_neg_dis == 0,
        f"{n_neg_dis} Intervalle",
        "0 Intervalle"
    )

    # 12. MiSpeL-Peak-Shaving-Prüfung (Letztverbrauchspfad P_Netz,Auto)
    peak_ohne = float(p_load.max())
    peak_mit_ev = float(p_netz_auto.max())
    peak_delta = peak_ohne - peak_mit_ev
    add_check(
        "Peak Shaving", "RLM-Spitze Letztverbrauch (MiSpeL: P_Netz,Auto)",
        peak_mit_ev <= peak_ohne + tol,
        f"Ohne: {peak_ohne:.1f} kW | Mit: {peak_mit_ev:.1f} kW (Δ {peak_delta:+.1f} kW)",
        "Mit <= Ohne"
    )

    # 13. Jährliche Vollzyklen
    n_years = max(1, int(res_df.index.year.nunique()))
    fec_per_year = (e_dis_kwh / cap_kwh) / n_years if cap_kwh > 0 else 0.0
    add_check(
        "Ökonomie", "Plausibilität Vollzyklen (Ø pro Jahr)",
        fec_per_year <= max_cycles_per_year,
        f"{fec_per_year:.1f} Vollzyklen/J.",
        f"<= {max_cycles_per_year:.0f} /J."
    )

    kpis = {
        "Gepruefte_Intervalle": len(res_df),
        "Jahre": n_years,
        "Fehler_gesamt": int(sum(1 for c in checks if c["Status"] == "FEHLER")),
        "Max_Last_ohne_BESS_kW": round(peak_ohne, 1),
        "Max_EV_Netzbezug_mit_BESS_kW": round(peak_mit_ev, 1),
        "Peak_Differenz_kW": round(peak_delta, 1),
        "Durchschnitt_Vollzyklen_Jahr": round(fec_per_year, 1),
        "Empirischer_Wirkungsgrad_pct": round(eta_emp, 2) if not np.isnan(eta_emp) else None,
        "DA_LP_Loesungen": sim_info.get("da_lp_solves") if sim_info else None,
        "ID_LP_Loesungen": sim_info.get("id_lp_solves") if sim_info else None,
    }

    return pd.DataFrame(checks), kpis
