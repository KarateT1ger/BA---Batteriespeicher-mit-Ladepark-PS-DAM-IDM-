import numpy as np
import pandas as pd

WEEKDAY_ORDER_DE = ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag"]


def calculate_kpis(
    results: pd.DataFrame,
    battery_params: dict,
    capex_eur: float = None,
    opex_fix_eur_year: float = 0.0,
    dv_fee_pct: float = 0.0,
    regulatory_deduction_pct: float = 0.0,
    lifetime_years: int = 15
) -> dict:
    """
    Berechnet jährliche und aggregierte Wirtschaftlichkeits-KPIs inkl.
    Peak-Shaving (auf Basis EV-Letztverbrauch), pauschaler Abzugsquote auf Arbitrage,
    Direktvermarktungskosten, OPEX und Gesamtgewinn über die Betriebsdauer.
    """
    dt = 0.25
    cap_kwh = float(battery_params["capacity_kwh"])
    peak_price = float(battery_params["peak_price_eur_kw"])
    grid_limit_kw = float(battery_params.get("grid_connection_kw", 1520.0))

    lv_col = "p_grid_lv_kw" if "p_grid_lv_kw" in results.columns else "p_grid_kw"

    yearly_rows = []
    for year, df_y in results.groupby(results.index.year):
        peak_ohne_kw = float(df_y["p_load_kw"].max())
        peak_mit_lv_kw = float(df_y[lv_col].max())
        peak_saved_kw = peak_ohne_kw - peak_mit_lv_kw
        peak_savings_eur = peak_saved_kw * peak_price

        # Brutto-Spotmarkterlös aus Speicherbetrieb
        arbitrage_brutto_eur = float(
            ((df_y["p_discharge_kw"] - df_y["p_charge_kw"]) * dt * df_y["price_eur_kwh"]).sum()
        )

        # Pauschaler prozentualer Abzug (Mischbetrieb / Abgaben / Abgrenzung)
        reg_deduction_eur = max(0.0, arbitrage_brutto_eur) * (regulatory_deduction_pct / 100.0)
        arbitrage_netto_reg_eur = arbitrage_brutto_eur - reg_deduction_eur

        # Brutto-Ersparnis nach pauschaler Abzugsquote
        brutto_savings_eur = peak_savings_eur + arbitrage_netto_reg_eur

        # Laufende Kosten: fixe OPEX + prozentuale Direktvermarktung
        dv_cost_eur = max(0.0, arbitrage_netto_reg_eur) * (dv_fee_pct / 100.0)
        opex_total_eur = opex_fix_eur_year + dv_cost_eur

        net_cashflow_eur = brutto_savings_eur - opex_total_eur

        discharged_kwh = float((df_y["p_discharge_kw"] * dt).sum())
        full_cycles = discharged_kwh / cap_kwh if cap_kwh > 0 else 0.0
        max_trafo_kw = float(df_y["p_grid_kw"].abs().max())

        yearly_rows.append({
            "Jahr": int(year),
            "Peak_ohne_kW": round(peak_ohne_kw, 1),
            "Peak_mit_kW": round(peak_mit_lv_kw, 1),
            "Peak_gespart_kW": round(peak_saved_kw, 1),
            "Peak_Ersparnis_EUR": round(peak_savings_eur, 2),
            "Arbitrage_Brutto_EUR": round(arbitrage_brutto_eur, 2),
            "Reg_Abzug_EUR": round(reg_deduction_eur, 2),
            "Arbitrage_Netto_EUR": round(arbitrage_netto_reg_eur, 2),
            "DV_Kosten_EUR": round(dv_cost_eur, 2),
            "OPEX_Gesamt_EUR": round(opex_total_eur, 2),
            "Netto_Cashflow_EUR": round(net_cashflow_eur, 2),
            "Max_Trafo_kW": round(max_trafo_kw, 1),
            "Vollzyklen": round(full_cycles, 1)
        })

    yearly_df = pd.DataFrame(yearly_rows).set_index("Jahr")

    avg_peak = float(yearly_df["Peak_Ersparnis_EUR"].mean())
    avg_arb_brutto = float(yearly_df["Arbitrage_Brutto_EUR"].mean())
    avg_reg_abzug = float(yearly_df["Reg_Abzug_EUR"].mean())
    avg_arb_netto = float(yearly_df["Arbitrage_Netto_EUR"].mean())
    avg_dv = float(yearly_df["DV_Kosten_EUR"].mean())
    avg_opex = float(yearly_df["OPEX_Gesamt_EUR"].mean())
    avg_netto = float(yearly_df["Netto_Cashflow_EUR"].mean())
    avg_brutto = avg_peak + avg_arb_netto
    max_trafo_all = float(yearly_df["Max_Trafo_kW"].max())
    capex_val = float(capex_eur) if capex_eur is not None else 0.0

    summary = {
        "capex_gesamt_eur": round(capex_val, 2),
        "betriebsdauer_jahre": int(lifetime_years),
        "gesamt_peak_ersparnis_eur": round(float(yearly_df["Peak_Ersparnis_EUR"].sum()), 2),
        "gesamt_arbitrage_eur": round(float(yearly_df["Arbitrage_Netto_EUR"].sum()), 2),
        "durchschnitt_peak_pro_jahr_eur": round(avg_peak, 2),
        "durchschnitt_arbitrage_brutto_pro_jahr_eur": round(avg_arb_brutto, 2),
        "durchschnitt_reg_abzug_pro_jahr_eur": round(avg_reg_abzug, 2),
        "durchschnitt_arbitrage_pro_jahr_eur": round(avg_arb_netto, 2),
        "durchschnitt_brutto_ersparnis_pro_jahr_eur": round(avg_brutto, 2),
        "durchschnitt_dv_kosten_pro_jahr_eur": round(avg_dv, 2),
        "durchschnitt_opex_pro_jahr_eur": round(avg_opex, 2),
        "durchschnitt_netto_cashflow_pro_jahr_eur": round(avg_netto, 2),
        "durchschnitt_vollzyklen_pro_jahr": round(float(yearly_df["Vollzyklen"].mean()), 1),
        "max_trafo_kw": round(max_trafo_all, 1),
        "max_trafo_auslastung_pct": round((max_trafo_all / grid_limit_kw) * 100.0, 1) if grid_limit_kw > 0 else 0.0,
        "amortisation_jahre": (
            round(capex_val / avg_netto, 1)
            if capex_val > 0 and avg_netto > 0
            else None
        ),
        "gesamtgewinn_laufzeit_eur": round((avg_netto * lifetime_years) - capex_val, 2)
    }

    return {"yearly": yearly_df, "summary": summary}


def calculate_peak_shaving_metrics(df_year: pd.DataFrame, battery_params: dict) -> dict:
    """
    Berechnet detaillierte Kennzahlen zur Überprüfung des Peak-Shavings
    (bezogen auf den EV-Letztverbrauchs-Netzbezug) inkl. Trafo-Auslastung.
    """
    dt = 0.25
    cap_kwh = float(battery_params["capacity_kwh"])
    max_power = float(battery_params["max_power_kw"])
    peak_price = float(battery_params["peak_price_eur_kw"])
    threshold_kw = float(battery_params.get("peak_shaving_threshold_kw", max_power))
    grid_limit_kw = float(battery_params.get("grid_connection_kw", 1520.0))
    tol = 0.1

    lv_col = "p_grid_lv_kw" if "p_grid_lv_kw" in df_year.columns else "p_grid_kw"

    p_load = df_year["p_load_kw"]
    p_grid_lv = df_year[lv_col]
    p_grid_phys = df_year["p_grid_kw"]
    soc_pct = (df_year["soc_kwh"] / cap_kwh) * 100.0

    peak_ohne_kw = float(p_load.max())
    peak_mit_kw = float(p_grid_lv.max())
    peak_reduction_kw = peak_ohne_kw - peak_mit_kw
    peak_reduction_pct = (peak_reduction_kw / peak_ohne_kw * 100.0) if peak_ohne_kw > 0 else 0.0
    peak_savings_eur = peak_reduction_kw * peak_price

    breach_mask = p_grid_lv > (threshold_kw + tol)
    breach_steps = int(breach_mask.sum())
    max_breach_kw = max(0.0, peak_mit_kw - threshold_kw)

    needed_shave = (p_load - threshold_kw).clip(lower=0.0)
    power_limited_breaches = int((breach_mask & (needed_shave > max_power + tol)).sum())
    energy_limited_breaches = int((breach_mask & (needed_shave <= max_power + tol)).sum())

    above_thresh_mask = p_load > (threshold_kw + tol)
    ps_steps = int(above_thresh_mask.sum())
    ps_hours = ps_steps * dt
    ps_events = int((above_thresh_mask & ~above_thresh_mask.shift(1, fill_value=False)).sum())

    if "p_discharge_ps_kw" in df_year.columns:
        ps_discharge_kw = df_year["p_discharge_ps_kw"]
    else:
        ps_discharge_kw = pd.concat([df_year["p_discharge_kw"], needed_shave], axis=1).min(axis=1)

    ps_energy_kwh = float((ps_discharge_kw * dt).sum())
    max_ps_discharge_kw = float(ps_discharge_kw.max())
    min_soc_during_ps_pct = float(soc_pct[above_thresh_mask].min()) if ps_steps > 0 else None

    # Benutzungsstunden (EV-Letztverbrauch)
    energy_load_kwh = float((p_load.clip(lower=0.0) * dt).sum())
    energy_grid_lv_kwh = float((p_grid_lv.clip(lower=0.0) * dt).sum())
    benutzungsstunden_ohne = (energy_load_kwh / peak_ohne_kw) if peak_ohne_kw > 0 else 0.0
    benutzungsstunden_mit = (energy_grid_lv_kwh / peak_mit_kw) if peak_mit_kw > 0 else 0.0

    # Physikalische Trafo-Auslastung (inkl. Arbitrage)
    max_trafo_kw = float(p_grid_phys.abs().max())
    trafo_utilization_pct = (max_trafo_kw / grid_limit_kw * 100.0) if grid_limit_kw > 0 else 0.0

    # Top-10 höchste EV-Netzbezugsspitzen
    df_ranked = df_year.assign(
        Gekappt_kW=(p_load - p_grid_lv).clip(lower=0.0),
        SoC_pct=soc_pct,
        LV_kW=p_grid_lv
    ).sort_values(by=["LV_kW", "p_load_kw"], ascending=False).head(10)

    top_rows = []
    for ts, row in df_ranked.iterrows():
        status = "Schwelle gerissen" if row["LV_kW"] > threshold_kw + tol else "Gehalten"
        top_rows.append({
            "Zeitpunkt": ts.strftime("%d.%m.%Y %H:%M"),
            "KW": f"KW {int(ts.isocalendar()[1]):02d}",
            "Last ohne BESS (kW)": round(float(row["p_load_kw"]), 1),
            "EV-Netzbezug (kW)": round(float(row["LV_kW"]), 1),
            "Gekappt (kW)": round(float(row["Gekappt_kW"]), 1),
            "SoC (%)": round(float(row["SoC_pct"]), 1),
            "Status": status
        })
    top_events_df = pd.DataFrame(top_rows)

    # Gezoomte Jahresdauerlinie (Top 100 Stunden)
    top_n = min(400, len(df_year))
    duration_df = pd.DataFrame({
        "Stunden": [i * dt for i in range(1, top_n + 1)],
        "Ohne_Speicher_kW": p_load.sort_values(ascending=False).iloc[:top_n].to_numpy(),
        "Mit_Speicher_kW": p_grid_lv.sort_values(ascending=False).iloc[:top_n].to_numpy(),
    })

    return {
        "threshold_kw": round(threshold_kw, 1),
        "peak_ohne_kw": round(peak_ohne_kw, 1),
        "peak_mit_kw": round(peak_mit_kw, 1),
        "peak_reduction_kw": round(peak_reduction_kw, 1),
        "peak_reduction_pct": round(peak_reduction_pct, 1),
        "peak_savings_eur": round(peak_savings_eur, 2),
        "breach_steps": breach_steps,
        "max_breach_kw": round(max_breach_kw, 1),
        "power_limited_breaches": power_limited_breaches,
        "energy_limited_breaches": energy_limited_breaches,
        "ps_steps": ps_steps,
        "ps_hours": round(ps_hours, 2),
        "ps_events": ps_events,
        "ps_energy_kwh": round(ps_energy_kwh, 1),
        "max_ps_discharge_kw": round(max_ps_discharge_kw, 1),
        "min_soc_during_ps_pct": round(min_soc_during_ps_pct, 1) if min_soc_during_ps_pct is not None else None,
        "benutzungsstunden_ohne": round(benutzungsstunden_ohne, 0),
        "benutzungsstunden_mit": round(benutzungsstunden_mit, 0),
        "max_trafo_kw": round(max_trafo_kw, 1),
        "trafo_utilization_pct": round(trafo_utilization_pct, 1),
        "top_events_df": top_events_df,
        "duration_df": duration_df
    }


def analyze_load_peak_times(df: pd.DataFrame, threshold_kw: float) -> dict:
    """
    Analysiert den Lastgang nach Uhrzeit und Wochentag:
    Wann treten Leistungsspitzen auf, wie hoch sind sie und wie unterscheiden
    sich Werktag, Wochenende und einzelne Wochentage?
    """
    tmp = pd.DataFrame({
        "p_load_kw": df["p_load_kw"].to_numpy(dtype=float),
        "hour": df.index.hour,
        "dow": df.index.dayofweek,
        "is_weekend": df.index.dayofweek >= 5,
        "above_thresh": (df["p_load_kw"].to_numpy(dtype=float) > threshold_kw).astype(float)
    })

    def _agg_by_hour(sub: pd.DataFrame) -> pd.DataFrame:
        grp = sub.groupby("hour")
        out = pd.DataFrame({
            "Stunde": range(24),
            "Max_kW": grp["p_load_kw"].max().reindex(range(24), fill_value=0.0).to_numpy(),
            "P95_kW": grp["p_load_kw"].quantile(0.95).reindex(range(24), fill_value=0.0).to_numpy(),
            "Mittel_kW": grp["p_load_kw"].mean().reindex(range(24), fill_value=0.0).to_numpy(),
            "Ueber_Schwelle_Pct": (grp["above_thresh"].mean().reindex(range(24), fill_value=0.0).to_numpy() * 100.0)
        })
        return out

    hourly_all = _agg_by_hour(tmp)
    hourly_weekday = _agg_by_hour(tmp[~tmp["is_weekend"]])
    hourly_weekend = _agg_by_hour(tmp[tmp["is_weekend"]])
    hourly_by_day = {
        WEEKDAY_ORDER_DE[d]: _agg_by_hour(tmp[tmp["dow"] == d])
        for d in range(7)
    }

    # Heatmap-Matrizen: Wochentag (Zeilen) x Stunde 0..23 (Spalten)
    heat_max = (
        tmp.pivot_table(index="dow", columns="hour", values="p_load_kw", aggfunc="max")
        .reindex(index=range(7), columns=range(24), fill_value=0.0)
    )
    heat_max.index = WEEKDAY_ORDER_DE

    heat_freq = (
        tmp.pivot_table(index="dow", columns="hour", values="above_thresh", aggfunc="mean")
        .reindex(index=range(7), columns=range(24), fill_value=0.0)
        * 100.0
    )
    heat_freq.index = WEEKDAY_ORDER_DE

    # Kompakte Tabelle der kritischsten Spitzen-Stunden
    peak_hours_df = hourly_all.copy()
    peak_hours_df["Uhrzeit"] = peak_hours_df["Stunde"].apply(lambda h: f"{h:02d}:00–{h:02d}:59")
    peak_hours_df["Werktag Max (kW)"] = np.round(hourly_weekday["Max_kW"].to_numpy(), 1)
    peak_hours_df["Wochenende Max (kW)"] = np.round(hourly_weekend["Max_kW"].to_numpy(), 1)
    peak_hours_df["Gesamt Max (kW)"] = np.round(peak_hours_df["Max_kW"], 1)
    peak_hours_df["95%-Perzentil (kW)"] = np.round(peak_hours_df["P95_kW"], 1)
    peak_hours_df["Anteil > Schwelle (%)"] = np.round(peak_hours_df["Ueber_Schwelle_Pct"], 1)

    top_hours_table = (
        peak_hours_df[
            ["Uhrzeit", "Gesamt Max (kW)", "Werktag Max (kW)", "Wochenende Max (kW)", "95%-Perzentil (kW)", "Anteil > Schwelle (%)"]
        ]
        .sort_values(by=["Gesamt Max (kW)", "Anteil > Schwelle (%)"], ascending=False)
        .head(8)
        .reset_index(drop=True)
    )

    return {
        "hourly_all": hourly_all,
        "hourly_weekday": hourly_weekday,
        "hourly_weekend": hourly_weekend,
        "hourly_by_day": hourly_by_day,
        "heatmap_max_df": heat_max,
        "heatmap_freq_df": heat_freq,
        "top_hours_table": top_hours_table
    }
