import numpy as np
import pandas as pd

from src.optimizer import (
    build_day_ahead_eq_matrix,
    calculate_dynamic_reserve_profile,
    optimize_day_ahead_plan
)
from src.analysis import calculate_kpis


def run_rolling_simulation(
    df: pd.DataFrame,
    battery_params: dict,
    reserve_info: dict = None,
    progress_callback=None
) -> pd.DataFrame:
    """
    Zweistufige Simulation mit tageszeitabhängiger Peak-Shaving-Reserve,
    1.600-kVA-Anschlussgrenze und Trennung zwischen EV-Letztverbrauch und
    netzentgeltbefreiter Zwischenspeicherung.
    """
    dt = 0.25
    cap_kwh = float(battery_params["capacity_kwh"])
    max_power = float(battery_params["max_power_kw"])
    grid_limit_kw = float(battery_params.get("grid_connection_kw", max_power))
    eta = float(battery_params["efficiency"])
    soc_min = cap_kwh * float(battery_params["soc_min_pct"])
    soc_max = cap_kwh * float(battery_params["soc_max_pct"])
    threshold_kw = float(battery_params.get("peak_shaving_threshold_kw", 250.0))

    if reserve_info is None:
        reserve_info = calculate_dynamic_reserve_profile(df, battery_params)

    # NumPy-Arrays für schnelle, DST-sichere Echtzeit-Schleife
    timestamps = df.index
    p_load_arr = df["p_load_kw"].to_numpy(dtype=float)
    price_arr = df["price_eur_kwh"].to_numpy(dtype=float)
    soc_floor_arr = reserve_info["soc_floor_series_kwh"].reindex(df.index).to_numpy(dtype=float)
    n_total = len(df)

    decision_pos = np.flatnonzero((timestamps.hour == 12) & (timestamps.minute == 0))
    total_days = len(decision_pos) - 1
    if total_days <= 0:
        return pd.DataFrame()

    start_pos_0 = int(decision_pos[0])
    end_pos_last = int(decision_pos[-1])
    out_len = end_pos_last - start_pos_0

    out_p_ch_ps = np.zeros(out_len, dtype=float)
    out_p_ch_mkt = np.zeros(out_len, dtype=float)
    out_p_dis_ps = np.zeros(out_len, dtype=float)
    out_p_dis_mkt = np.zeros(out_len, dtype=float)
    out_p_grid_lv = np.zeros(out_len, dtype=float)
    out_p_grid = np.zeros(out_len, dtype=float)
    out_soc = np.zeros(out_len, dtype=float)
    out_ps_active = np.zeros(out_len, dtype=bool)

    # Sparse-Matrizen pro Fensterlänge (typisch 144, bei Zeitumstellung 140/148) cachen
    a_eq_cache = {}

    current_soc_kwh = min(soc_max, max(cap_kwh * 0.5, float(soc_floor_arr[start_pos_0])))
    current_year = int(timestamps[start_pos_0].year)
    current_annual_peak_lv = 0.0

    for i in range(total_days):
        s_pos = int(decision_pos[i])
        next_pos = int(decision_pos[i + 1])

        yr = int(timestamps[s_pos].year)
        if yr != current_year:
            current_year = yr
            current_annual_peak_lv = 0.0

        commit_len = next_pos - s_pos
        win_len = min(n_total - s_pos, max(144, commit_len))
        e_pos = s_pos + win_len

        if win_len not in a_eq_cache:
            a_eq_cache[win_len] = build_day_ahead_eq_matrix(win_len, eta, dt)

        # 1. Day-Ahead-Fahrplan (nur Preise + tageszeitabhängige Reserve, blind für Last)
        p_ch_plan, p_dis_plan = optimize_day_ahead_plan(
            prices=price_arr[s_pos:e_pos],
            battery_params=battery_params,
            current_soc_kwh=current_soc_kwh,
            soc_floor_window=soc_floor_arr[s_pos:e_pos],
            a_eq_csc=a_eq_cache[win_len]
        )

        # 2. Echtzeit-Ausführung für die nächsten 24h (Viertelstunde für Viertelstunde)
        for step_idx in range(commit_len):
            pos = s_pos + step_idx
            out_idx = pos - start_pos_0

            p_load = p_load_arr[pos]
            soc_floor_t = soc_floor_arr[pos]
            ch_plan = float(p_ch_plan[step_idx])
            dis_plan = float(p_dis_plan[step_idx])

            max_ch_soc = max(0.0, (soc_max - current_soc_kwh) / (eta * dt))
            max_dis_soc = max(0.0, (current_soc_kwh - soc_min) * eta / dt)
            grid_headroom_ch = max(0.0, grid_limit_kw - p_load)
            grid_headroom_dis = max(0.0, grid_limit_kw + p_load)

            p_ch_ps = 0.0
            p_ch_mkt = 0.0
            p_dis_ps = 0.0
            p_dis_mkt = 0.0
            ps_active = False

            if p_load > threshold_kw:
                # PRIORITÄT 1: PEAK-SHAVING (EV-Spitze kappen)
                ps_active = True
                needed_dis = p_load - threshold_kw
                p_dis_ps = min(needed_dis, max_power, max_dis_soc, grid_headroom_dis)

                # Freie Markt-Entladung oberhalb der Reserve (falls noch Leistung & SoC frei)
                if dis_plan > 0.0:
                    soc_after_ps = current_soc_kwh - (p_dis_ps / eta) * dt
                    max_dis_mkt = max(0.0, (soc_after_ps - soc_floor_t) * eta / dt)
                    rem_power = max(0.0, max_power - p_dis_ps)
                    rem_grid_dis = max(0.0, grid_headroom_dis - p_dis_ps)
                    p_dis_mkt = min(dis_plan, rem_power, max_dis_mkt, rem_grid_dis)

            elif current_soc_kwh < soc_floor_t - 1e-6:
                # PRIORITÄT 2: EV-RESERVE SOFORT AUFFÜLLEN (streng unterhalb Schwelle)
                ps_active = True
                lv_headroom = max(0.0, threshold_kw - p_load)
                needed_ch_ps = (soc_floor_t - current_soc_kwh) / (eta * dt)
                p_ch_ps = min(needed_ch_ps, max_power, lv_headroom, grid_headroom_ch, max_ch_soc)

                # Zusätzliches Arbitrage-Laden (netzentgeltfrei bis 1.600-kVA-Grenze)
                if ch_plan > 0.0:
                    rem_power = max(0.0, max_power - p_ch_ps)
                    rem_grid_ch = max(0.0, grid_headroom_ch - p_ch_ps)
                    rem_ch_soc = max(0.0, max_ch_soc - p_ch_ps)
                    p_ch_mkt = min(max(0.0, ch_plan - p_ch_ps), rem_power, rem_grid_ch, rem_ch_soc)

            else:
                # PRIORITÄT 3: DAY-AHEAD-HANDEL (streng oberhalb der dynamischen Reserve)
                if ch_plan > 0.0:
                    p_ch_mkt = min(ch_plan, max_power, grid_headroom_ch, max_ch_soc)
                elif dis_plan > 0.0:
                    max_dis_mkt = max(0.0, (current_soc_kwh - soc_floor_t) * eta / dt)
                    p_dis_mkt = min(dis_plan, max_power, max_dis_mkt, grid_headroom_dis)

            p_ch_total = p_ch_ps + p_ch_mkt
            p_dis_total = p_dis_ps + p_dis_mkt

            current_soc_kwh = current_soc_kwh + (p_ch_total * eta - p_dis_total / eta) * dt
            current_soc_kwh = min(max(current_soc_kwh, soc_min), soc_max)

            p_grid_lv = p_load + p_ch_ps - p_dis_ps
            p_grid_phys = p_load + p_ch_total - p_dis_total

            if p_grid_lv > current_annual_peak_lv:
                current_annual_peak_lv = p_grid_lv

            out_p_ch_ps[out_idx] = p_ch_ps
            out_p_ch_mkt[out_idx] = p_ch_mkt
            out_p_dis_ps[out_idx] = p_dis_ps
            out_p_dis_mkt[out_idx] = p_dis_mkt
            out_p_grid_lv[out_idx] = p_grid_lv
            out_p_grid[out_idx] = p_grid_phys
            out_soc[out_idx] = current_soc_kwh
            out_ps_active[out_idx] = ps_active

        if progress_callback is not None:
            progress_callback(i + 1, total_days, current_year, current_annual_peak_lv)

    idx_out = timestamps[start_pos_0:end_pos_last]
    return pd.DataFrame(
        {
            "price_eur_kwh": price_arr[start_pos_0:end_pos_last],
            "p_load_kw": p_load_arr[start_pos_0:end_pos_last],
            "p_charge_ps_kw": out_p_ch_ps,
            "p_charge_market_kw": out_p_ch_mkt,
            "p_charge_kw": out_p_ch_ps + out_p_ch_mkt,
            "p_discharge_ps_kw": out_p_dis_ps,
            "p_discharge_market_kw": out_p_dis_mkt,
            "p_discharge_kw": out_p_dis_ps + out_p_dis_mkt,
            "p_grid_lv_kw": out_p_grid_lv,
            "p_grid_kw": out_p_grid,
            "soc_kwh": out_soc,
            "soc_floor_kwh": soc_floor_arr[start_pos_0:end_pos_last],
            "peak_shaving_active": out_ps_active
        },
        index=idx_out
    )


def optimize_threshold_strategy(
    df: pd.DataFrame,
    battery_params: dict,
    capex_eur: float,
    opex_fix_eur_year: float,
    dv_fee_pct: float,
    regulatory_deduction_pct: float,
    lifetime_years: int,
    progress_callback=None
) -> dict:
    """
    Ermittelt automatisch die gewinnmaximale Peak-Shaving-Schwelle (2-Stufen-Suche)
    und gibt das optimale Simulationsergebnis samt vollständiger Gewinnkurve zurück.
    """
    df_eval = df.loc["2023":"2025"]
    max_load = float(df_eval["p_load_kw"].max())
    mean_load = float(df_eval["p_load_kw"].mean())
    max_power = float(battery_params["max_power_kw"])

    # Sinnvollen Suchbereich zwischen technischem Minimum und "kein Peak-Shaving" bilden
    high_kw = float(np.ceil(max_load / 10.0) * 10.0)
    low_bound_raw = max(20.0, max_load - max_power, mean_load * 1.05)
    low_kw = float(np.floor(min(low_bound_raw, high_kw - 20.0) / 10.0) * 10.0)
    low_kw = max(20.0, low_kw)

    # Stufe 1: Grobraster (8 Kandidaten)
    coarse_raw = np.linspace(low_kw, high_kw, 8)
    coarse_candidates = sorted({round(float(x) / 5.0) * 5.0 for x in coarse_raw})

    evaluated = {}
    curve_rows = []
    best_netto = -1e18
    best_bundle = None

    def _eval_candidate(thresh_kw: float, step_nr: int, total_est: int):
        nonlocal best_netto, best_bundle
        if thresh_kw in evaluated:
            return

        if progress_callback is not None:
            progress_callback(step_nr, total_est, thresh_kw, best_netto if best_bundle else None)

        cand_params = dict(battery_params)
        cand_params["peak_shaving_threshold_kw"] = float(thresh_kw)

        res_info = calculate_dynamic_reserve_profile(df, cand_params)
        raw_res = run_rolling_simulation(df=df, battery_params=cand_params, reserve_info=res_info)
        res_3y = raw_res.loc["2023":"2025"]

        kpis = calculate_kpis(
            results=res_3y,
            battery_params=cand_params,
            capex_eur=capex_eur,
            opex_fix_eur_year=opex_fix_eur_year,
            dv_fee_pct=dv_fee_pct,
            regulatory_deduction_pct=regulatory_deduction_pct,
            lifetime_years=lifetime_years
        )
        s = kpis["summary"]
        netto = s["durchschnitt_netto_cashflow_pro_jahr_eur"]

        evaluated[thresh_kw] = netto
        curve_rows.append({
            "Schwelle_kW": thresh_kw,
            "Max_EV_Peak_kW": round(float(res_3y["p_grid_lv_kw"].max()), 1),
            "Peak_Ersparnis_EUR": s["durchschnitt_peak_pro_jahr_eur"],
            "Arbitrage_Netto_EUR": s["durchschnitt_arbitrage_pro_jahr_eur"],
            "DV_Kosten_EUR": s["durchschnitt_dv_kosten_pro_jahr_eur"],
            "Netto_Cashflow_EUR": netto,
            "Avg_Reserve_kWh": res_info["avg_reserved_kwh"],
            "Marktanteil_Pct": res_info["avg_market_share_pct"]
        })

        if netto > best_netto:
            best_netto = netto
            best_bundle = {
                "best_threshold_kw": thresh_kw,
                "best_battery_params": cand_params,
                "best_results_df": res_3y,
                "best_kpis": kpis,
                "best_reserve_info": res_info
            }

    total_est = len(coarse_candidates) + 4
    step_counter = 0

    for cand in coarse_candidates:
        step_counter += 1
        _eval_candidate(cand, step_counter, total_est)

    # Stufe 2: Feinraster rund um das beste Grobergebnis
    best_coarse_kw = best_bundle["best_threshold_kw"]
    idx_best = coarse_candidates.index(best_coarse_kw)
    fine_candidates = []

    if idx_best > 0:
        left_kw = coarse_candidates[idx_best - 1]
        fine_candidates.append(round(((left_kw + best_coarse_kw) / 2.0) / 5.0) * 5.0)
        fine_candidates.append(round(((left_kw + 3.0 * best_coarse_kw) / 4.0) / 5.0) * 5.0)
    if idx_best < len(coarse_candidates) - 1:
        right_kw = coarse_candidates[idx_best + 1]
        fine_candidates.append(round(((best_coarse_kw + right_kw) / 2.0) / 5.0) * 5.0)
        fine_candidates.append(round(((3.0 * best_coarse_kw + right_kw) / 4.0) / 5.0) * 5.0)

    fine_unique = [c for c in sorted(set(fine_candidates)) if c not in evaluated]
    total_real = step_counter + len(fine_unique)

    for cand in fine_unique:
        step_counter += 1
        _eval_candidate(cand, step_counter, total_real)

    curve_df = pd.DataFrame(curve_rows).sort_values("Schwelle_kW").reset_index(drop=True)
    best_bundle["optimization_curve_df"] = curve_df
    return best_bundle
