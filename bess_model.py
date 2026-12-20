from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from typing import Any, Callable, Iterable, Literal

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csc_matrix

OperatingMode = Literal["ps_only", "dam_only", "idm_only", "dam_idm", "multi_use"]


# =============================================================================
# 1. KONFIGURATION: BATTERIESPEICHER, NETZANSCHLUSS & STROMPREIS (KAP. 3.2.1 & 4)
# =============================================================================

@dataclass(frozen=True)
class BatteryConfig:
    """Technische Parameter des Batteriespeichers und Netzanschlusspunkts."""
    e_nenn_kwh: float = 2000.0            # Nennkapazität E* [kWh]
    p_b_laden_max_kw: float = 1000.0      # Max. Ladeleistung P*_B,laden [kW]
    p_b_entladen_max_kw: float = 1000.0   # Max. Entladeleistung P*_B,entladen [kW]
    eta_rt: float = 0.88                  # Round-Trip-Wirkungsgrad eta_RT [-]
    soc_min: float = 0.10                 # Minimaler Ladezustand SoC_min [-]
    soc_max: float = 0.90                 # Maximaler Ladezustand SoC_max [-]
    soc_init: float = 0.50                # Start-Ladezustand SoC[t_0] [-]
    soc_end: float = 0.50                 # End-Ladezustand SoC[t_n] [-]
    s_nap_max_kva: float = 1600.0         # Scheinleistung NAP S*_NAP [kVA]
    cos_phi: float = 0.95                 # Fester Wirkleistungsfaktor cos(phi) [-]
    k_ps: float = 1.10                    # Fester Sicherheitsfaktor Peak-Shaving-Reserve [-]
    dt_h: float = 0.25                    # Zeitschrittdauer Delta t [h] (15 min)
    idm_horizon_steps: int = 16           # Rollierender IDM-Horizont (4 h = 16 * 15 min)

    @property
    def eta_laden(self) -> float:
        return float(np.sqrt(self.eta_rt))

    @property
    def eta_entladen(self) -> float:
        return float(np.sqrt(self.eta_rt))

    @property
    def p_nap_max_kw(self) -> float:
        """Maximale Wirkleistung am Netzanschlusspunkt P*_NAP [kW]."""
        return self.s_nap_max_kva * self.cos_phi


@dataclass(frozen=True)
class ElectricityPriceConfig:
    """
    Strompreiszusammensetzung für RLM-Kunden in der Mittelspannung (netto, Kap. 3.2.1)
    sowie interne Optimierungsparameter (Kap. 4).
    """
    # 1. Strombeschaffung, Vertrieb & Handel
    beschaffung_modus_lp: Literal["spot_dam", "spot_idm", "festpreis"] = "festpreis"
    c_beschaffung_fix_ct_kwh: float = 10.0   # Festpreis Beschaffung [ct/kWh]
    c_vertrieb_ct_kwh: float = 0.50          # Strukturierungs- & Vertriebsmarge C_Vertrieb [ct/kWh]
    c_ba_eur_mwh: float = 0.50               # Halber Bid-Ask-Spread / Handelsgebühr C_BA [€/MWh]
    c_r_eur_mwh: float = 15.0                # Kalkulatorische Verschleißkosten C_r [€/MWh] (nur Optimierungsfilter!)

    # 2. Netzentgelte (§ 17 Abs. 2 StromNEV, RLM Mittelspannung)
    c_ap_ct_kwh: float = 2.50                # Arbeitspreis C_AP [ct/kWh]
    c_lp_eur_kw_a: float = 150.0             # Jahresleistungspreis C_LP [€/kW/a]

    # 3. Feste gesetzliche Steuern, Umlagen und Abgaben (netto, Gruppe A' bis 1 GWh/a)
    c_stromsteuer_ct_kwh: float = 2.050      # § 3 StromStG [ct/kWh]
    c_bes_netz_a_ct_kwh: float = 2.027       # Aufschlag bes. Netznutzung <= 1 GWh/a [ct/kWh]
    c_bes_netz_b_ct_kwh: float = 0.050       # Aufschlag bes. Netznutzung > 1 GWh/a [ct/kWh]
    bes_netz_schwelle_kwh: float = 1_000_000.0
    c_offshore_ct_kwh: float = 1.143         # Offshore-Netzumlage (§ 21 EnFG) [ct/kWh]
    c_kwkg_ct_kwh: float = 0.451             # KWKG-Umlage (§ 21 EnFG) [ct/kWh]
    c_konzession_ct_kwh: float = 0.110       # Konzessionsabgabe Sondervertragskunden [ct/kWh]

    # Regulatorik BESS: § 21 EnFG & § 118 Abs. 6 EnWG (Befreiung nur bei Rückspeisung)
    abgaben_auf_speicherverluste_vor_ort: bool = True

    @property
    def c_vertrieb_eur_kwh(self) -> float:
        return self.c_vertrieb_ct_kwh / 100.0

    @property
    def c_ba_eur_kwh(self) -> float:
        return self.c_ba_eur_mwh / 1000.0

    @property
    def c_r_eur_kwh(self) -> float:
        return self.c_r_eur_mwh / 1000.0

    @property
    def c_ap_eur_kwh(self) -> float:
        return self.c_ap_ct_kwh / 100.0

    @property
    def c_su_gruppe_a_eur_kwh(self) -> float:
        """Spezifische Steuern & Umlagen C_S+U in Gruppe A' (<= 1 GWh/a) [€/kWh]."""
        return (
            self.c_stromsteuer_ct_kwh
            + self.c_bes_netz_a_ct_kwh
            + self.c_offshore_ct_kwh
            + self.c_kwkg_ct_kwh
            + self.c_konzession_ct_kwh
        ) / 100.0

    def berechne_su_jahreskosten(self, energie_kwh: float) -> dict[str, float]:
        """Berechnet C_S+U exakt inkl. Staffelgrenze 1 GWh/a beim Aufschlag bes. Netznutzung."""
        e_a = min(energie_kwh, self.bes_netz_schwelle_kwh)
        e_b = max(0.0, energie_kwh - self.bes_netz_schwelle_kwh)

        stromsteuer = energie_kwh * (self.c_stromsteuer_ct_kwh / 100.0)
        bes_netz = (
            e_a * (self.c_bes_netz_a_ct_kwh / 100.0)
            + e_b * (self.c_bes_netz_b_ct_kwh / 100.0)
        )
        offshore = energie_kwh * (self.c_offshore_ct_kwh / 100.0)
        kwkg = energie_kwh * (self.c_kwkg_ct_kwh / 100.0)
        konzession = energie_kwh * (self.c_konzession_ct_kwh / 100.0)
        return {
            "stromsteuer_eur": stromsteuer,
            "bes_netz_eur": bes_netz,
            "offshore_eur": offshore,
            "kwkg_eur": kwkg,
            "konzession_eur": konzession,
            "su_gesamt_eur": stromsteuer + bes_netz + offshore + kwkg + konzession,
        }

    def get_lp_beschaffungspreis_eur_kwh(
        self, dam_eur_kwh: np.ndarray, idm_eur_kwh: np.ndarray
    ) -> np.ndarray:
        """Zeitreihe C_Beschaffung[t] = lambda[t] + C_Vertrieb für den Ladepark [€/kWh]."""
        if self.beschaffung_modus_lp == "spot_dam":
            return dam_eur_kwh + self.c_vertrieb_eur_kwh
        if self.beschaffung_modus_lp == "spot_idm":
            return idm_eur_kwh + self.c_vertrieb_eur_kwh
        return np.full_like(
            dam_eur_kwh,
            (self.c_beschaffung_fix_ct_kwh / 100.0) + self.c_vertrieb_eur_kwh,
            dtype=float,
        )


# =============================================================================
# 2. STUFE 0: QUARTALSWEISES REFERENZPROFIL & ENERGIERESERVE IM SPEICHER (SoC_res[t])
# =============================================================================

def berechne_quartals_referenzprofil(
    index: pd.DatetimeIndex, p_ref_roh_kw: np.ndarray
) -> np.ndarray:
    """Erzeugt P_Ref[q, tau(t)] (Q1-Q4, 96 Viertelstunden) und mappt auf index."""
    df_tmp = pd.DataFrame(
        {
            "p": p_ref_roh_kw,
            "q": index.quarter,
            "tau": index.hour * 4 + index.minute // 15,
        }
    )
    return df_tmp.groupby(["q", "tau"])["p"].transform("mean").to_numpy(dtype=float)

def berechne_quartals_max_huellkurve(
    index: pd.DatetimeIndex, p_ref_roh_kw: np.ndarray
) -> np.ndarray:
    """Erzeugt die konservative Maximal-Hüllkurve P_Ref,max[q, tau(t)] (Q1-Q4, 96 Viertelstunden)."""
    df_tmp = pd.DataFrame(
        {
            "p": p_ref_roh_kw,
            "q": index.quarter,
            "tau": index.hour * 4 + index.minute // 15,
        }
    )
    return df_tmp.groupby(["q", "tau"])["p"].transform("max").to_numpy(dtype=float)


def berechne_soc_reserve(
    index: pd.DatetimeIndex,
    p_ref_roh_kw: np.ndarray,
    p_ps_start_kw: float,
    cfg: BatteryConfig,
) -> np.ndarray:
    """
    Lastprofilgewichtete Peak-Shaving-Reserve SoC_res[t]:
    - Kurvenform: normiertes quartalsweises Durchschnittslastprofil P_Ref[q, tau] / max_tau(P_Ref[q, tau]).
    - Amplitude: maximaler historischer Tages-Überschussenergiebedarf über P_PS,Start im Quartal q
      (inkl. Entladewirkungsgrad und Sicherheitsfaktor k_PS).
    """
    n = len(index)
    if n == 0 or cfg.e_nenn_kwh <= 0.0:
        return np.zeros(n, dtype=float)

    p_arr = np.asarray(p_ref_roh_kw, dtype=float)
    df_tmp = pd.DataFrame(
        {
            "p": p_arr,
            "q": index.quarter,
            "date": index.date,
            "tau": index.hour * 4 + index.minute // 15,
        }
    )

    # 1. Kurvenform direkt aus dem normierten Quartals-Durchschnittsprofil w[q, tau] in [0, 1]
    p_ref_mean = df_tmp.groupby(["q", "tau"])["p"].transform("mean").to_numpy(dtype=float)
    p_ref_q_max = pd.Series(p_ref_mean).groupby(df_tmp["q"].to_numpy()).transform("max").to_numpy(dtype=float)
    weight = np.divide(p_ref_mean, p_ref_q_max, out=np.zeros(n, dtype=float), where=p_ref_q_max > 1e-9)

    # 2. Amplitude je Quartal: max. historische Tages-Überschussenergie (batterieseitig in kWh)
    df_tmp["e_step"] = np.maximum(0.0, p_arr - float(p_ps_start_kw)) * cfg.dt_h / cfg.eta_entladen
    e_day_kwh = df_tmp.groupby(["q", "date"])["e_step"].transform("sum")
    e_ps_max_q = e_day_kwh.groupby(df_tmp["q"]).transform("max").to_numpy(dtype=float)

    # 3. Lastprofilgewichtete SoC-Reserve (gedeckelt auf das nutzbare SoC-Fenster)
    soc_res = (cfg.k_ps * e_ps_max_q / cfg.e_nenn_kwh) * weight
    return np.clip(soc_res, 0.0, max(0.0, cfg.soc_max - cfg.soc_min))



def _solve_lp_safe(
    c: np.ndarray,
    A_ub: csc_matrix,
    b_ub: np.ndarray,
    A_eq: csc_matrix,
    b_eq: np.ndarray,
    bounds: np.ndarray,
) -> np.ndarray | None:
    """
    Robuster & schneller LP-Aufruf:
    1. highs-ds ohne Presolve (am schnellsten für kleine LPs, vermeidet Status-15-Presolve-Bugs)
    2. highs mit Presolve
    3. highs-ipm als numerischer Fallback
    """
    res = linprog(
        c,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs-ds",
        options={"presolve": False},
    )
    if res.success and res.x is not None:
        return res.x

    res = linprog(
        c,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs",
        options={"presolve": True},
    )
    if res.success and res.x is not None:
        return res.x

    res = linprog(
        c,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs-ipm",
        options={"presolve": False},
    )
    if res.success and res.x is not None:
        return res.x

    return None


def _solve_milp_safe(
    c: np.ndarray,
    A_ub: csc_matrix,
    b_ub: np.ndarray,
    A_eq: csc_matrix,
    b_eq: np.ndarray,
    bounds: np.ndarray,
    integrality: np.ndarray,
) -> np.ndarray | None:
    """Robuster MILP-Aufruf über HiGHS mit Zeitlimit (verhindert Hänger)."""
    res = linprog(
        c,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        integrality=integrality,
        method="highs",
        options={
            "presolve": True,
            "parallel": "off",
            "mip_rel_gap": 1e-3,
            "time_limit": 1.0,
        },
    )
    if res.success and res.x is not None:
        return res.x

    res = linprog(
        c,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        integrality=integrality,
        method="highs",
        options={
            "presolve": False,
            "parallel": "off",
            "mip_rel_gap": 1e-3,
            "time_limit": 1.0,
        },
    )
    if res.success and res.x is not None:
        return res.x

    return None


# =============================================================================
# 3. STUFE 1: DAY-AHEAD-GRUNDFAHRPLAN (DAM, TÄGLICH 96 VIERTELSTUNDEN)
# =============================================================================

def optimiere_dam_fahrplan(
    index: pd.DatetimeIndex,
    dam_eur_kwh: np.ndarray,
    p_ref_kw: np.ndarray,
    soc_res: np.ndarray,
    cfg: BatteryConfig,
    prices: ElectricityPriceConfig,
    p_ref_ent_kw: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Rollierende tägliche 24-h-DAM-Optimierung mit reinen Börsenpreisen + C_r.
    Numerisch exakt auf Energie E [kWh] skaliert (mathematisch identisch zu SoC).
    """
    n = len(index)
    p_da_laden = np.zeros(n, dtype=float)
    p_da_entladen = np.zeros(n, dtype=float)
    soc_da = np.zeros(n, dtype=float)

    tage_gruppen = list(pd.Series(np.arange(n)).groupby(index.normalize()))
    e_min = cfg.soc_min * cfg.e_nenn_kwh
    e_max = cfg.soc_max * cfg.e_nenn_kwh
    e_start = float(np.clip(cfg.soc_init * cfg.e_nenn_kwh, e_min, e_max))
    e_end_target = float(np.clip(cfg.soc_end * cfg.e_nenn_kwh, e_min, e_max))
    e_res_all = soc_res * cfg.e_nenn_kwh
    max_slk_kwh = max(1.0, (e_max - e_min) + 1.0)

    c_res_pen = max(2.0, float(np.nanmax(np.abs(dam_eur_kwh))) * 2.0)
    f_lad_kwh = cfg.dt_h * cfg.eta_laden
    f_ent_kwh = cfg.dt_h / cfg.eta_entladen

    mat_cache: dict[tuple[int, bool], tuple[csc_matrix, csc_matrix]] = {}

    for day_idx, (_, pos) in enumerate(tage_gruppen):
        idx = pos.to_numpy()
        T = len(idx)
        lam = dam_eur_kwh[idx]
        p_ref_day = p_ref_kw[idx]
        e_res_day = e_res_all[idx]
        ist_letzter_tag = day_idx == (len(tage_gruppen) - 1)

        n_vars = 4 * T + 1
        i_lad, i_ent, i_e, i_slk = 0, T, 2 * T, 3 * T + 1

        p_ref_ent_day = p_ref_day if p_ref_ent_kw is None else p_ref_ent_kw[idx]
        ub_lad = np.minimum(cfg.p_b_laden_max_kw, np.maximum(0.0, cfg.p_nap_max_kw - p_ref_day))
        ub_ent = np.where(
            lam <= 0.0,
            0.0,
            np.minimum(cfg.p_b_entladen_max_kw, cfg.p_nap_max_kw + p_ref_ent_day),
        )


        pin_end = False
        if ist_letzter_tag:
            max_up = e_start + float(np.sum(ub_lad)) * f_lad_kwh
            max_dn = e_start - float(np.sum(ub_ent)) * f_ent_kwh
            pin_end = (max_dn - 1e-4) <= e_end_target <= (max_up + 1e-4)

        cache_key = (T, pin_end)
        if cache_key not in mat_cache:
            n_eq = T + 1 + (1 if pin_end else 0)
            A_eq = np.zeros((n_eq, n_vars), dtype=float)
            A_eq[0, i_e] = 1.0
            for t in range(T):
                row = t + 1
                A_eq[row, i_e + t + 1] = 1.0
                A_eq[row, i_e + t] = -1.0
                A_eq[row, i_lad + t] = -f_lad_kwh
                A_eq[row, i_ent + t] = f_ent_kwh
            if pin_end:
                A_eq[T + 1, i_e + T] = 1.0

            A_ub = np.zeros((T, n_vars), dtype=float)
            for t in range(T):
                A_ub[t, i_e + t + 1] = -1.0
                A_ub[t, i_slk + t] = -1.0

            mat_cache[cache_key] = (csc_matrix(A_eq), csc_matrix(A_ub))

        A_eq_sp, A_ub_sp = mat_cache[cache_key]

        c = np.zeros(n_vars, dtype=float)
        c[i_lad : i_lad + T] = (lam + prices.c_r_eur_kwh) * cfg.dt_h
        c[i_ent : i_ent + T] = -(lam - prices.c_r_eur_kwh) * cfg.dt_h
        c[i_slk : i_slk + T] = c_res_pen

        if not pin_end:
            v_day_end = max(0.0, float(np.mean(lam)))
            c[i_e + T] = -v_day_end

        b_eq = np.zeros(T + 1 + (1 if pin_end else 0), dtype=float)
        b_eq[0] = e_start
        if pin_end:
            b_eq[T + 1] = e_end_target

        b_ub = -(e_min + e_res_day)

        bounds = np.zeros((n_vars, 2), dtype=float)
        bounds[i_lad : i_lad + T, 1] = ub_lad
        bounds[i_ent : i_ent + T, 1] = ub_ent
        bounds[i_e : i_e + T + 1, 0] = e_min
        bounds[i_e : i_e + T + 1, 1] = e_max
        bounds[i_slk : i_slk + T, 1] = max_slk_kwh

        x = _solve_lp_safe(c, A_ub_sp, b_ub, A_eq_sp, b_eq, bounds)
        if x is None:
            raise RuntimeError(f"DAM-Optimierung fehlgeschlagen an Tag {day_idx}.")

        p_da_laden[idx] = x[i_lad : i_lad + T]
        p_da_entladen[idx] = x[i_ent : i_ent + T]
        e_day = np.clip(x[i_e + 1 : i_e + T + 1], e_min, e_max)
        soc_da[idx] = e_day / cfg.e_nenn_kwh
        e_start = float(e_day[-1])

    return p_da_laden, p_da_entladen, soc_da


# =============================================================================
# 4. STUFE 2: ROLLIERENDES IDM- & ECHTZEIT-PS-MILP (4-h-FENSTER, BINÄRVARIABLE z[k])
# =============================================================================

def _baue_idm_matrizen_vorlage(H: int, cfg: BatteryConfig) -> tuple[csc_matrix, csc_matrix]:
    """
    Erzeugt einmalig die Sparse-Matrizen (A_eq, A_ub) der LP-Relaxation für Horizont H.
    Variablen-Layout (7*H + 1):
      [0*H..1*H-1]: P_B,laden [kW]
      [1*H..2*H-1]: P_B,entladen,Netz [kW]
      [2*H..3*H-1]: P_B,entladen,LP [kW]
      [3*H..4*H-1]: dP_ID,Kauf [kW]
      [4*H..5*H-1]: dP_ID,Verkauf [kW]
      [5*H..6*H-1]: E[k+1] [kWh] (= E_nenn * SoC[k+1])
      [6*H..7*H-1]: e_slk [kWh]  (= E_nenn * s_res)
      [7*H]:        P_PS,max,neu [kW]
    """
    n_vars = 7 * H + 1
    i_lad, i_ent_n, i_ent_lp = 0 * H, 1 * H, 2 * H
    i_kauf, i_verk, i_e, i_slk, i_ps = 3 * H, 4 * H, 5 * H, 6 * H, 7 * H

    f_lad_kwh = cfg.dt_h * cfg.eta_laden
    f_ent_kwh = cfg.dt_h / cfg.eta_entladen

    A_eq = np.zeros((2 * H, n_vars), dtype=float)
    for k in range(H):
        A_eq[k, i_e + k] = 1.0
        if k > 0:
            A_eq[k, i_e + k - 1] = -1.0
        A_eq[k, i_lad + k] = -f_lad_kwh
        A_eq[k, i_ent_n + k] = f_ent_kwh
        A_eq[k, i_ent_lp + k] = f_ent_kwh

        row_c = H + k
        A_eq[row_c, i_kauf + k] = 1.0
        A_eq[row_c, i_verk + k] = -1.0
        A_eq[row_c, i_lad + k] = -1.0
        A_eq[row_c, i_ent_n + k] = 1.0

    A_ub = np.zeros((5 * H, n_vars), dtype=float)
    for k in range(H):
        A_ub[0 * H + k, i_ent_n + k] = 1.0
        A_ub[0 * H + k, i_ent_lp + k] = 1.0

        A_ub[1 * H + k, i_lad + k] = 1.0
        A_ub[1 * H + k, i_ent_n + k] = -1.0
        A_ub[1 * H + k, i_ent_lp + k] = -1.0

        A_ub[2 * H + k, i_lad + k] = -1.0
        A_ub[2 * H + k, i_ent_n + k] = 1.0
        A_ub[2 * H + k, i_ent_lp + k] = 1.0

        A_ub[3 * H + k, i_lad + k] = 1.0
        A_ub[3 * H + k, i_ent_n + k] = -1.0
        A_ub[3 * H + k, i_ent_lp + k] = -1.0
        A_ub[3 * H + k, i_ps] = -1.0

        A_ub[4 * H + k, i_e + k] = -1.0
        A_ub[4 * H + k, i_slk + k] = -1.0

    return csc_matrix(A_eq), csc_matrix(A_ub)


def _baue_idm_milp_matrizen_vorlage(H: int, cfg: BatteryConfig) -> tuple[csc_matrix, csc_matrix]:
    """
    Erzeugt die Sparse-Matrizen (A_eq_m, A_ub_m) für das vollständige MILP (8*H + 1 Variablen).
    Zusätzliche Binärvariablen [7*H + 1 .. 8*H]: z[k] in {0, 1}:
      - z[k] = 1: Laden erlaubt (P_B,laden <= P*_B,laden), Entladen gesperrt (P_ent = 0)
      - z[k] = 0: Entladen erlaubt (P_ent,Netz + P_ent,LP <= P*_B,entladen), Laden gesperrt
    """
    n_vars = 8 * H + 1
    i_lad, i_ent_n, i_ent_lp = 0 * H, 1 * H, 2 * H
    i_kauf, i_verk, i_e, i_slk, i_ps = 3 * H, 4 * H, 5 * H, 6 * H, 7 * H
    i_z = 7 * H + 1

    f_lad_kwh = cfg.dt_h * cfg.eta_laden
    f_ent_kwh = cfg.dt_h / cfg.eta_entladen

    A_eq = np.zeros((2 * H, n_vars), dtype=float)
    for k in range(H):
        A_eq[k, i_e + k] = 1.0
        if k > 0:
            A_eq[k, i_e + k - 1] = -1.0
        A_eq[k, i_lad + k] = -f_lad_kwh
        A_eq[k, i_ent_n + k] = f_ent_kwh
        A_eq[k, i_ent_lp + k] = f_ent_kwh

        row_c = H + k
        A_eq[row_c, i_kauf + k] = 1.0
        A_eq[row_c, i_verk + k] = -1.0
        A_eq[row_c, i_lad + k] = -1.0
        A_eq[row_c, i_ent_n + k] = 1.0

    A_ub = np.zeros((6 * H, n_vars), dtype=float)
    for k in range(H):
        # 0*H: P_ent,Netz + P_ent,LP + P*_ent * z[k] <= P*_ent
        A_ub[0 * H + k, i_ent_n + k] = 1.0
        A_ub[0 * H + k, i_ent_lp + k] = 1.0
        A_ub[0 * H + k, i_z + k] = cfg.p_b_entladen_max_kw

        # 1*H: NAP-Bezugslimit
        A_ub[1 * H + k, i_lad + k] = 1.0
        A_ub[1 * H + k, i_ent_n + k] = -1.0
        A_ub[1 * H + k, i_ent_lp + k] = -1.0

        # 2*H: NAP-Einspeiselimit
        A_ub[2 * H + k, i_lad + k] = -1.0
        A_ub[2 * H + k, i_ent_n + k] = 1.0
        A_ub[2 * H + k, i_ent_lp + k] = 1.0

        # 3*H: Peak-Shaving-Spitze P_Netz <= P_PS,max,neu
        A_ub[3 * H + k, i_lad + k] = 1.0
        A_ub[3 * H + k, i_ent_n + k] = -1.0
        A_ub[3 * H + k, i_ent_lp + k] = -1.0
        A_ub[3 * H + k, i_ps] = -1.0

        # 4*H: Dynamische PS-Energiereserve im Speicher
        A_ub[4 * H + k, i_e + k] = -1.0
        A_ub[4 * H + k, i_slk + k] = -1.0

        # 5*H: P_B,laden - P*_laden * z[k] <= 0
        A_ub[5 * H + k, i_lad + k] = 1.0
        A_ub[5 * H + k, i_z + k] = -cfg.p_b_laden_max_kw

    return csc_matrix(A_eq), csc_matrix(A_ub)


def _vorberechne_v_end_array(
    n: int,
    day_end_idx: np.ndarray,
    dam_eur_kwh: np.ndarray,
    p_da_entladen: np.ndarray,
    cfg: BatteryConfig,
    prices: ElectricityPriceConfig,
) -> np.ndarray:
    """Vorabberechnung des Endwert-Ankers v_end = mean(lambda_DAM,Rest) * eta_entladen - C_r."""
    v_end_arr = np.empty(n, dtype=float)
    ent_flag = p_da_entladen > 1e-6

    cs_dam = np.concatenate(([0.0], np.cumsum(dam_eur_kwh)))
    cs_ent_cnt = np.concatenate(([0], np.cumsum(ent_flag, dtype=int)))
    cs_ent_dam = np.concatenate(([0.0], np.cumsum(np.where(ent_flag, dam_eur_kwh, 0.0))))

    for t0 in range(n):
        H = min(cfg.idm_horizon_steps, n - t0)
        rest_start = t0 + H
        rest_end = int(day_end_idx[t0])
        if rest_start < rest_end:
            cnt_ent = cs_ent_cnt[rest_end] - cs_ent_cnt[rest_start]
            if cnt_ent > 0:
                lam_rest = (cs_ent_dam[rest_end] - cs_ent_dam[rest_start]) / cnt_ent
                v_end_arr[t0] = max(0.0, (lam_rest - prices.c_r_eur_kwh) * cfg.eta_entladen)
            else:
                lam_rest = (cs_dam[rest_end] - cs_dam[rest_start]) / (rest_end - rest_start)
                v_end_arr[t0] = max(0.0, lam_rest)
        else:
            lam_rest = dam_eur_kwh[min(t0 + H - 1, n - 1)]
            v_end_arr[t0] = max(0.0, lam_rest)

    return v_end_arr


def _run_ps_only_loop(
    p_last_list: list[float],
    p_ps_ohne: float,
    p_ps_start_kw: float,
    cfg: BatteryConfig,
    return_arrays: bool = False,
) -> tuple[float, float, np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Schnelle, deterministische Peak-Shaving-Schleife (lädt unterhalb der Spitze bis SoC_max nach)."""
    n = len(p_last_list)
    e_nenn = cfg.e_nenn_kwh
    p_nap_max = cfg.p_nap_max_kw
    p_ps_max_alt = float(min(max(p_ps_start_kw, 0.0), p_nap_max))

    if n == 0 or e_nenn <= 0.0 or p_ps_max_alt >= p_ps_ohne - 1e-6:
        if not return_arrays:
            return p_ps_ohne, 0.0, None, None, None, None
        zeros = np.zeros(n, dtype=float)
        soc_arr = np.full(n, cfg.soc_init, dtype=float)
        hist = np.maximum.accumulate(np.maximum(p_ps_max_alt, np.asarray(p_last_list, dtype=float)))
        return p_ps_ohne, 0.0, soc_arr, zeros, zeros.copy(), hist

    dt_h = cfg.dt_h
    e_min = cfg.soc_min * e_nenn
    e_max = cfg.soc_max * e_nenn
    e_max_tol = e_max - 1e-6
    f_lad = dt_h * cfg.eta_laden
    f_ent = dt_h / cfg.eta_entladen
    p_lad_max = cfg.p_b_laden_max_kw
    p_ent_max = cfg.p_b_entladen_max_kw

    e_curr = min(max(cfg.soc_init * e_nenn, e_min), e_max)
    p_ent_sum = 0.0
    p_netz_max = 0.0

    if return_arrays:
        soc_arr = np.empty(n, dtype=float)
        p_lad_arr = np.empty(n, dtype=float)
        p_ent_arr = np.empty(n, dtype=float)
        hist_arr = np.empty(n, dtype=float)

        for t, p_l in enumerate(p_last_list):
            if p_l > p_ps_max_alt:
                p_need = p_l - p_ps_max_alt
                p_avail = (e_curr - e_min) / f_ent
                p_ent_lp = p_need if p_need < p_ent_max else p_ent_max
                if p_avail < p_ent_lp:
                    p_ent_lp = p_avail if p_avail > 0.0 else 0.0
                if p_l < p_ent_lp:
                    p_ent_lp = p_l
                p_lad = 0.0
                e_curr -= f_ent * p_ent_lp
                if e_curr < e_min:
                    e_curr = e_min
                p_netz_t = p_l - p_ent_lp
                if p_netz_t > p_ps_max_alt:
                    p_ps_max_alt = p_netz_t if p_netz_t < p_nap_max else p_nap_max
                p_ent_sum += p_ent_lp
            elif e_curr < e_max_tol:
                p_ent_lp = 0.0
                p_headroom = p_ps_max_alt - p_l
                p_soc_need = (e_max - e_curr) / f_lad
                p_lad = p_lad_max if p_lad_max < p_headroom else p_headroom
                if p_soc_need < p_lad:
                    p_lad = p_soc_need
                if p_lad < 0.0:
                    p_lad = 0.0
                e_curr += f_lad * p_lad
                if e_curr > e_max:
                    e_curr = e_max
                p_netz_t = p_l + p_lad
            else:
                p_lad = 0.0
                p_ent_lp = 0.0
                p_netz_t = p_l

            if p_netz_t > p_netz_max:
                p_netz_max = p_netz_t
            soc_arr[t] = e_curr / e_nenn
            p_lad_arr[t] = p_lad
            p_ent_arr[t] = p_ent_lp
            hist_arr[t] = p_ps_max_alt

        return p_netz_max, p_ent_sum * dt_h, soc_arr, p_lad_arr, p_ent_arr, hist_arr

    for p_l in p_last_list:
        if p_l > p_ps_max_alt:
            p_need = p_l - p_ps_max_alt
            p_avail = (e_curr - e_min) / f_ent
            p_ent_lp = p_need if p_need < p_ent_max else p_ent_max
            if p_avail < p_ent_lp:
                p_ent_lp = p_avail if p_avail > 0.0 else 0.0
            if p_l < p_ent_lp:
                p_ent_lp = p_l
            e_curr -= f_ent * p_ent_lp
            if e_curr < e_min:
                e_curr = e_min
            p_netz_t = p_l - p_ent_lp
            if p_netz_t > p_ps_max_alt:
                p_ps_max_alt = p_netz_t if p_netz_t < p_nap_max else p_nap_max
            p_ent_sum += p_ent_lp
        elif e_curr < e_max_tol:
            p_headroom = p_ps_max_alt - p_l
            p_soc_need = (e_max - e_curr) / f_lad
            p_lad = p_lad_max if p_lad_max < p_headroom else p_headroom
            if p_soc_need < p_lad:
                p_lad = p_soc_need
            if p_lad < 0.0:
                p_lad = 0.0
            e_curr += f_lad * p_lad
            if e_curr > e_max:
                e_curr = e_max
            p_netz_t = p_l + p_lad
        else:
            p_netz_t = p_l

        if p_netz_t > p_netz_max:
            p_netz_max = p_netz_t

    return p_netz_max, p_ent_sum * dt_h, None, None, None, None


def _optimiere_ps_only_schwelle(
    p_last_list: list[float],
    p_ps_ohne: float,
    e_last_jahr_kwh: float,
    mean_c_besch: float,
    kosten_ap_ohne: float,
    su_ohne_eur: float,
    cfg: BatteryConfig,
    prices: ElectricityPriceConfig,
) -> float:
    """Findet per Grob- + Feinsuche die PS-Schwelle mit dem höchsten Netto-Jahreserlös R_ges."""
    p_ceil = min(p_ps_ohne, cfg.p_nap_max_kw)
    p_floor = max(0.0, p_ps_ohne - min(cfg.p_b_entladen_max_kw, cfg.p_nap_max_kw))
    if cfg.e_nenn_kwh <= 0.0 or p_floor >= p_ceil - 1e-6:
        return round(p_ceil, 1)

    verl_faktor = 1.0 / cfg.eta_rt - 1.0

    def _score(p_cand: float) -> float:
        p_neu, e_ent_kwh, *_ = _run_ps_only_loop(p_last_list, p_ps_ohne, p_cand, cfg, return_arrays=False)
        r_ps = prices.c_lp_eur_kw_a * (p_ps_ohne - p_neu)
        e_verl = e_ent_kwh * verl_faktor
        if prices.abgaben_auf_speicherverluste_vor_ort and e_verl > 0.0:
            e_lv = e_last_jahr_kwh + e_verl
            mehr_abg = (e_lv * prices.c_ap_eur_kwh - kosten_ap_ohne) + (
                prices.berechne_su_jahreskosten(e_lv)["su_gesamt_eur"] - su_ohne_eur
            )
        else:
            mehr_abg = 0.0
        return r_ps - (e_verl * mean_c_besch + mehr_abg)

    # Stufe 1: Grobraster (41 Punkte über den gesamten physikalisch sinnvollen Bereich)
    coarse = np.linspace(p_floor, p_ceil, 41)
    best_p = float(p_ceil)
    best_val = -1e18
    for p_c in coarse:
        val = _score(float(p_c))
        if val > best_val:
            best_val = val
            best_p = float(p_c)

    # Stufe 2: Feinraster (25 Punkte um das Grob-Optimum -> ~1-2 kW Genauigkeit)
    step = (p_ceil - p_floor) / 40.0
    fine = np.linspace(max(p_floor, best_p - step), min(p_ceil, best_p + step), 25)
    for p_c in fine:
        val = _score(float(p_c))
        if val > best_val:
            best_val = val
            best_p = float(p_c)

    return round(best_p, 1)


def _simulate_ps_only(
    df_input: pd.DataFrame,
    p_ps_start_kw: float,
    cfg: BatteryConfig,
    prices: ElectricityPriceConfig,
    p_ref_historisch_kw: np.ndarray | None = None,
    soc_res_precomputed: np.ndarray | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
    auto_optimize_ps: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Reiner Peak-Shaving-Betrieb (mode='ps_only') ohne Spotmarkthandel:
    - Bestimmt bei auto_optimize_ps=True automatisch die wirtschaftlich optimale PS-Schwelle.
    - Entlädt lokal (P_B,entladen,LP) bei P_Last > P_PS,max,aktuell und lädt unterhalb bis SoC_max nach.
    """
    index = df_input.index
    n = len(index)

    dam_eur_mwh = df_input["dam_eur_mwh"].to_numpy(dtype=float)
    idm_eur_mwh = df_input["idm_eur_mwh"].to_numpy(dtype=float)
    dam_eur_kwh = dam_eur_mwh / 1000.0
    idm_eur_kwh = idm_eur_mwh / 1000.0
    p_last_real = np.clip(df_input["p_last_kw"].to_numpy(dtype=float), 0.0, cfg.p_nap_max_kw)
    p_last_list = p_last_real.tolist()

    dt_h = cfg.dt_h
    c_beschaffung_lp = prices.get_lp_beschaffungspreis_eur_kwh(dam_eur_kwh, idm_eur_kwh)
    mean_c_besch = float(np.mean(c_beschaffung_lp)) if n > 0 else 0.0
    e_last_jahr_kwh = float(np.sum(p_last_real) * dt_h)
    p_ps_ohne_kw = float(np.max(p_last_real)) if n > 0 else 0.0

    kosten_beschaffung_ohne = float(np.sum(c_beschaffung_lp * p_last_real) * dt_h)
    kosten_ap_ohne = e_last_jahr_kwh * prices.c_ap_eur_kwh
    kosten_lp_ohne = p_ps_ohne_kw * prices.c_lp_eur_kw_a
    su_ohne = prices.berechne_su_jahreskosten(e_last_jahr_kwh)
    kosten_strom_ohne_gesamt = (
        kosten_beschaffung_ohne + kosten_ap_ohne + kosten_lp_ohne + su_ohne["su_gesamt_eur"]
    )

    # Optimale PS-Schwelle für reines Peak-Shaving automatisch bestimmen
    if auto_optimize_ps:
        p_ps_eff = _optimiere_ps_only_schwelle(
            p_last_list=p_last_list,
            p_ps_ohne=p_ps_ohne_kw,
            e_last_jahr_kwh=e_last_jahr_kwh,
            mean_c_besch=mean_c_besch,
            kosten_ap_ohne=kosten_ap_ohne,
            su_ohne_eur=su_ohne["su_gesamt_eur"],
            cfg=cfg,
            prices=prices,
        )
    else:
        p_ps_eff = float(np.clip(p_ps_start_kw, 0.0, cfg.p_nap_max_kw))

    p_ref_basis = (
        p_last_real
        if p_ref_historisch_kw is None
        else np.clip(np.asarray(p_ref_historisch_kw, dtype=float), 0.0, cfg.p_nap_max_kw)
    )
    p_ref_kw = berechne_quartals_referenzprofil(index, p_ref_basis)
    soc_res = (
        berechne_soc_reserve(index, p_ref_basis, p_ps_eff, cfg)
        if soc_res_precomputed is None
        else np.clip(np.asarray(soc_res_precomputed, dtype=float), 0.0, cfg.soc_max - cfg.soc_min)
    )

    p_ps_max_neu_kw, e_ent_lp_kwh, soc_real, p_b_laden, p_b_entladen_lp, p_ps_max_verlauf = _run_ps_only_loop(
        p_last_list=p_last_list,
        p_ps_ohne=p_ps_ohne_kw,
        p_ps_start_kw=p_ps_eff,
        cfg=cfg,
        return_arrays=True,
    )
    assert soc_real is not None and p_b_laden is not None and p_b_entladen_lp is not None and p_ps_max_verlauf is not None

    if progress_callback is not None:
        progress_callback(n, n)

    p_netz = p_last_real + p_b_laden - p_b_entladen_lp
    zeros = np.zeros(n, dtype=float)

    t_benutzung_ohne_h = e_last_jahr_kwh / p_ps_ohne_kw if p_ps_ohne_kw > 0 else 0.0
    t_benutzung_mit_h = e_last_jahr_kwh / p_ps_max_neu_kw if p_ps_max_neu_kw > 0 else 0.0

    r_ps_eur = prices.c_lp_eur_kw_a * (p_ps_ohne_kw - p_ps_max_neu_kw)

    e_verlust_lp_kwh = e_ent_lp_kwh * (1.0 / cfg.eta_rt - 1.0)
    e_letztverbrauch_mit_kwh = (
        e_last_jahr_kwh + (e_verlust_lp_kwh if prices.abgaben_auf_speicherverluste_vor_ort else 0.0)
    )
    su_mit = prices.berechne_su_jahreskosten(e_letztverbrauch_mit_kwh)
    kosten_ap_mit = e_letztverbrauch_mit_kwh * prices.c_ap_eur_kwh
    mehrkosten_verlust_abgaben = (kosten_ap_mit - kosten_ap_ohne) + (
        su_mit["su_gesamt_eur"] - su_ohne["su_gesamt_eur"]
    )
    mehrkosten_verlust_besch = e_verlust_lp_kwh * mean_c_besch
    r_eigenversorgung_netto_eur = -(mehrkosten_verlust_besch + mehrkosten_verlust_abgaben)

    r_ges_eur = r_ps_eur + r_eigenversorgung_netto_eur
    kosten_strom_mit_gesamt = kosten_strom_ohne_gesamt - r_ges_eur

    e_durchsatz_kwh = float(0.5 * np.sum(p_b_laden + p_b_entladen_lp) * dt_h)
    vollzyklen = (e_durchsatz_kwh / cfg.e_nenn_kwh) if cfg.e_nenn_kwh > 0 else 0.0

    df_res = pd.DataFrame(
        {
            "dam_eur_mwh": dam_eur_mwh,
            "idm_eur_mwh": idm_eur_mwh,
            "p_last_lp_kw": p_last_real,
            "p_ref_kw": p_ref_kw,
            "soc_res": soc_res,
            "p_b_da_laden_kw": zeros,
            "p_b_da_entladen_kw": zeros,
            "soc_da": np.full(n, cfg.soc_init, dtype=float),
            "p_b_laden_kw": p_b_laden,
            "p_b_entladen_netz_kw": zeros,
            "p_b_entladen_lp_kw": p_b_entladen_lp,
            "p_b_entladen_ges_kw": p_b_entladen_lp,
            "dp_id_kauf_kw": zeros,
            "dp_id_verkauf_kw": zeros,
            "p_netz_kw": p_netz,
            "soc": soc_real,
            "p_ps_max_verlauf_kw": p_ps_max_verlauf,
        },
        index=index,
    )

    kpis: dict[str, Any] = {
        "mode": "ps_only",
        "p_ps_start_kw": p_ps_eff,
        "p_ps_ohne_kw": p_ps_ohne_kw,
        "p_ps_max_neu_kw": p_ps_max_neu_kw,
        "peak_reduktion_kw": p_ps_ohne_kw - p_ps_max_neu_kw,
        "r_dam_eur": 0.0,
        "r_idm_eur": 0.0,
        "r_ps_eur": r_ps_eur,
        "r_eigenversorgung_netto_eur": r_eigenversorgung_netto_eur,
        "r_ges_eur": r_ges_eur,
        "vollzyklen": vollzyklen,
        "e_last_jahr_kwh": e_last_jahr_kwh,
        "t_benutzung_ohne_h": t_benutzung_ohne_h,
        "t_benutzung_mit_h": t_benutzung_mit_h,
        "kosten_beschaffung_ohne_eur": kosten_beschaffung_ohne,
        "kosten_ap_ohne_eur": kosten_ap_ohne,
        "kosten_lp_ohne_eur": kosten_lp_ohne,
        "kosten_su_ohne_eur": su_ohne["su_gesamt_eur"],
        "kosten_strom_ohne_gesamt_eur": kosten_strom_ohne_gesamt,
        "kosten_strom_mit_gesamt_eur": kosten_strom_mit_gesamt,
        "spez_strompreis_ohne_ct_kwh": (
            (kosten_strom_ohne_gesamt / e_last_jahr_kwh) * 100.0 if e_last_jahr_kwh > 0 else 0.0
        ),
        "spez_strompreis_mit_ct_kwh": (
            (kosten_strom_mit_gesamt / e_last_jahr_kwh) * 100.0 if e_last_jahr_kwh > 0 else 0.0
        ),
        "mehrkosten_verlust_abgaben_eur": mehrkosten_verlust_abgaben,
        "lp_fallbacks": 0.0,
        "milp_solves": 0.0,
    }
    return df_res, kpis



def run_simulation(
    df_input: pd.DataFrame,
    p_ps_start_kw: float,
    cfg: BatteryConfig = BatteryConfig(),
    prices: ElectricityPriceConfig = ElectricityPriceConfig(),
    p_ref_historisch_kw: np.ndarray | None = None,
    soc_res_precomputed: np.ndarray | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
    mode: OperatingMode = "multi_use",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Vollständiger Simulationsdurchlauf (DAM-LP + rollierendes IDM/PS-MILP + Vollkostenrechnung)
    für ein Kalenderjahr (oder Teiljahr) und einen der 5 Betriebsmodi:
      - 'ps_only'   : Nur Peak-Shaving (kein Spotmarkthandel)
      - 'dam_only'  : Nur Day-Ahead (Stufe 1 LP, SoC_res=0, ohne Stufe 2)
      - 'idm_only'  : Nur Intraday (DAM=0, nur Stufe 2 MILP, ohne Peak-Shaving)
      - 'dam_idm'   : Spotmarkt kombiniert (DAM + IDM, ohne Peak-Shaving)
      - 'multi_use' : Vollständiges Multi-Use-Modell (PS + DAM + IDM)
    """
    if not isinstance(df_input.index, pd.DatetimeIndex):
        raise ValueError("df_input benötigt einen pd.DatetimeIndex in 15-min-Auflösung.")

    if mode == "ps_only":
        return _simulate_ps_only(
            df_input=df_input,
            p_ps_start_kw=p_ps_start_kw,
            cfg=cfg,
            prices=prices,
            p_ref_historisch_kw=p_ref_historisch_kw,
            soc_res_precomputed=soc_res_precomputed,
            progress_callback=progress_callback,
        )

    use_ps = mode == "multi_use"
    use_dam = mode in ("dam_only", "dam_idm", "multi_use")
    use_idm = mode in ("idm_only", "dam_idm", "multi_use")
    use_local_ev = mode == "multi_use"

    index = df_input.index
    n = len(index)

    dam_eur_kwh = df_input["dam_eur_mwh"].to_numpy(dtype=float) / 1000.0
    idm_eur_kwh = df_input["idm_eur_mwh"].to_numpy(dtype=float) / 1000.0
    p_last_real = np.clip(df_input["p_last_kw"].to_numpy(dtype=float), 0.0, cfg.p_nap_max_kw)

    p_ps_start_eff = (
        float(np.clip(p_ps_start_kw, 0.0, cfg.p_nap_max_kw))
        if use_ps
        else float(cfg.p_nap_max_kw)
    )

        # 1. Quartalsweises Referenzprofil & echte Energiereserve SoC_res[t] im Speicher
    p_ref_basis = (
        p_last_real
        if p_ref_historisch_kw is None
        else np.clip(np.asarray(p_ref_historisch_kw, dtype=float), 0.0, cfg.p_nap_max_kw)
    )
    p_ref_kw = (
        berechne_quartals_max_huellkurve(index, p_ref_basis)
        if mode == "dam_only"
        else berechne_quartals_referenzprofil(index, p_ref_basis)
    )
    if use_ps:
        soc_res = (
            berechne_soc_reserve(index, p_ref_basis, p_ps_start_eff, cfg)
            if soc_res_precomputed is None
            else np.clip(np.asarray(soc_res_precomputed, dtype=float), 0.0, cfg.soc_max - cfg.soc_min)
        )
    else:
        soc_res = np.zeros(n, dtype=float)

    # 2. Verbindlicher Day-Ahead-Grundfahrplan (Stufe 1 LP)
    if use_dam:
        p_da_laden, p_da_entladen, soc_da = optimiere_dam_fahrplan(
            index,
            dam_eur_kwh,
            p_ref_kw,
            soc_res,
            cfg,
            prices,
            p_ref_ent_kw=np.zeros(n, dtype=float) if mode == "dam_only" else None,
        )
    else:
        p_da_laden = np.zeros(n, dtype=float)
        p_da_entladen = np.zeros(n, dtype=float)
        soc_da = np.full(n, cfg.soc_init, dtype=float)


    c_beschaffung_lp = prices.get_lp_beschaffungspreis_eur_kwh(dam_eur_kwh, idm_eur_kwh)
    c_verlust_abgaben = (
        (1.0 / cfg.eta_rt - 1.0) * (prices.c_ap_eur_kwh + prices.c_su_gruppe_a_eur_kwh)
        if prices.abgaben_auf_speicherverluste_vor_ort
        else 0.0
    )

    dt_h = cfg.dt_h
    c_ba_kwh = prices.c_ba_eur_kwh
    lp_fallbacks = 0
    milp_solves = 0

    # 3. Stufe 2: Bei dam_only direkt Stufe-1-Fahrplan übernehmen; sonst rollierendes 4-h-MILP
    if not use_idm:
        p_b_laden = p_da_laden.copy()
        p_b_entladen_netz = p_da_entladen.copy()
        p_b_entladen_lp = np.zeros(n, dtype=float)
        dp_id_kauf = np.zeros(n, dtype=float)
        dp_id_verkauf = np.zeros(n, dtype=float)
        p_netz = p_last_real + p_b_laden - p_b_entladen_netz
        soc_real = soc_da.copy()
        p_ps_max_verlauf = np.maximum.accumulate(np.maximum(p_ps_start_eff, p_netz))
        if progress_callback is not None:
            progress_callback(n, n)
    else:
        day_end_idx = np.zeros(n, dtype=int)
        for _, pos in pd.Series(np.arange(n)).groupby(index.normalize()):
            idx = pos.to_numpy()
            day_end_idx[idx] = int(idx[-1]) + 1

        v_end_arr = _vorberechne_v_end_array(n, day_end_idx, dam_eur_kwh, p_da_entladen, cfg, prices)

        # Strafterm für Reserve-Unterschreitung (nur aktiv bei Peak-Shaving)
        max_abs_idm = float(np.nanmax(np.abs(idm_eur_kwh)))
        denom_ps = cfg.idm_horizon_steps * (cfg.dt_h / cfg.eta_entladen)
        max_pen_for_ps = (0.5 * prices.c_lp_eur_kw_a / denom_ps) if denom_ps > 0 else 0.0
        c_res_pen = (
            min(max(2.0, max_abs_idm * 2.0), max_pen_for_ps)
            if (use_ps and prices.c_lp_eur_kw_a > 0)
            else 0.0
        )

        p_b_laden = np.zeros(n, dtype=float)
        p_b_entladen_netz = np.zeros(n, dtype=float)
        p_b_entladen_lp = np.zeros(n, dtype=float)
        dp_id_kauf = np.zeros(n, dtype=float)
        dp_id_verkauf = np.zeros(n, dtype=float)
        p_netz = np.zeros(n, dtype=float)
        soc_real = np.zeros(n, dtype=float)
        p_ps_max_verlauf = np.zeros(n, dtype=float)

        e_min = cfg.soc_min * cfg.e_nenn_kwh
        e_max = cfg.soc_max * cfg.e_nenn_kwh
        e_end_target = float(np.clip(cfg.soc_end * cfg.e_nenn_kwh, e_min, e_max))
        e_res_all = soc_res * cfg.e_nenn_kwh
        max_slk_kwh = max(1.0, (e_max - e_min) + 1.0)
        dp_ub = 2.0 * (cfg.p_b_laden_max_kw + cfg.p_b_entladen_max_kw) + 10.0

        f_lad_kwh = cfg.dt_h * cfg.eta_laden
        f_ent_kwh = cfg.dt_h / cfg.eta_entladen
        c_r_dt = prices.c_r_eur_kwh * cfg.dt_h
        p_nap_max = cfg.p_nap_max_kw
        p_lad_max = cfg.p_b_laden_max_kw
        p_ent_max = cfg.p_b_entladen_max_kw

        lp_vorlagen: dict[int, tuple[csc_matrix, csc_matrix, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        milp_vorlagen: dict[int, tuple[csc_matrix, csc_matrix, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

        e_curr = float(np.clip(cfg.soc_init * cfg.e_nenn_kwh, e_min, e_max))
        p_ps_max_alt = p_ps_start_eff
        da_netto = p_da_laden - p_da_entladen
        cb_step = max(1, n // 100)

        for t0 in range(n):
            H = min(cfg.idm_horizon_steps, n - t0)
            if H not in lp_vorlagen:
                A_eq_h, A_ub_h = _baue_idm_matrizen_vorlage(H, cfg)
                n_vars_h = 7 * H + 1
                c_buf = np.zeros(n_vars_h, dtype=float)
                c_buf[0 * H : 2 * H] = c_r_dt
                c_buf[6 * H : 7 * H] = c_res_pen
                c_buf[7 * H] = prices.c_lp_eur_kw_a if use_ps else 0.0

                b_eq_buf = np.zeros(2 * H, dtype=float)
                b_ub_buf = np.empty(5 * H, dtype=float)
                b_ub_buf[0 * H : 1 * H] = p_ent_max

                bnd_buf = np.zeros((n_vars_h, 2), dtype=float)
                bnd_buf[0 * H : 1 * H, 1] = p_lad_max
                bnd_buf[3 * H : 5 * H, 1] = dp_ub
                bnd_buf[5 * H : 6 * H, 0] = e_min
                bnd_buf[5 * H : 6 * H, 1] = e_max
                bnd_buf[6 * H : 7 * H, 1] = max_slk_kwh
                bnd_buf[7 * H, 1] = p_nap_max

                p_plan_buf = np.empty(H, dtype=float)
                lp_vorlagen[H] = (A_eq_h, A_ub_h, c_buf, b_eq_buf, b_ub_buf, bnd_buf, p_plan_buf)

            A_eq, A_ub, c, b_eq, b_ub, bounds, p_last_plan = lp_vorlagen[H]

            sl = slice(t0, t0 + H)
            lam_idm = idm_eur_kwh[sl]
            c_besch_win = c_beschaffung_lp[sl]

            # Kausale Lastvorschau: t0 real, t0+1..t0+15 Quartalsprofil
            p_last_plan[:] = p_ref_kw[sl]
            p_last_plan[0] = p_last_real[t0]

            c[2 * H : 3 * H] = (prices.c_r_eur_kwh - c_besch_win + c_verlust_abgaben) * dt_h
            c[3 * H : 4 * H] = (lam_idm + c_ba_kwh) * dt_h
            c[4 * H : 5 * H] = -(lam_idm - c_ba_kwh) * dt_h
            c[5 * H + (H - 1)] = -v_end_arr[t0]

            b_eq[0] = e_curr
            b_eq[H : 2 * H] = -da_netto[sl]

            b_ub[1 * H : 2 * H] = p_nap_max - p_last_plan
            b_ub[2 * H : 3 * H] = p_nap_max + p_last_plan
            b_ub[3 * H : 4 * H] = -p_last_plan
            b_ub[4 * H : 5 * H] = -(e_min + e_res_all[sl])

            bounds[1 * H : 2 * H, 1] = np.where(lam_idm <= 0.0, 0.0, p_ent_max)
            bounds[2 * H : 3 * H, 1] = np.minimum(p_ent_max, p_last_plan) if use_local_ev else 0.0

            if t0 + H == n:
                max_up = e_curr + float(np.sum(np.minimum(p_lad_max, p_nap_max - p_last_plan))) * f_lad_kwh
                max_dn = e_curr - float(np.sum(np.minimum(p_ent_max, bounds[1 * H : 2 * H, 1] + bounds[2 * H : 3 * H, 1]))) * f_ent_kwh
                if (max_dn - 1e-4) <= e_end_target <= (max_up + 1e-4):
                    bounds[5 * H + (H - 1), 0] = e_end_target
                    bounds[5 * H + (H - 1), 1] = e_end_target
                else:
                    bounds[5 * H + (H - 1), 0] = e_min
                    bounds[5 * H + (H - 1), 1] = e_max
            else:
                bounds[5 * H + (H - 1), 0] = e_min
                bounds[5 * H + (H - 1), 1] = e_max

            bounds[7 * H, 0] = p_ps_max_alt
            bounds[7 * H, 1] = p_nap_max

            # Schritt A: Schnelle LP-Relaxation lösen
            x = _solve_lp_safe(c, A_ub, b_ub, A_eq, b_eq, bounds)
            used_milp = False

            # Schritt B: Falls LP-Relaxation im Zeitschritt t0 gleichzeitig lädt & entlädt -> exaktes MILP
            need_milp = (x is None) or bool(
                (x[0] > 1e-5) and ((x[H] + x[2 * H]) > 1e-5)
            )

            if need_milp:
                if H not in milp_vorlagen:
                    A_eq_m, A_ub_m = _baue_idm_milp_matrizen_vorlage(H, cfg)
                    n_vars_m = 8 * H + 1
                    c_m_buf = np.zeros(n_vars_m, dtype=float)
                    b_ub_m_buf = np.zeros(6 * H, dtype=float)
                    bnd_m_buf = np.zeros((n_vars_m, 2), dtype=float)
                    bnd_m_buf[7 * H + 1 :, 1] = 1.0
                    integ_buf = np.zeros(n_vars_m, dtype=int)
                    integ_buf[7 * H + 1] = 1
                    milp_vorlagen[H] = (A_eq_m, A_ub_m, c_m_buf, b_ub_m_buf, bnd_m_buf, integ_buf)

                A_eq_m, A_ub_m, c_m, b_ub_m, bnd_m, integ = milp_vorlagen[H]
                c_m[: 7 * H + 1] = c
                b_ub_m[: 5 * H] = b_ub
                bnd_m[: 7 * H + 1] = bounds

                x_milp = _solve_milp_safe(c_m, A_ub_m, b_ub_m, A_eq_m, b_eq, bnd_m, integ)
                if x_milp is None and (t0 + H == n):
                    bnd_m[5 * H + (H - 1), 0] = e_min
                    bnd_m[5 * H + (H - 1), 1] = e_max
                    x_milp = _solve_milp_safe(c_m, A_ub_m, b_ub_m, A_eq_m, b_eq, bnd_m, integ)

                if x_milp is not None:
                    x = x_milp
                    used_milp = True
                    milp_solves += 1
                else:
                    x = None

            if x is not None:
                p_lad_0 = max(0.0, float(x[0 * H]))
                p_ent_n_0 = max(0.0, float(x[1 * H]))
                p_ent_lp_0 = max(0.0, float(x[2 * H]))
                dp_kauf_0 = max(0.0, float(x[3 * H]))
                dp_verk_0 = max(0.0, float(x[4 * H]))

                if used_milp:
                    if float(x[7 * H + 1]) >= 0.5:
                        p_ent_n_0 = 0.0
                        p_ent_lp_0 = 0.0
                    else:
                        p_lad_0 = 0.0
                else:
                    if p_lad_0 <= 1e-5:
                        p_lad_0 = 0.0
                    elif (p_ent_n_0 + p_ent_lp_0) <= 1e-5:
                        p_ent_n_0 = 0.0
                        p_ent_lp_0 = 0.0

                e_curr = float(np.clip(e_curr + f_lad_kwh * p_lad_0 - f_ent_kwh * (p_ent_n_0 + p_ent_lp_0), e_min, e_max))
            else:
                lp_fallbacks += 1
                p_lad_0 = 0.0
                p_ent_n_0 = 0.0
                max_dis_soc = max(0.0, (e_curr - e_min) / f_ent_kwh)
                need_ps = max(0.0, p_last_real[t0] - p_ps_max_alt) if use_ps else 0.0
                p_ent_lp_0 = min(need_ps, p_ent_max, max_dis_soc, p_last_real[t0]) if use_local_ev else 0.0
                dp_net = -da_netto[t0]
                dp_kauf_0 = max(0.0, dp_net)
                dp_verk_0 = max(0.0, -dp_net)
                e_curr = float(np.clip(e_curr - p_ent_lp_0 * f_ent_kwh, e_min, e_max))

            p_netz_0 = p_last_real[t0] + p_lad_0 - p_ent_n_0 - p_ent_lp_0
            p_b_laden[t0] = p_lad_0
            p_b_entladen_netz[t0] = p_ent_n_0
            p_b_entladen_lp[t0] = p_ent_lp_0
            dp_id_kauf[t0] = dp_kauf_0
            dp_id_verkauf[t0] = dp_verk_0
            p_netz[t0] = p_netz_0
            soc_real[t0] = e_curr / cfg.e_nenn_kwh

            p_ps_max_alt = float(min(max(p_ps_max_alt, p_netz_0), p_nap_max))
            p_ps_max_verlauf[t0] = p_ps_max_alt

            if progress_callback is not None and ((t0 + 1) % cb_step == 0 or t0 + 1 == n):
                progress_callback(t0 + 1, n)

    # =========================================================================
    # 5. JAHRESAUSWERTUNG INKL. STROMPREISZUSAMMENSETZUNG (OHNE C_r)
    # =========================================================================
    p_b_entladen_ges = p_b_entladen_netz + p_b_entladen_lp

    # A) Referenzfall Ladepark OHNE Batteriespeicher
    e_last_jahr_kwh = float(np.sum(p_last_real) * dt_h)
    p_ps_ohne_kw = float(np.max(p_last_real))
    kosten_beschaffung_ohne = float(np.sum(c_beschaffung_lp * p_last_real) * dt_h)
    kosten_ap_ohne = e_last_jahr_kwh * prices.c_ap_eur_kwh
    kosten_lp_ohne = p_ps_ohne_kw * prices.c_lp_eur_kw_a
    su_ohne = prices.berechne_su_jahreskosten(e_last_jahr_kwh)
    kosten_strom_ohne_gesamt = (
        kosten_beschaffung_ohne + kosten_ap_ohne + kosten_lp_ohne + su_ohne["su_gesamt_eur"]
    )
    t_benutzung_ohne_h = e_last_jahr_kwh / p_ps_ohne_kw if p_ps_ohne_kw > 0 else 0.0

    # B) Echte Cashflow-Erlöse des BESS (C_r wird NICHT abgezogen!)
    r_dam_eur = float(np.sum(dam_eur_kwh * (p_da_entladen - p_da_laden)) * dt_h)
    r_idm_eur = float(
        np.sum(
            (idm_eur_kwh - c_ba_kwh) * dp_id_verkauf
            - (idm_eur_kwh + c_ba_kwh) * dp_id_kauf
        )
        * dt_h
    )
    p_ps_max_neu_kw = float(np.max(p_netz))
    peak_reduktion_kw = (p_ps_ohne_kw - p_ps_max_neu_kw) if use_ps else 0.0
    r_ps_eur = prices.c_lp_eur_kw_a * peak_reduktion_kw

    # Eigenversorgung Ladepark + Abgaben auf Speicherverluste
    e_ent_lp_kwh = float(np.sum(p_b_entladen_lp) * dt_h)
    e_verlust_lp_kwh = e_ent_lp_kwh * (1.0 / cfg.eta_rt - 1.0)
    e_letztverbrauch_mit_kwh = (
        e_last_jahr_kwh + (e_verlust_lp_kwh if prices.abgaben_auf_speicherverluste_vor_ort else 0.0)
    )
    su_mit = prices.berechne_su_jahreskosten(e_letztverbrauch_mit_kwh)
    kosten_ap_mit = e_letztverbrauch_mit_kwh * prices.c_ap_eur_kwh
    r_eigenversorgung_beschaffung = float(np.sum(c_beschaffung_lp * p_b_entladen_lp) * dt_h)
    mehrkosten_verlust_abgaben = (kosten_ap_mit - kosten_ap_ohne) + (
        su_mit["su_gesamt_eur"] - su_ohne["su_gesamt_eur"]
    )
    r_eigenversorgung_netto_eur = r_eigenversorgung_beschaffung - mehrkosten_verlust_abgaben

    r_ges_eur = r_dam_eur + r_idm_eur + r_ps_eur + r_eigenversorgung_netto_eur
    kosten_strom_mit_gesamt = kosten_strom_ohne_gesamt - r_ges_eur

    e_durchsatz_kwh = float(0.5 * np.sum(p_b_laden + p_b_entladen_ges) * dt_h)
    vollzyklen = e_durchsatz_kwh / cfg.e_nenn_kwh if cfg.e_nenn_kwh > 0 else 0.0
    t_benutzung_mit_h = e_last_jahr_kwh / p_ps_max_neu_kw if p_ps_max_neu_kw > 0 else 0.0

    df_res = pd.DataFrame(
        {
            "dam_eur_mwh": df_input["dam_eur_mwh"].to_numpy(dtype=float),
            "idm_eur_mwh": df_input["idm_eur_mwh"].to_numpy(dtype=float),
            "p_last_lp_kw": p_last_real,
            "p_ref_kw": p_ref_kw,
            "soc_res": soc_res,
            "p_b_da_laden_kw": p_da_laden,
            "p_b_da_entladen_kw": p_da_entladen,
            "soc_da": soc_da,
            "p_b_laden_kw": p_b_laden,
            "p_b_entladen_netz_kw": p_b_entladen_netz,
            "p_b_entladen_lp_kw": p_b_entladen_lp,
            "p_b_entladen_ges_kw": p_b_entladen_ges,
            "dp_id_kauf_kw": dp_id_kauf,
            "dp_id_verkauf_kw": dp_id_verkauf,
            "p_netz_kw": p_netz,
            "soc": soc_real,
            "p_ps_max_verlauf_kw": p_ps_max_verlauf,
        },
        index=index,
    )

    kpis: dict[str, Any] = {
        "mode": mode,
        "p_ps_start_kw": p_ps_start_eff,
        "p_ps_ohne_kw": p_ps_ohne_kw,
        "p_ps_max_neu_kw": p_ps_max_neu_kw,
        "peak_reduktion_kw": peak_reduktion_kw,
        "r_dam_eur": r_dam_eur,
        "r_idm_eur": r_idm_eur,
        "r_ps_eur": r_ps_eur,
        "r_eigenversorgung_netto_eur": r_eigenversorgung_netto_eur,
        "r_ges_eur": r_ges_eur,
        "vollzyklen": vollzyklen,
        "e_last_jahr_kwh": e_last_jahr_kwh,
        "t_benutzung_ohne_h": t_benutzung_ohne_h,
        "t_benutzung_mit_h": t_benutzung_mit_h,
        "kosten_beschaffung_ohne_eur": kosten_beschaffung_ohne,
        "kosten_ap_ohne_eur": kosten_ap_ohne,
        "kosten_lp_ohne_eur": kosten_lp_ohne,
        "kosten_su_ohne_eur": su_ohne["su_gesamt_eur"],
        "kosten_strom_ohne_gesamt_eur": kosten_strom_ohne_gesamt,
        "kosten_strom_mit_gesamt_eur": kosten_strom_mit_gesamt,
        "spez_strompreis_ohne_ct_kwh": (
            (kosten_strom_ohne_gesamt / e_last_jahr_kwh) * 100.0 if e_last_jahr_kwh > 0 else 0.0
        ),
        "spez_strompreis_mit_ct_kwh": (
            (kosten_strom_mit_gesamt / e_last_jahr_kwh) * 100.0 if e_last_jahr_kwh > 0 else 0.0
        ),
        "mehrkosten_verlust_abgaben_eur": mehrkosten_verlust_abgaben,
        "lp_fallbacks": float(lp_fallbacks),
        "milp_solves": float(milp_solves),
    }

    return df_res, kpis


# =============================================================================
# 6. PARALLELER MEHRJAHRES- & SZENARIO-SWEEP ÜBER ALLE JAHRE (GEMITTELT)
# =============================================================================

def _run_year_scenario_worker(
    args: tuple[int, float, pd.DataFrame, BatteryConfig, ElectricityPriceConfig, np.ndarray, np.ndarray, OperatingMode]
) -> tuple[int, float, pd.DataFrame, dict[str, Any]]:
    year, p_start, df_year, cfg, prices, p_ref_year, soc_res_year, mode = args
    df_res, kpis = run_simulation(
        df_input=df_year,
        p_ps_start_kw=p_start,
        cfg=cfg,
        prices=prices,
        p_ref_historisch_kw=p_ref_year,
        soc_res_precomputed=soc_res_year,
        progress_callback=None,
        mode=mode,
    )
    kpis["jahr"] = float(year)
    return year, p_start, df_res, kpis


def run_scenario_sweep(
    df_input: pd.DataFrame,
    p_ps_start_werte_kw: Iterable[float],
    cfg: BatteryConfig = BatteryConfig(),
    prices: ElectricityPriceConfig = ElectricityPriceConfig(),
    p_ref_historisch_kw: np.ndarray | None = None,
    progress_callback: Callable[[int, int, float], None] | None = None,
    parallel: bool = True,
    mode: OperatingMode = "multi_use",
) -> tuple[pd.DataFrame, pd.DataFrame, dict[float, pd.DataFrame]]:
    """
    Simuliert automatisch alle Kalenderjahre in df_input über alle Startschwellen P_PS,Start.
    - Jedes Kalenderjahr läuft separat (korrekter jährlicher RLM-Peak & 1-GWh-Staffelgrenze).
    - Rückgabe:
        1) df_summary_avg: Gemittelte Jahres-KPIs je P_PS,Start (Ø über alle Jahre)
        2) df_yearly_all:  Einzeljahres-KPIs je (P_PS,Start, Jahr)
        3) zeitreihen_dict: Gesamte 15-Min.-Zeitreihen (alle Jahre) je P_PS,Start
    """
    werte = sorted({round(float(p), 1) for p in p_ps_start_werte_kw})
    years = sorted(df_input.index.year.unique().tolist())

    p_ref_basis_all = (
        np.clip(df_input["p_last_kw"].to_numpy(dtype=float), 0.0, cfg.p_nap_max_kw)
        if p_ref_historisch_kw is None
        else np.clip(np.asarray(p_ref_historisch_kw, dtype=float), 0.0, cfg.p_nap_max_kw)
    )
    p_ref_all = berechne_quartals_referenzprofil(df_input.index, p_ref_basis_all)

    jobs: list[tuple[int, float, pd.DataFrame, BatteryConfig, ElectricityPriceConfig, np.ndarray, np.ndarray, OperatingMode]] = []
    for p_start in werte:
        soc_res_all = berechne_soc_reserve(df_input.index, p_ref_basis_all, p_start, cfg)
        for yr in years:
            mask = df_input.index.year == yr
            jobs.append((yr, p_start, df_input.loc[mask].copy(), cfg, prices, p_ref_all[mask], soc_res_all[mask], mode))

    total_jobs = len(jobs)
    yearly_kpis: list[dict[str, Any]] = []
    ts_by_scen: dict[float, dict[int, pd.DataFrame]] = {p: {} for p in werte}

    n_workers = max(1, min(total_jobs, (os.cpu_count() or 2) - 1, 8))
    use_parallel = parallel and n_workers > 1 and total_jobs > 1

    if use_parallel:
        try:
            done_cnt = 0
            with ProcessPoolExecutor(max_workers=n_workers) as executor:
                futures = [executor.submit(_run_year_scenario_worker, job) for job in jobs]
                for fut in as_completed(futures):
                    yr, p_start, df_res_y, kpis_y = fut.result()
                    yearly_kpis.append(kpis_y)
                    ts_by_scen[p_start][yr] = df_res_y
                    done_cnt += 1
                    if progress_callback is not None:
                        progress_callback(done_cnt, total_jobs, done_cnt / total_jobs)
        except Exception:
            yearly_kpis.clear()
            ts_by_scen = {p: {} for p in werte}
            use_parallel = False

    if not use_parallel:
        for idx_j, job in enumerate(jobs):
            yr, p_start, df_y, cfg_j, prices_j, p_ref_y, soc_res_y, mode_j = job

            def _cb(step: int, total: int, _i=idx_j) -> None:
                if progress_callback is not None:
                    progress_callback(_i + 1, total_jobs, (_i + step / total) / total_jobs)

            df_res_y, kpis_y = run_simulation(
                df_input=df_y,
                p_ps_start_kw=p_start,
                cfg=cfg_j,
                prices=prices_j,
                p_ref_historisch_kw=p_ref_y,
                soc_res_precomputed=soc_res_y,
                progress_callback=_cb if progress_callback is not None else None,
                mode=mode_j,
            )
            kpis_y["jahr"] = float(yr)
            yearly_kpis.append(kpis_y)
            ts_by_scen[p_start][yr] = df_res_y

    df_yearly_all = (
        pd.DataFrame(yearly_kpis)
        .sort_values(["p_ps_start_kw", "jahr"])
        .reset_index(drop=True)
    )
    df_yearly_all["jahr"] = df_yearly_all["jahr"].astype(int)

    num_cols = [
        c for c in df_yearly_all.columns
        if c not in ("p_ps_start_kw", "jahr", "mode") and pd.api.types.is_numeric_dtype(df_yearly_all[c])
    ]
    df_summary_avg = (
        df_yearly_all.groupby("p_ps_start_kw", as_index=False)[num_cols]
        .mean()
        .sort_values("p_ps_start_kw")
        .reset_index(drop=True)
    )

    zeitreihen_dict = {
        p_start: pd.concat([ts_by_scen[p_start][yr] for yr in sorted(ts_by_scen[p_start].keys())]).sort_index()
        for p_start in werte
    }

    return df_summary_avg, df_yearly_all, zeitreihen_dict


# =============================================================================
# 7. PARALLELES KONFIGURATIONS-SCREENING (STUFE 1 FÜR EXCEL-VARIANTENVERGLEICH)
# =============================================================================

def _schaetze_ps_startschwelle(
    index: pd.DatetimeIndex,
    p_last_kw: np.ndarray,
    cfg: BatteryConfig,
) -> float:
    """
    Bestimmt je Speichergröße eine tragfähige Screening-Startschwelle:
    - Leistungsseitig max. 90 % der Entladeleistung kappen
    - Energieseitig belegt die PS-Reserve max. 50 % des nutzbaren SoC-Fensters
    """
    p_max_last = float(np.max(p_last_kw))
    p_nap = cfg.p_nap_max_kw
    if p_max_last <= 1e-3:
        return round(p_nap, 1)

    p_floor = max(50.0, p_max_last - 0.90 * min(cfg.p_b_entladen_max_kw, p_nap))
    p_ceil = min(p_max_last, p_nap)
    if p_floor >= p_ceil:
        return round(p_ceil, 1)

    max_res_ziel = 0.50 * (cfg.soc_max - cfg.soc_min)
    for p_cand in np.linspace(p_floor, p_ceil, 15):
        soc_res = berechne_soc_reserve(index, p_last_kw, float(p_cand), cfg)
        if float(np.max(soc_res)) <= max_res_ziel + 1e-6:
            return round(float(p_cand), 1)
    return round(p_ceil, 1)


def _screening_worker(
    args: tuple[str, float, float, float, pd.DataFrame, BatteryConfig, ElectricityPriceConfig, OperatingMode]
) -> dict[str, float | str]:
    name, p_kw, e_kwh, p_ps_start, df_year, cfg_i, prices, mode = args
    _, kpis = run_simulation(
        df_input=df_year,
        p_ps_start_kw=p_ps_start,
        cfg=cfg_i,
        prices=prices,
        progress_callback=None,
        mode=mode,
    )
    return {
        "konfiguration": name,
        "p_leistung_kw": p_kw,
        "e_nenn_kwh": e_kwh,
        "c_rate": p_kw / e_kwh if e_kwh > 0 else 0.0,
        "p_ps_start_kw": float(kpis["p_ps_start_kw"]),
        "p_ps_ohne_kw": float(kpis["p_ps_ohne_kw"]),
        "p_ps_max_neu_kw": float(kpis["p_ps_max_neu_kw"]),
        "peak_reduktion_kw": float(kpis["peak_reduktion_kw"]),
        "r_dam_eur": float(kpis["r_dam_eur"]),
        "r_idm_eur": float(kpis["r_idm_eur"]),
        "r_ps_eur": float(kpis["r_ps_eur"]),
        "r_eigenversorgung_netto_eur": float(kpis["r_eigenversorgung_netto_eur"]),
        "r_ges_eur": float(kpis["r_ges_eur"]),
        "vollzyklen": float(kpis["vollzyklen"]),
    }


def run_config_screening(
    df_year: pd.DataFrame,
    df_configs: pd.DataFrame,
    base_cfg: BatteryConfig,
    prices: ElectricityPriceConfig,
    p_ps_mode: Literal["auto", "fix"] = "auto",
    p_ps_fix_kw: float | None = None,
    progress_callback: Callable[[int, int, float], None] | None = None,
    parallel: bool = True,
    mode: OperatingMode = "multi_use",
) -> pd.DataFrame:
    """
    Simuliert alle Kombinationen aus df_configs ('konfiguration', 'p_leistung_kw', 'e_nenn_kwh')
    parallel für ein Referenzjahr (Stufe 1 des 2-Stufen-Screenings).
    """
    p_last_clean = np.clip(df_year["p_last_kw"].to_numpy(dtype=float), 0.0, base_cfg.p_nap_max_kw)
    jobs: list[tuple[str, float, float, float, pd.DataFrame, BatteryConfig, ElectricityPriceConfig, OperatingMode]] = []

    for row in df_configs.itertuples(index=False):
        name = str(row.konfiguration)
        p_kw = float(row.p_leistung_kw)
        e_kwh = float(row.e_nenn_kwh)
        cfg_i = replace(
            base_cfg,
            e_nenn_kwh=e_kwh,
            p_b_laden_max_kw=p_kw,
            p_b_entladen_max_kw=p_kw,
        )
        if p_ps_mode == "fix" and p_ps_fix_kw is not None:
            p_ps_start = float(min(p_ps_fix_kw, cfg_i.p_nap_max_kw))
        else:
            p_ps_start = _schaetze_ps_startschwelle(df_year.index, p_last_clean, cfg_i)
        jobs.append((name, p_kw, e_kwh, p_ps_start, df_year, cfg_i, prices, mode))

    total = len(jobs)
    results: list[dict[str, float | str]] = []
    n_workers = max(1, min(total, (os.cpu_count() or 2) - 1, 10))
    use_parallel = parallel and n_workers > 1 and total > 1

    if use_parallel:
        try:
            done = 0
            with ProcessPoolExecutor(max_workers=n_workers) as executor:
                futures = [executor.submit(_screening_worker, job) for job in jobs]
                for fut in as_completed(futures):
                    results.append(fut.result())
                    done += 1
                    if progress_callback is not None:
                        progress_callback(done, total, done / total)
        except Exception:
            results.clear()
            use_parallel = False

    if not use_parallel:
        for i, job in enumerate(jobs):
            results.append(_screening_worker(job))
            if progress_callback is not None:
                progress_callback(i + 1, total, (i + 1) / total)

    return pd.DataFrame(results)

# =============================================================================
# 8. STUDIEN-MODUL: 5-MODI-VERGLEICH, 2-STUFEN-TRICHTER (A/B) & NAP-ANALYSE
# =============================================================================
import hashlib
import json
from pathlib import Path

CACHE_DIR = Path("cache")
ALL_MODES: list[OperatingMode] = ["ps_only", "dam_only", "idm_only", "dam_idm", "multi_use"]
MODE_LABELS: dict[OperatingMode, str] = {
    "ps_only": "1. Nur Peak-Shaving",
    "dam_only": "2. Nur Day-Ahead (LP)",
    "idm_only": "3. Nur Intraday (MILP)",
    "dam_idm": "4. Spotmarkt (DAM + IDM)",
    "multi_use": "5. Multi-Use (PS + DAM + IDM)",
}


def _checkpoint_path(prefix: str, key_dict: dict[str, Any]) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    digest = hashlib.md5(json.dumps(key_dict, sort_keys=True, default=str).encode()).hexdigest()[:10]
    return CACHE_DIR / f"{prefix}_{digest}.csv"


def estimate_runtime_minutes(n_configs: int, n_ps_steps: int = 1, sec_per_run: float = 22.0) -> float:
    n_workers = max(1, min(n_configs, (os.cpu_count() or 2) - 1, 10))
    return round((n_configs * max(1, n_ps_steps) * sec_per_run) / (n_workers * 60.0), 1)


def build_representative_subyear(
    df_year: pd.DataFrame,
    weeks_per_quarter: int = 1,
) -> tuple[list[pd.DataFrame], dict[str, Any]]:
    """
    Wählt je Quartal Q1–Q4 die 1–2 repräsentativsten Wochen (Last, DAM-Spread, IDM-Volatilität)
    PLUS zwingend die Kalenderwoche mit dem echten Jahres-Lastpeak P_PS,ohne.
    """
    df = df_year.sort_index()
    ws_series = df.index.normalize() - pd.to_timedelta(df.index.weekday, unit="D")
    peak_ts = df["p_last_kw"].idxmax()
    peak_week = peak_ts.normalize() - pd.Timedelta(days=peak_ts.weekday())

    rows = []
    for ws, grp in df.groupby(ws_series):
        if len(grp) < 576 and ws != peak_week:
            continue
        spread = grp["dam_eur_mwh"].resample("D").max() - grp["dam_eur_mwh"].resample("D").min()
        rows.append({
            "ws": ws,
            "q": int(grp.index[len(grp) // 2].quarter),
            "load": float(grp["p_last_kw"].mean()),
            "spread": float(spread.mean()),
            "idm_std": float(grp["idm_eur_mwh"].std()),
        })
    df_w = pd.DataFrame(rows)

    picked: list[pd.Timestamp] = [peak_week]
    for q in (1, 2, 3, 4):
        sub = df_w[df_w["q"] == q].copy()
        if sub.empty:
            continue
        for c in ("load", "spread", "idm_std"):
            sub[f"z_{c}"] = (sub[c] - sub[c].mean()) / (sub[c].std() or 1.0)
        sub["dist"] = np.sqrt(sub["z_load"] ** 2 + sub["z_spread"] ** 2 + sub["z_idm_std"] ** 2)
        in_q = [w for w in picked if w in set(sub["ws"])]
        for ws in sub.sort_values("dist")["ws"]:
            if len(in_q) >= weeks_per_quarter:
                break
            if ws not in picked:
                picked.append(ws)
                in_q.append(ws)

    picked = sorted(set(picked))
    week_dfs = [df[ws_series == ws].copy() for ws in picked]
    n_days = sum(len(w) / 96.0 for w in week_dfs)
    year_days = len(df) / 96.0
    meta = {
        "n_weeks": len(week_dfs),
        "n_days": round(n_days, 1),
        "scale_factor": year_days / max(n_days, 1.0),
        "peak_week": str(peak_week.date()),
    }
    return week_dfs, meta


def _heuristic_ps_points(p_last_year: np.ndarray, cfg: BatteryConfig, n_points: int = 1) -> list[float]:
    p_max = float(np.max(p_last_year))
    p95 = float(np.percentile(p_last_year, 95))
    p_nap = cfg.p_nap_max_kw
    p_b = min(cfg.p_b_entladen_max_kw, p_nap)
    p_mid = min(p_nap, max(p95, p_max - 0.85 * p_b))
    if n_points <= 1:
        return [round(p_mid, 1)]
    p_lo = min(p_nap, max(50.0, p_max - 0.95 * p_b))
    p_hi = min(p_nap, max(p_mid, p_max - 0.55 * p_b))
    return sorted({round(v, 1) for v in (p_lo, p_mid, p_hi)})


def _mode_worker(args: tuple[OperatingMode, pd.DataFrame, float, BatteryConfig, ElectricityPriceConfig]) -> dict[str, Any]:
    mode, df_year, p_ps, cfg, prices = args
    _, k = run_simulation(df_year, p_ps, cfg, prices, mode=mode)
    return {
        "mode": mode,
        "modus_label": MODE_LABELS[mode],
        "p_ps_start_kw": float(k["p_ps_start_kw"]),
        "p_ps_ohne_kw": float(k["p_ps_ohne_kw"]),
        "p_ps_max_neu_kw": float(k["p_ps_max_neu_kw"]),
        "peak_reduktion_kw": float(k["peak_reduktion_kw"]),
        "r_dam_eur": float(k["r_dam_eur"]),
        "r_idm_eur": float(k["r_idm_eur"]),
        "r_ps_eur": float(k["r_ps_eur"]),
        "r_eigenversorgung_netto_eur": float(k["r_eigenversorgung_netto_eur"]),
        "r_ges_eur": float(k["r_ges_eur"]),
        "vollzyklen": float(k["vollzyklen"]),
    }


def _stage_a_worker(
    args: tuple[dict[str, Any], list[pd.DataFrame], float, float, list[float], BatteryConfig, ElectricityPriceConfig, OperatingMode]
) -> dict[str, Any]:
    rec, week_dfs, scale, p_ps_ohne_jahr, ps_cands, base_cfg, prices, mode = args
    cfg_i = replace(
        base_cfg,
        e_nenn_kwh=float(rec["e_nenn_kwh"]),
        p_b_laden_max_kw=float(rec["p_leistung_kw"]),
        p_b_entladen_max_kw=float(rec["p_leistung_kw"]),
    )
    best: dict[str, Any] | None = None
    for p_ps in ps_cands:
        r_dam_s = r_idm_s = r_eig_s = zyk_s = p_max_neu = 0.0
        for df_w in week_dfs:
            _, k = run_simulation(df_w, p_ps, cfg_i, prices, mode=mode)
            r_dam_s += float(k["r_dam_eur"])
            r_idm_s += float(k["r_idm_eur"])
            r_eig_s += float(k["r_eigenversorgung_netto_eur"])
            zyk_s += float(k["vollzyklen"])
            p_max_neu = max(p_max_neu, float(k["p_ps_max_neu_kw"]))

        r_dam, r_idm, r_eig, zyk = r_dam_s * scale, r_idm_s * scale, r_eig_s * scale, zyk_s * scale
        if mode in ("ps_only", "multi_use"):
            peak_red = max(0.0, p_ps_ohne_jahr - p_max_neu)
            r_ps = peak_red * prices.c_lp_eur_kw_a
        else:
            p_max_neu, peak_red, r_ps = p_ps_ohne_jahr, 0.0, 0.0

        cand = {
            **rec,
            "p_ps_start_kw": float(p_ps),
            "p_ps_ohne_kw": p_ps_ohne_jahr,
            "p_ps_max_neu_kw": p_max_neu,
            "peak_reduktion_kw": peak_red,
            "r_dam_eur": r_dam,
            "r_idm_eur": r_idm,
            "r_ps_eur": r_ps,
            "r_eigenversorgung_netto_eur": r_eig,
            "r_ges_eur": r_dam + r_idm + r_eig + r_ps,
            "vollzyklen": zyk,
        }
        if best is None or cand["r_ges_eur"] > best["r_ges_eur"]:
            best = cand
    assert best is not None
    return best


def _stage_b_worker(
    args: tuple[dict[str, Any], pd.DataFrame, list[float], BatteryConfig, ElectricityPriceConfig, OperatingMode]
) -> dict[str, Any]:
    rec, df_year, ps_grid, base_cfg, prices, mode = args
    cfg_i = replace(
        base_cfg,
        e_nenn_kwh=float(rec["e_nenn_kwh"]),
        p_b_laden_max_kw=float(rec["p_leistung_kw"]),
        p_b_entladen_max_kw=float(rec["p_leistung_kw"]),
    )
    best: dict[str, Any] | None = None
    for p_ps in ps_grid:
        _, k = run_simulation(df_year, p_ps, cfg_i, prices, mode=mode)
        cand = {
            **rec,
            "p_ps_start_kw": float(k["p_ps_start_kw"]),
            "p_ps_ohne_kw": float(k["p_ps_ohne_kw"]),
            "p_ps_max_neu_kw": float(k["p_ps_max_neu_kw"]),
            "peak_reduktion_kw": float(k["peak_reduktion_kw"]),
            "r_dam_eur": float(k["r_dam_eur"]),
            "r_idm_eur": float(k["r_idm_eur"]),
            "r_ps_eur": float(k["r_ps_eur"]),
            "r_eigenversorgung_netto_eur": float(k["r_eigenversorgung_netto_eur"]),
            "r_ges_eur": float(k["r_ges_eur"]),
            "vollzyklen": float(k["vollzyklen"]),
        }
        if best is None or cand["r_ges_eur"] > best["r_ges_eur"]:
            best = cand
    assert best is not None
    return best


def _nap_worker(
    args: tuple[float, pd.DataFrame, float, BatteryConfig, ElectricityPriceConfig, OperatingMode]
) -> dict[str, Any]:
    s_nap_kva, df_year, p_ps_start, cfg_base, prices, mode = args
    cfg_n = replace(cfg_base, s_nap_max_kva=float(s_nap_kva))
    _, k = run_simulation(df_year, min(float(p_ps_start), cfg_n.p_nap_max_kw), cfg_n, prices, mode=mode)
    return {
        "s_nap_kva": float(s_nap_kva),
        "p_nap_kw": float(cfg_n.p_nap_max_kw),
        "p_leistung_kw": float(cfg_n.p_b_entladen_max_kw),
        "e_nenn_kwh": float(cfg_n.e_nenn_kwh),
        "c_rate_typ": "0.5C" if (cfg_n.p_b_entladen_max_kw / max(cfg_n.e_nenn_kwh, 1.0)) < 0.75 else "1C",
        "p_ps_ohne_kw": float(k["p_ps_ohne_kw"]),
        "p_ps_max_neu_kw": float(k["p_ps_max_neu_kw"]),
        "peak_reduktion_kw": float(k["peak_reduktion_kw"]),
        "r_dam_eur": float(k["r_dam_eur"]),
        "r_idm_eur": float(k["r_idm_eur"]),
        "r_ps_eur": float(k["r_ps_eur"]),
        "r_eigenversorgung_netto_eur": float(k["r_eigenversorgung_netto_eur"]),
        "r_ges_eur": float(k["r_ges_eur"]),
        "vollzyklen": float(k["vollzyklen"]),
    }


def run_mode_comparison(
    df_year: pd.DataFrame,
    p_ps_start_kw: float,
    cfg: BatteryConfig,
    prices: ElectricityPriceConfig,
    progress_callback: Callable[[int, int, float], None] | None = None,
) -> pd.DataFrame:
    """Vergleicht alle 5 Betriebsmodi parallel auf identischer Datenbasis."""
    jobs = [(m, df_year, p_ps_start_kw, cfg, prices) for m in ALL_MODES]
    n_workers = max(1, min(len(jobs), (os.cpu_count() or 2) - 1, 5))
    rows = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for i, fut in enumerate(as_completed([ex.submit(_mode_worker, j) for j in jobs]), start=1):
            rows.append(fut.result())
            if progress_callback:
                progress_callback(i, len(jobs), i / len(jobs))
    order = {m: idx for idx, m in enumerate(ALL_MODES)}
    return pd.DataFrame(rows).sort_values("mode", key=lambda s: s.map(order)).reset_index(drop=True)


def run_stage_a_screening(
    df_year: pd.DataFrame,
    df_configs: pd.DataFrame,
    base_cfg: BatteryConfig,
    prices: ElectricityPriceConfig,
    mode: OperatingMode = "multi_use",
    weeks_per_quarter: int = 1,
    n_ps_points: int = 1,
    use_checkpoint: bool = True,
    progress_callback: Callable[[int, int, float], None] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Stufe A: Paralleles Grob-Screening (Teiljahr inkl. Jahrespeak) mit Checkpoint-CSV."""
    week_dfs, meta = build_representative_subyear(df_year, weeks_per_quarter=weeks_per_quarter)
    p_last_yr = np.clip(df_year["p_last_kw"].to_numpy(dtype=float), 0.0, base_cfg.p_nap_max_kw)
    p_ps_ohne_jahr = float(p_last_yr.max())

    cp_file = _checkpoint_path("stage_a", {
        "y": int(df_year.index[0].year), "n": len(df_year), "m": mode, "wpq": weeks_per_quarter,
        "nps": n_ps_points, "snap": base_cfg.s_nap_max_kva, "eta": base_cfg.eta_rt,
        "clp": prices.c_lp_eur_kw_a, "cfix": prices.c_beschaffung_fix_ct_kwh,
    })
    cached = pd.read_csv(cp_file) if (use_checkpoint and cp_file.exists()) else pd.DataFrame()
    done_names = set(cached["konfiguration"].astype(str)) if not cached.empty else set()

    jobs = []
    for rec in df_configs.to_dict(orient="records"):
        if str(rec["konfiguration"]) in done_names:
            continue
        cfg_tmp = replace(base_cfg, e_nenn_kwh=float(rec["e_nenn_kwh"]), p_b_laden_max_kw=float(rec["p_leistung_kw"]), p_b_entladen_max_kw=float(rec["p_leistung_kw"]))
        ps_cands = _heuristic_ps_points(p_last_yr, cfg_tmp, n_ps_points) if mode in ("ps_only", "multi_use") else [base_cfg.p_nap_max_kw]
        jobs.append((rec, week_dfs, meta["scale_factor"], p_ps_ohne_jahr, ps_cands, base_cfg, prices, mode))

    total, done = len(df_configs), len(done_names)
    if progress_callback and done > 0:
        progress_callback(done, total, done / max(total, 1))

    new_rows = []
    if jobs:
        n_workers = max(1, min(len(jobs), (os.cpu_count() or 2) - 1, 10))
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for fut in as_completed([ex.submit(_stage_a_worker, j) for j in jobs]):
                row = fut.result()
                new_rows.append(row)
                done += 1
                if use_checkpoint:
                    pd.DataFrame([row]).to_csv(cp_file, mode="a", header=not cp_file.exists(), index=False)
                if progress_callback:
                    progress_callback(done, total, done / max(total, 1))

    df_all = pd.concat([cached, pd.DataFrame(new_rows)], ignore_index=True) if new_rows else cached
    df_all = df_all.drop_duplicates(subset=["konfiguration"], keep="last").reset_index(drop=True)
    return df_all, meta


def run_stage_b_refinement(
    df_year: pd.DataFrame,
    df_selected_configs: pd.DataFrame,
    base_cfg: BatteryConfig,
    prices: ElectricityPriceConfig,
    mode: OperatingMode = "multi_use",
    n_ps_sweep_steps: int = 5,
    use_checkpoint: bool = True,
    progress_callback: Callable[[int, int, float], None] | None = None,
) -> pd.DataFrame:
    """Stufe B: Exakte Volljahres-Optimierung (35.040 Intervalle) + feiner PS-Sweep."""
    p_max = float(np.clip(df_year["p_last_kw"].to_numpy(dtype=float), 0.0, base_cfg.p_nap_max_kw).max())
    cp_file = _checkpoint_path("stage_b", {
        "y": int(df_year.index[0].year), "n": len(df_year), "m": mode, "st": n_ps_sweep_steps,
        "snap": base_cfg.s_nap_max_kva, "eta": base_cfg.eta_rt,
        "clp": prices.c_lp_eur_kw_a, "cfix": prices.c_beschaffung_fix_ct_kwh,
    })
    cached = pd.read_csv(cp_file) if (use_checkpoint and cp_file.exists()) else pd.DataFrame()
    done_names = set(cached["konfiguration"].astype(str)) if not cached.empty else set()

    jobs = []
    for rec in df_selected_configs.to_dict(orient="records"):
        if str(rec["konfiguration"]) in done_names:
            continue
        if mode in ("ps_only", "multi_use"):
            p_lo = max(50.0, p_max - 0.95 * min(float(rec["p_leistung_kw"]), base_cfg.p_nap_max_kw))
            p_hi = min(p_max, base_cfg.p_nap_max_kw)
            ps_grid = sorted({round(float(v), 1) for v in np.linspace(p_lo, p_hi, max(1, n_ps_sweep_steps))})
        else:
            ps_grid = [base_cfg.p_nap_max_kw]
        jobs.append((rec, df_year, ps_grid, base_cfg, prices, mode))

    sel_names = set(df_selected_configs["konfiguration"].astype(str))
    done, total = len(sel_names & done_names), len(sel_names)
    if progress_callback and done > 0:
        progress_callback(done, total, done / max(total, 1))

    new_rows = []
    if jobs:
        n_workers = max(1, min(len(jobs), (os.cpu_count() or 2) - 1, 10))
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for fut in as_completed([ex.submit(_stage_b_worker, j) for j in jobs]):
                row = fut.result()
                new_rows.append(row)
                done += 1
                if use_checkpoint:
                    pd.DataFrame([row]).to_csv(cp_file, mode="a", header=not cp_file.exists(), index=False)
                if progress_callback:
                    progress_callback(done, total, done / max(total, 1))

    df_all = pd.concat([cached, pd.DataFrame(new_rows)], ignore_index=True) if new_rows else cached
    return df_all[df_all["konfiguration"].astype(str).isin(sel_names)].drop_duplicates(subset=["konfiguration"], keep="last").reset_index(drop=True)


def run_nap_analysis(
    df_year: pd.DataFrame,
    cfg_storage: BatteryConfig,
    prices: ElectricityPriceConfig,
    p_ps_start_kw: float,
    s_nap_values_kva: list[float],
    mode: OperatingMode = "multi_use",
    progress_callback: Callable[[int, int, float], None] | None = None,
) -> pd.DataFrame:
    """Variiert S*_NAP parallel über ein vorgegebenes Raster."""
    jobs = [(float(s), df_year, p_ps_start_kw, cfg_storage, prices, mode) for s in s_nap_values_kva]
    n_workers = max(1, min(len(jobs), (os.cpu_count() or 2) - 1, 10))
    rows = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for i, fut in enumerate(as_completed([ex.submit(_nap_worker, j) for j in jobs]), start=1):
            rows.append(fut.result())
            if progress_callback:
                progress_callback(i, len(jobs), i / len(jobs))
    return pd.DataFrame(rows).sort_values("s_nap_kva").reset_index(drop=True)

def berechne_dam_standalone_benchmark(
    df_year: pd.DataFrame,
    cfg: BatteryConfig,
    prices: ElectricityPriceConfig,
) -> dict[str, float]:
    """
    Theoretisch maximaler Day-Ahead-Erlös am NAP OHNE EV-Lastgang
    (Standalone-Referenz: P_Last = 0, SoC_res = 0, volle NAP-Leistung verfügbar).
    """
    index = df_year.index
    n = len(index)
    dam_eur_kwh = df_year["dam_eur_mwh"].to_numpy(dtype=float) / 1000.0
    zeros = np.zeros(n, dtype=float)

    p_lad, p_ent, _ = optimiere_dam_fahrplan(
        index=index,
        dam_eur_kwh=dam_eur_kwh,
        p_ref_kw=zeros,
        soc_res=zeros,
        cfg=cfg,
        prices=prices,
        p_ref_ent_kw=zeros,
    )
    dt_h = cfg.dt_h
    r_dam_max_eur = float(np.sum(dam_eur_kwh * (p_ent - p_lad)) * dt_h)
    e_durchsatz_kwh = float(0.5 * np.sum(p_lad + p_ent) * dt_h)
    vollzyklen_max = (e_durchsatz_kwh / cfg.e_nenn_kwh) if cfg.e_nenn_kwh > 0 else 0.0

    return {
        "r_dam_max_eur": r_dam_max_eur,
        "vollzyklen_max": vollzyklen_max,
    }

