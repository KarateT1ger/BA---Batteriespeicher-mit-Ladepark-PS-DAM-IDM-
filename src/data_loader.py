from __future__ import annotations

import re
from typing import Any, List

import pandas as pd



# ==============================================================================
# ZENTRALE DATEIPFADE
# ==============================================================================
DA_PRICE_FILES: List[str] = [
    "data/Grosshandelspreise_23_15min.xlsx",
    "data/Grosshandelspreise_24_15min.xlsx",
    "data/Grosshandelspreise_25_15min.xlsx",
]

ID_PRICE_FILES: List[str] = [
    "data/intraday_23.xlsx",
    "data/intraday_24.xlsx",
    "data/intraday_25.xlsx",
]

LOAD_FILES: dict[str, str] = {
    "Standard-Lastgang (simuliert)": "data/simulierter_lastgang_ladepark_15min.xlsx",
    "Erhöhter Lastgang (simuliert)": "data/simuliert_erhoeht_test.xlsx",
}

CONFIG_EXCEL_FILE: str = "data/batteriekonfiguration_socomec_sunsys.xlsx"


# ==============================================================================
# HILFSFUNKTIONEN
# ==============================================================================
def _localize_berlin(ts_series: pd.Series) -> pd.Series:
    """Wandelt Zeitstempel sicher in Europe/Berlin um – auch bei Zeitumstellung."""
    is_dst = ~ts_series.duplicated(keep="first")
    return ts_series.dt.tz_localize("Europe/Berlin", ambiguous=is_dst, nonexistent="shift_forward")


def _to_float_series(series: pd.Series) -> pd.Series:
    """Konvertiert Zahlenreihen robust (deutsches Komma, Tausenderpunkte & englisches Punkt-Format)."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    cleaned = series.astype(str).str.strip()
    has_comma = cleaned.str.contains(",", regex=False)
    cleaned = cleaned.where(
        ~has_comma,
        cleaned.str.replace(".", "", regex=False).str.replace(",", ".", regex=False),
    )
    return pd.to_numeric(cleaned, errors="coerce")


# ==============================================================================
# 1. MARKTPREISE & LASTGANG LADEN
# ==============================================================================
def load_and_prepare_data(
    da_price_filepaths: List[str] = DA_PRICE_FILES,
    id_price_filepaths: List[str] = ID_PRICE_FILES,
    load_filepath: str = next(iter(LOAD_FILES.values())),
) -> pd.DataFrame:
    """
    Lädt Day-Ahead-Preise, Intraday-15-Min-Durchschnittspreise (2023–2025)
    und projiziert den einjährigen Referenz-Lastgang kalendergenau auf alle Jahre.
    """
    da_price_col = "Deutschland/Luxemburg [€/MWh]"
    id_time_col = "Zeitstempel"
    id_price_col = "Intraday_Durchschnittspreis (EUR/MWh)"

    # 1. Day-Ahead-Preisdateien (2023–2025) -> Master-Zeitachse (Intervallbeginn)
    da_dfs = []
    for path in da_price_filepaths:
        df_temp = pd.read_excel(path)
        df_temp.columns = [str(c).strip() for c in df_temp.columns]
        ts_temp = pd.to_datetime(df_temp["Datum von"], dayfirst=True)
        df_temp["timestamp"] = _localize_berlin(ts_temp)
        df_temp["price_da_eur_kwh"] = _to_float_series(df_temp[da_price_col]) / 1000.0
        da_dfs.append(df_temp[["timestamp", "price_da_eur_kwh"]].set_index("timestamp"))

    df_combined = pd.concat(da_dfs)
    df_combined = df_combined[~df_combined.index.duplicated(keep="first")].sort_index()

    # 2. Intraday-Preisdateien (2023–2025)
    id_dfs = []
    for path in id_price_filepaths:
        df_id = pd.read_excel(path)
        df_id.columns = [str(c).strip() for c in df_id.columns]
        ts_raw = pd.to_datetime(df_id[id_time_col], dayfirst=True)
        ts_loc = _localize_berlin(ts_raw)

        # Automatische Prüfung auf Intervallende-Konvention (01.01. 00:15 -> -15 Min.)
        first_ts = ts_loc.iloc[0]
        if first_ts.month == 1 and first_ts.day == 1 and first_ts.hour == 0 and first_ts.minute == 15:
            ts_loc = ts_loc - pd.Timedelta(minutes=15)
            print(f"Hinweis ({path}): Zeitstempel als Intervallende (00:15) erkannt -> um -15 Min. verschoben.")

        df_id["timestamp"] = ts_loc
        df_id["price_id_eur_kwh"] = _to_float_series(df_id[id_price_col]) / 1000.0
        id_dfs.append(df_id[["timestamp", "price_id_eur_kwh"]].set_index("timestamp"))

    df_id_all = pd.concat(id_dfs)
    df_id_all = df_id_all[~df_id_all.index.duplicated(keep="first")].sort_index()
    df_combined["price_id_eur_kwh"] = df_id_all["price_id_eur_kwh"].reindex(df_combined.index)

    # 3. Referenz-Lastgang einlesen und kalendergenau abbilden
    df_load = pd.read_excel(load_filepath)
    df_load.columns = [str(c).strip() for c in df_load.columns]
    ts_load = pd.to_datetime(df_load["timestamp"], dayfirst=True)
    df_load["timestamp"] = _localize_berlin(ts_load)
    df_load["p_load_kw"] = _to_float_series(df_load["P_Gesamt_kW"])
    df_load = df_load[["timestamp", "p_load_kw"]].set_index("timestamp")

    load_profile = df_load.groupby(
        [df_load.index.month, df_load.index.day, df_load.index.hour, df_load.index.minute]
    )["p_load_kw"].mean()

    mapped_days = df_combined.index.day.where(
        ~((df_combined.index.month == 2) & (df_combined.index.day == 29)), 28
    )
    lookup_keys = pd.MultiIndex.from_arrays(
        [df_combined.index.month, mapped_days, df_combined.index.hour, df_combined.index.minute]
    )
    df_combined["p_load_kw"] = load_profile.reindex(lookup_keys).values

    # 4. Einzelne Lücken interpolieren (und Randwerte auffüllen)
    missing = int(df_combined.isna().sum().sum())
    if missing > 0:
        print(f"Hinweis: {missing} fehlende Einzelwerte wurden linear interpoliert.")
        df_combined = df_combined.interpolate(method="linear").bfill().ffill()

    df_combined["price_eur_kwh"] = df_combined["price_da_eur_kwh"]
    return df_combined


def load_model_timeseries(load_label: str) -> pd.DataFrame:
    """
    Lädt Marktpreise und gewählten Lastgang und liefert direkt das fertige
    Modell-DataFrame ['dam_eur_mwh', 'idm_eur_mwh', 'p_last_kw'] (2023–2025, tz-naive).
    """
    if load_label not in LOAD_FILES:
        raise KeyError(f"Unbekannter Lastgang '{load_label}'. Verfügbar: {list(LOAD_FILES.keys())}")

    df_raw = load_and_prepare_data(DA_PRICE_FILES, ID_PRICE_FILES, LOAD_FILES[load_label])

    idx = pd.DatetimeIndex(df_raw.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)

    df_model = pd.DataFrame(
        {
            "dam_eur_mwh": (df_raw["price_da_eur_kwh"] * 1000.0).ffill().bfill().to_numpy(dtype=float),
            "idm_eur_mwh": (df_raw["price_id_eur_kwh"] * 1000.0).ffill().bfill().to_numpy(dtype=float),
            "p_last_kw": df_raw["p_load_kw"].fillna(0.0).clip(lower=0.0).to_numpy(dtype=float),
        },
        index=idx,
    )
    df_model = df_model.sort_index()
    df_model = df_model[~df_model.index.duplicated(keep="first")]
    return df_model.loc["2023":"2025"]


# ==============================================================================
# 2. SPEICHERKONFIGURATIONEN AUS EXCEL LADEN
# ==============================================================================
def load_storage_configurations(
    source: Any = CONFIG_EXCEL_FILE,
    cos_phi: float = 0.95,
) -> pd.DataFrame:
    """
    Liest Socomec SUNSYS HES L Excel (Pfad oder Upload):
    'Name der Kombination', 'Leistung' [kVA], 'Kapazität' [kWh].
    Rechnet kVA -> kW via cos_phi um und extrahiert C-CAB, B-CAB & 0.5C/1C per Regex.
    """
    df_raw = pd.read_excel(source)
    col_map = {str(c).strip().lower(): c for c in df_raw.columns}

    def _find_col(exact: str, fallback_key: str) -> str:
        if exact in col_map:
            return col_map[exact]
        for k, orig in col_map.items():
            if fallback_key in k:
                return orig
        raise KeyError(f"Spalte '{exact}' nicht in der Excel-Datei gefunden.")

    c_name = _find_col("name der kombination", "name")
    c_s = _find_col("leistung", "leistung")
    c_e = _find_col("kapazität", "kapazit")

    names = df_raw[c_name].astype(str).str.strip()
    s_kva = _to_float_series(df_raw[c_s])
    e_kwh = _to_float_series(df_raw[c_e])

    n_c_cabs, n_b_cabs, c_types = [], [], []
    for name, s_val, e_val in zip(names, s_kva, e_kwh):
        m_c = re.search(r"(\d+)\s*C[-\s]?CAB", name, flags=re.IGNORECASE)
        m_b = re.search(r"(\d+)\s*B[-\s]?CAB", name, flags=re.IGNORECASE)
        m_rate = re.search(r"(0[.,]5|1(?:[.,]0)?)\s*C(?!\s*[-\s]?CAB)", name, flags=re.IGNORECASE)

        n_c_cabs.append(int(m_c.group(1)) if m_c else None)
        n_b_cabs.append(int(m_b.group(1)) if m_b else None)

        if m_rate:
            c_types.append("0.5C" if float(m_rate.group(1).replace(",", ".")) < 0.75 else "1C")
        elif pd.notna(s_val) and pd.notna(e_val) and e_val > 0:
            c_types.append("0.5C" if (s_val / e_val) < 0.75 else "1C")
        else:
            c_types.append("Unbekannt")

    df_out = pd.DataFrame(
        {
            "konfiguration": names,
            "s_leistung_kva": s_kva,
            "p_leistung_kw": (s_kva * float(cos_phi)).round(2),
            "e_nenn_kwh": e_kwh,
            "n_c_cab": n_c_cabs,
            "n_b_cab": n_b_cabs,
            "c_rate_typ": c_types,
        }
    )
    df_out = df_out.dropna(subset=["s_leistung_kva", "e_nenn_kwh"])
    df_out = df_out[(df_out["s_leistung_kva"] > 0) & (df_out["e_nenn_kwh"] > 0)].reset_index(drop=True)
    df_out["s_leistung_kva"] = df_out["s_leistung_kva"].round(0).astype(int)
    df_out["e_nenn_kwh"] = df_out["e_nenn_kwh"].round(0).astype(int)
    return df_out


# ==============================================================================
# 3. DIREKTTEST
# ==============================================================================
if __name__ == "__main__":
    df_ts = load_model_timeseries(next(iter(LOAD_FILES)))
    print(f"Zeitreihen geladen: {len(df_ts)} Zeilen ({df_ts.index.min()} bis {df_ts.index.max()})")
    print(df_ts.head())

    df_cfg = load_storage_configurations()
    print(f"\nSpeicherkonfigurationen geladen: {len(df_cfg)} Kombinationen aus {CONFIG_EXCEL_FILE}")
    print(df_cfg.head())
