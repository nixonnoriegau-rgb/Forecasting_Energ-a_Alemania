import numpy as np
import pandas as pd
def load(DATA_PATH):
    # 1. Carga y selección exclusiva de variables solares
    df = pd.read_csv(DATA_PATH)
    
    required = [
        "ds_utc",
        "DE_solar_generation_actual",
        "DE_solar_capacity",
        "DE_solar_profile",
    ]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Faltan columnas requeridas: {missing_cols}")
    
    solar = df[required].copy()
    solar["ds_utc"] = pd.to_datetime(solar["ds_utc"], utc=True, errors="coerce")
    solar = solar.dropna(subset=["ds_utc"]).sort_values("ds_utc").set_index("ds_utc")
    
    # Convertir a hora local alemana para clasificar correctamente día/noche y horario de verano.
    local_time = pd.Series(solar.index.tz_convert("Europe/Berlin"), index=solar.index)
    solar["local_month"] = local_time.dt.month
    solar["local_hour"] = local_time.dt.hour
    
    # Ventana solar conservadora aproximada por mes (hora local).
    # Las horas fuera de esta ventana se consideran noche: generación física = 0 MW.
    # Los faltantes dentro de la ventana diurna NO se convierten en cero.
    daylight_start = {1:8, 2:7, 3:6, 4:5, 5:4, 6:4, 7:4, 8:5, 9:6, 10:7, 11:7, 12:8}
    daylight_end   = {1:16,2:17,3:18,4:20,5:21,6:22,7:22,8:21,9:20,10:18,11:17,12:16}
    start_by_month = solar["local_month"].map(daylight_start)
    end_by_month = solar["local_month"].map(daylight_end)
    is_night = (solar["local_hour"] < start_by_month) | (solar["local_hour"] >= end_by_month)
    solar["night_missing_filled"] = solar["DE_solar_generation_actual"].isna() & is_night
    solar["daytime_missing"] = solar["DE_solar_generation_actual"].isna() & (~is_night)
    solar["generation_clean_mw"] = solar["DE_solar_generation_actual"].copy()
    solar.loc[solar["night_missing_filled"], "generation_clean_mw"] = 0.0
    
    
    # Imputación causal de rachas diurnas de dos o más horas.
    missing = solar["daytime_missing"]
    adjacent = solar.index.to_series().diff().eq(pd.Timedelta(hours=1))
    consecutive = missing & ((missing.shift(1, fill_value=False) & adjacent) | (missing.shift(-1, fill_value=False) & adjacent.shift(-1, fill_value=False)))
    solar["day_hours_imputed"] = False
    for stamp in solar.index[consecutive]:
        row = solar.loc[stamp]
        eligible = (solar.index < stamp) & (~is_night) & (solar["local_month"] == row.local_month) & (solar["local_hour"] == row.local_hour)
        historical = solar.loc[eligible, "DE_solar_generation_actual"].dropna()
        if not historical.empty:
            solar.loc[stamp, "generation_clean_mw"] = historical.median()
            solar.loc[stamp, "day_hours_imputed"] = True
    audit = solar.loc[missing, ["local_month", "local_hour", "generation_clean_mw", "day_hours_imputed"]].copy()
    audit["consecutive"] = consecutive.loc[missing]
    monthly_day_filled = solar["day_hours_imputed"].resample("MS").sum()
    # 3. Agregación mensual y control de cobertura diurna
    
    hourly_gen = solar["generation_clean_mw"]
    monthly_energy = hourly_gen.resample("MS").sum(min_count=1)
    monthly_count_observed = solar["DE_solar_generation_actual"].resample("MS").count()
    monthly_night_filled = solar["night_missing_filled"].resample("MS").sum()
    
    # Cobertura de información en horas potencialmente diurnas:
    # solo se evalúan horas dentro de la ventana solar aproximada, no la noche.
    day_mask = ~is_night
    day_expected = pd.Series(day_mask.astype(int), index=solar.index).resample("MS").sum()
    day_observed = (
        solar["DE_solar_generation_actual"].notna() & day_mask
    ).astype(int).resample("MS").sum()
    
    monthly_capacity = solar["DE_solar_capacity"].resample("MS").last()
    monthly_profile = solar["DE_solar_profile"].resample("MS").mean()
    
    monthly = pd.DataFrame({
        "energy_mwh": monthly_energy,
        "hours_observed": monthly_count_observed,
        "night_hours_imputed": monthly_night_filled,
        "day_hours_imputed": monthly_day_filled,
        "day_hours_observed": day_observed,
        "day_hours_expected": day_expected,
        "capacity_mw": monthly_capacity,
        "profile_mean": monthly_profile,
    })
    monthly["coverage"] = monthly["day_hours_observed"] / monthly["day_hours_expected"].replace(0, np.nan)
    
    # Se descarta diciembre de 2014 por ser mes parcial y se exige cobertura diurna >=95%.
    monthly = monthly.loc["2015-01-01":].copy()
    monthly = monthly[monthly["coverage"] >= 0.95].copy()
    y = monthly["energy_mwh"].astype(float)
    
    assert y.index.equals(pd.date_range(y.index[0],y.index[-1],freq="MS"))
    monthly.attrs["imputation_audit"] = audit
    return y, monthly
