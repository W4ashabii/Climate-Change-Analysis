import numpy as np
import pandas as pd

# ==========================================================
# 1) LOAD BOTH CSV FILES
# ==========================================================
climate_path = "GlobalLandTemperaturesByCountry.csv"
owid_path = "owid-co2-data.csv"

climate_df = pd.read_csv(climate_path)
owid_df = pd.read_csv(owid_path)


# ==========================================================
# 2) SHARED CLEANING HELPERS
# ==========================================================
# Map known country name variants to one standard name.
country_name_map = {
    "Burma": "Myanmar",
    "United States": "United States of America",
    "US": "United States of America",
    "U.S.A.": "United States of America",
    "USA": "United States of America",
    "UK": "United Kingdom",
    "Russian Federation": "Russia",
    "Viet Nam": "Vietnam",
    "Congo (Democratic Republic Of The)": "Democratic Republic of Congo",
}

# Common non-country rows to remove from both datasets.
non_country_rows = {
    "World",
    "Africa",
    "Asia",
    "Europe",
    "North America",
    "South America",
    "Oceania",
    "Antarctica",
    "European Union (27)",
    "European Union (28)",
    "EU-27",
    "EU-28",
    "High-income countries",
    "Upper-middle-income countries",
    "Lower-middle-income countries",
    "Low-income countries",
    "International transport",
}


def standardize_country_series(series):
    # Clean spaces and apply consistent replacement rules.
    clean_series = series.astype(str).str.strip()
    clean_series = clean_series.replace(country_name_map)
    return clean_series


# ==========================================================
# 3) CLEAN CLIMATE FILE
# ==========================================================
# Keep only the columns needed from climate data.
climate_df = climate_df[["dt", "Country", "AverageTemperature"]].copy()

# Convert dt to datetime and extract Year as integer.
climate_df["dt"] = pd.to_datetime(climate_df["dt"], errors="coerce")
climate_df["Year"] = climate_df["dt"].dt.year

# Drop rows where key fields or temperature are missing.
climate_df = climate_df.dropna(subset=["Country", "Year", "AverageTemperature"])

# Standardize country names and remove non-country rows.
climate_df["Country"] = standardize_country_series(climate_df["Country"])
climate_df = climate_df[~climate_df["Country"].isin(non_country_rows)].copy()

# Convert Year to integer for clean merging.
climate_df["Year"] = climate_df["Year"].astype(int)

# Aggregate to one row per Country-Year using mean temperature.
climate_df = (
    climate_df.groupby(["Country", "Year"], as_index=False)["AverageTemperature"]
    .mean()
    .sort_values(["Country", "Year"])
)


# ==========================================================
# 4) CLEAN OWID FILE
# ==========================================================
# Keep only required columns from OWID file.
owid_keep_cols = [
    "country",
    "year",
    "population",
    "gdp",
    "co2",
    "co2_per_capita",
    "gdp_per_capita",
]

# Reindex adds any missing required columns as NaN automatically.
owid_df = owid_df.reindex(columns=owid_keep_cols).copy()

# Rename country/year columns for merge compatibility.
owid_df = owid_df.rename(columns={"country": "Country", "year": "Year"})

# Standardize country names and remove non-country rows.
owid_df["Country"] = standardize_country_series(owid_df["Country"])
owid_df = owid_df[~owid_df["Country"].isin(non_country_rows)].copy()

# Drop rows where all three core economic fields are missing.
owid_df = owid_df.dropna(subset=["gdp", "population", "co2"], how="all")

# Ensure Year is numeric integer.
owid_df["Year"] = pd.to_numeric(owid_df["Year"], errors="coerce")
owid_df = owid_df.dropna(subset=["Year"])
owid_df["Year"] = owid_df["Year"].astype(int)

# Aggregate OWID to one row per Country-Year to avoid duplicate merge keys.
owid_df = (
    owid_df.groupby(["Country", "Year"], as_index=False)[
        ["population", "gdp", "co2", "co2_per_capita", "gdp_per_capita"]
    ]
    .mean()
    .sort_values(["Country", "Year"])
)


# ==========================================================
# 5) MERGE ON COUNTRY + YEAR (LEFT JOIN FROM CLIMATE)
# ==========================================================
final_df = climate_df.merge(owid_df, on=["Country", "Year"], how="left")


# ==========================================================
# 6) FEATURE ENGINEERING
# ==========================================================
# Sort by Country and Year before time-based calculations.
final_df = final_df.sort_values(["Country", "Year"]).copy()

# Decade label (example: 1994 -> "1990s").
final_df["Decade"] = ((final_df["Year"] // 10) * 10).astype(str) + "s"

# Year-over-year temperature change per country.
final_df["Temp_Change_YoY"] = final_df.groupby("Country")["AverageTemperature"].transform(
    lambda s: s.diff()
)

# 3-year rolling average temperature per country.
final_df["Temp_RollingAvg_3Y"] = final_df.groupby("Country")["AverageTemperature"].transform(
    lambda s: s.rolling(window=3, min_periods=1).mean()
)

# Temperature anomaly = yearly temp minus each country's all-time mean temp.
final_df["Temp_Anomaly"] = (
    final_df["AverageTemperature"]
    - final_df.groupby("Country")["AverageTemperature"].transform("mean")
)

# GDP per capita: use OWID value first, then fill missing with gdp/population.
final_df["GDP_per_Capita"] = final_df["gdp_per_capita"]
gdp_pc_fallback = pd.Series(
    np.where(
    final_df["population"].notna() & (final_df["population"] != 0),
    final_df["gdp"] / final_df["population"],
    np.nan,
)
,
    index=final_df.index,
)
final_df["GDP_per_Capita"] = final_df["GDP_per_Capita"].fillna(gdp_pc_fallback)

# Emissions per person = co2/population.
final_df["Emissions_per_Person"] = np.where(
    final_df["population"].notna() & (final_df["population"] != 0),
    final_df["co2"] / final_df["population"],
    np.nan,
)

# GDP growth rate (% change) per country per year.
final_df["GDP_Growth_Rate"] = final_df.groupby("Country")["gdp"].transform(
    lambda s: s.pct_change(fill_method=None) * 100
)


# ==========================================================
# 7) VALIDATION OUTPUTS
# ==========================================================
# Print final dataframe shape.
print("Final dataframe shape:", final_df.shape)

# Print duplicate count for Country+Year (must be zero).
duplicate_count = final_df.duplicated(subset=["Country", "Year"]).sum()
print("Duplicate Country+Year rows:", int(duplicate_count))

# Print missing values per column.
print("\nMissing values per column:")
print(final_df.isna().sum())

# Print first 10 rows.
print("\nFirst 10 rows:")
print(final_df.head(10))


# ==========================================================
# 8) EXPORT FINAL DATASET
# ==========================================================
final_df.to_csv("final_country_year_dataset.csv", index=False)
print("\nSaved file: final_country_year_dataset.csv")
