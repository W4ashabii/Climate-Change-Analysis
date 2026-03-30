import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ----------------------------------------------------------
# Load dataset
# ----------------------------------------------------------
df = pd.read_csv("final_country_year_dataset.csv")
df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
df = df.dropna(subset=["Country", "Year"]).copy()
df["Year"] = df["Year"].astype(int)

# If uncertainty is missing from final dataset, rebuild it from climate source and merge.
if "AverageTemperatureUncertainty" not in df.columns:
    climate_raw = pd.read_csv("GlobalLandTemperaturesByCountry.csv")
    climate_raw["dt"] = pd.to_datetime(climate_raw["dt"], errors="coerce")
    climate_raw["Year"] = climate_raw["dt"].dt.year
    climate_raw["Country"] = climate_raw["Country"].astype(str).str.strip()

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
    non_country_rows = {
        "World",
        "Africa",
        "Asia",
        "Europe",
        "North America",
        "South America",
        "Oceania",
        "Antarctica",
    }

    climate_raw["Country"] = climate_raw["Country"].replace(country_name_map)
    climate_raw = climate_raw[~climate_raw["Country"].isin(non_country_rows)].copy()
    climate_raw = climate_raw.dropna(subset=["Country", "Year", "AverageTemperatureUncertainty"])
    climate_raw["Year"] = climate_raw["Year"].astype(int)

    uncertainty_country_year = (
        climate_raw.groupby(["Country", "Year"], as_index=False)["AverageTemperatureUncertainty"]
        .mean()
    )
    df = df.merge(uncertainty_country_year, on=["Country", "Year"], how="left")


"""
## Rubric Link: Geospatial Visualization
This interactive choropleth supports the geospatial requirement by showing how temperature varies by country over time.
The year slider allows temporal exploration and helps identify where and when warming intensifies.
"""
# 1) INTERACTIVE CHOROPLETH MAP with year slider
choropleth_df = df[["Country", "Year", "AverageTemperature"]].dropna().copy()
choropleth_df = (
    choropleth_df.groupby(["Country", "Year"], as_index=False)["AverageTemperature"].mean()
)

fig1 = px.choropleth(
    choropleth_df,
    locations="Country",
    locationmode="country names",
    color="AverageTemperature",
    animation_frame="Year",
    color_continuous_scale="RdYlBu_r",
    title="World Average Temperature by Country Over Time",
    labels={"AverageTemperature": "Average Temperature", "Country": "Country"},
)
fig1.update_layout(legend_title_text="Temperature")
fig1.write_html("advanced1_choropleth.html")


"""
## Rubric Link: Faceted / Small Multiples
This faceted chart compares temperature trends across nine important countries using a consistent metric.
Small multiples make country-level differences easier to compare without overlap from too many lines in one panel.
"""
# 2) INTERACTIVE FACETED CHART for 9 countries
requested_countries = [
    "USA",
    "China",
    "India",
    "Brazil",
    "Russia",
    "Germany",
    "Australia",
    "Nigeria",
    "Nepal",
]

# Map requested names to names used in this dataset.
country_alias = {
    "USA": "United States of America",
}
resolved_countries = [country_alias.get(c, c) for c in requested_countries]

facet_df = df[["Country", "Year", "Temp_RollingAvg_3Y"]].dropna().copy()
facet_df = facet_df[facet_df["Country"].isin(resolved_countries)]

fig2 = px.line(
    facet_df,
    x="Year",
    y="Temp_RollingAvg_3Y",
    color="Country",
    facet_col="Country",
    facet_col_wrap=3,
    title="Country-Level Smoothed Temperature Trends (9 Countries)",
    labels={"Temp_RollingAvg_3Y": "Temp Rolling Avg (3Y)", "Year": "Year"},
)
fig2.update_layout(showlegend=True, legend_title_text="Country")
fig2.write_html("advanced2_faceted.html")


"""
## Rubric Link: Multi-layer Visualization
This chart combines two indicators in one view: global mean CO2 emissions and global mean temperature.
The dual-axis layered design supports richer interpretation of climate-economy dynamics than separate charts.
"""
# 3) MULTI-LAYER CHART with dual y-axis
multi_df = df[["Year", "co2", "AverageTemperature"]].dropna().copy()
multi_df = (
    multi_df.groupby("Year", as_index=False)
    .agg(Global_Mean_CO2=("co2", "mean"), Global_Mean_Temp=("AverageTemperature", "mean"))
    .sort_values("Year")
)

fig3 = make_subplots(specs=[[{"secondary_y": True}]])

# Layer 1: CO2 bars (left axis)
fig3.add_trace(
    go.Bar(
        x=multi_df["Year"],
        y=multi_df["Global_Mean_CO2"],
        name="Global Mean CO2",
        marker_color="#4C78A8",
    ),
    secondary_y=False,
)

# Layer 2: Temperature line (right axis)
fig3.add_trace(
    go.Scatter(
        x=multi_df["Year"],
        y=multi_df["Global_Mean_Temp"],
        mode="lines",
        name="Global Mean Temperature",
        line=dict(color="#E45756", width=3),
    ),
    secondary_y=True,
)

fig3.update_layout(
    title="Global Mean CO2 (Bars) and Temperature (Line) Over Time",
    legend_title_text="Series",
)
fig3.update_xaxes(title_text="Year")
fig3.update_yaxes(title_text="Global Mean CO2", secondary_y=False)
fig3.update_yaxes(title_text="Global Mean Temperature", secondary_y=True)
fig3.write_html("advanced3_multilayer.html")


"""
## Rubric Link: Uncertainty Visualization
This visualization adds an uncertainty band around global mean temperature values.
Showing mean plus/minus uncertainty improves transparency and supports stronger evidence-based interpretation.
"""
# 4) UNCERTAINTY VISUALIZATION with shaded band
uncertainty_df = df[["Year", "AverageTemperature", "AverageTemperatureUncertainty"]].dropna().copy()
uncertainty_df = (
    uncertainty_df.groupby("Year", as_index=False)
    .agg(
        Mean_Temp=("AverageTemperature", "mean"),
        Mean_Uncertainty=("AverageTemperatureUncertainty", "mean"),
    )
    .sort_values("Year")
)
uncertainty_df["Upper_Bound"] = uncertainty_df["Mean_Temp"] + uncertainty_df["Mean_Uncertainty"]
uncertainty_df["Lower_Bound"] = uncertainty_df["Mean_Temp"] - uncertainty_df["Mean_Uncertainty"]

fig4 = go.Figure()

# Main temperature line
fig4.add_trace(
    go.Scatter(
        x=uncertainty_df["Year"],
        y=uncertainty_df["Mean_Temp"],
        mode="lines",
        name="Global Mean Temperature",
        line=dict(color="#B279A2", width=3),
    )
)

# Upper bound line (hidden from legend)
fig4.add_trace(
    go.Scatter(
        x=uncertainty_df["Year"],
        y=uncertainty_df["Upper_Bound"],
        mode="lines",
        line=dict(width=0),
        showlegend=False,
        hoverinfo="skip",
    )
)

# Lower bound line with fill to create uncertainty band
fig4.add_trace(
    go.Scatter(
        x=uncertainty_df["Year"],
        y=uncertainty_df["Lower_Bound"],
        mode="lines",
        line=dict(width=0),
        fill="tonexty",
        fillcolor="rgba(178, 121, 162, 0.25)",
        name="Uncertainty Band (Mean ± Uncertainty)",
        hoverinfo="skip",
    )
)

fig4.update_layout(
    title="Global Temperature Trend with Uncertainty Band",
    xaxis_title="Year",
    yaxis_title="Average Temperature",
    legend_title_text="Legend",
)
fig4.write_html("advanced4_uncertainty.html")

print("Saved charts:")
print("- advanced1_choropleth.html")
print("- advanced2_faceted.html")
print("- advanced3_multilayer.html")
print("- advanced4_uncertainty.html")
