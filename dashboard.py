# pip install dash dash-bootstrap-components plotly pandas numpy
# pip install pycountry

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pycountry

import dash
from dash import dcc, html, Input, Output
import dash_bootstrap_components as dbc


def get_iso3(country_name):
    """Convert country name string to ISO-3 alpha code."""
    try:
        return pycountry.countries.lookup(country_name).alpha_3
    except LookupError:
        # Manual overrides for known problem names
        overrides = {
            "United States of America": "USA",
            "United States": "USA",
            "Russia": "RUS",
            "South Korea": "KOR",
            "North Korea": "PRK",
            "Iran": "IRN",
            "Syria": "SYR",
            "Tanzania": "TZA",
            "Vietnam": "VNM",
            "Bolivia": "BOL",
            "Venezuela": "VEN",
            "Moldova": "MDA",
            "Taiwan": "TWN",
            "Palestine": "PSE",
            "Congo": "COG",
            "Democratic Republic of Congo": "COD",
            "Ivory Coast": "CIV",
            "Cote D'Ivoire": "CIV",
            "Cape Verde": "CPV",
            "Czechia": "CZE",
            "Czech Republic": "CZE",
            "Macedonia": "MKD",
            "Kosovo": "XKX",
            "Laos": "LAO",
            "Burma": "MMR",
            "Myanmar": "MMR",
        }
        return overrides.get(country_name, None)


# ----------------------------------------------------------
# Load data
# ----------------------------------------------------------
df = pd.read_csv("final_country_year_dataset.csv")

if "AverageTemperatureUncertainty" not in df.columns:
    climate_raw = pd.read_csv("GlobalLandTemperaturesByCountry.csv")
    climate_raw["dt"] = pd.to_datetime(climate_raw["dt"], errors="coerce")
    climate_raw["Year"] = climate_raw["dt"].dt.year
    climate_raw["Country"] = climate_raw["Country"].astype(str).str.strip()
    climate_raw["Country"] = climate_raw["Country"].replace(
        {
            "Burma": "Myanmar",
            "United States": "United States of America",
            "US": "United States of America",
            "U.S.A.": "United States of America",
            "USA": "United States of America",
        }
    )
    climate_raw = climate_raw.dropna(
        subset=["Country", "Year", "AverageTemperatureUncertainty"]
    )
    climate_raw["Year"] = climate_raw["Year"].astype(int)
    uncertainty_df = (
        climate_raw.groupby(["Country", "Year"], as_index=False)[
            "AverageTemperatureUncertainty"
        ]
        .mean()
        .rename(columns={"AverageTemperatureUncertainty": "AverageTemperatureUncertainty"})
    )
    df = df.merge(uncertainty_df, on=["Country", "Year"], how="left")

df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
df = df.dropna(subset=["Country", "Year"]).copy()
df["Year"] = df["Year"].astype(int)

if "gdp_per_capita" not in df.columns:
    df["gdp_per_capita"] = np.nan
if df["gdp_per_capita"].isna().all() and "GDP_per_Capita" in df.columns:
    df["gdp_per_capita"] = df["GDP_per_Capita"]

country_alias_map = {
    "USA": "United States of America",
}

# Build country -> ISO3 mapping from OWID for stable choropleth rendering.
iso_lookup_df = pd.read_csv("owid-co2-data.csv", usecols=["country", "iso_code"]).dropna()
iso_lookup_df["country"] = iso_lookup_df["country"].astype(str).str.strip()
iso_lookup_df = iso_lookup_df.rename(columns={"country": "Country"})
iso_lookup_df["Country"] = iso_lookup_df["Country"].replace(
    {
        "United States": "United States of America",
    }
)
country_to_iso = (
    iso_lookup_df.drop_duplicates(subset=["Country"])
    .set_index("Country")["iso_code"]
    .to_dict()
)
df["ISO3"] = df["Country"].map(country_to_iso)
print(f"ISO3 coverage: {df['ISO3'].notna().sum()} / {len(df)} rows have valid ISO3")
print(f"Sample: {df[['Country','ISO3']].dropna().drop_duplicates().head(10).to_string()}")


# ----------------------------------------------------------
# Theme helpers
# ----------------------------------------------------------
PLOT_BG = "#1a1d2e"
PAPER_BG = "#1a1d2e"
PAGE_BG = "#0f1117"
BORDER_COLOR = "#2d3250"
FONT_COLOR = "white"


def apply_dark_style(fig):
    fig.update_layout(
        paper_bgcolor=PAPER_BG,
        plot_bgcolor=PLOT_BG,
        font=dict(color=FONT_COLOR, size=10),
        margin=dict(l=30, r=30, t=30, b=30),
        title_font=dict(size=11, color=FONT_COLOR),
        legend=dict(font=dict(size=10, color=FONT_COLOR)),
    )
    fig.update_xaxes(
        title_font=dict(size=10, color=FONT_COLOR),
        tickfont=dict(size=10, color=FONT_COLOR),
        gridcolor="#2a2f45",
        zerolinecolor="#2a2f45",
    )
    fig.update_yaxes(
        title_font=dict(size=10, color=FONT_COLOR),
        tickfont=dict(size=10, color=FONT_COLOR),
        gridcolor="#2a2f45",
        zerolinecolor="#2a2f45",
    )
    fig.update_geos(
        bgcolor=PLOT_BG,
        lakecolor=PLOT_BG,
        showlakes=False,
        showframe=False,
        showcoastlines=True,
        coastlinecolor="#6a718f",
        landcolor="#2a2f45",
    )
    return fig


def empty_figure(title, message):
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(color="white", size=11),
    )
    fig.update_layout(title=title)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return apply_dark_style(fig)


def card_graph(graph_id):
    return dbc.Card(
        dcc.Graph(
            id=graph_id,
            config={"displayModeBar": False, "responsive": True},
            style={"height": "100%"},
        ),
        style={
            "backgroundColor": PLOT_BG,
            "border": f"1px solid {BORDER_COLOR}",
            "height": "100%",
        },
        body=True,
    )


# ----------------------------------------------------------
# Build app
# ----------------------------------------------------------
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
app.index_string = """
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <style>
            .Select-control, .Select-menu-outer, .Select-menu, .Select-value-label, .Select-placeholder {
                background-color: #1a1d2e !important;
                color: white !important;
            }
            .Select--multi .Select-value {
                background-color: #2d3250 !important;
                border-color: #444a70 !important;
                color: white !important;
            }
            .Select-input > input {
                color: white !important;
            }
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>
"""

all_countries_sorted = sorted(df["Country"].dropna().unique().tolist())
dropdown_options = [{"label": c, "value": c} for c in all_countries_sorted]

filter_row = dbc.Row(
    [
        # Country dropdown — left side
        dbc.Col(
            [
                html.Label(
                    "Select Country",
                    style={"color": "white", "fontSize": "12px", "marginBottom": "4px"},
                ),
                dcc.Dropdown(
                    id="country-filter",
                    options=dropdown_options,
                    value=["Nepal", "China", "India", "Brazil"],
                    multi=True,
                    style={"backgroundColor": "#1a1d2e", "color": "white"},
                    clearable=False,
                ),
            ],
            width=5,
        ),
        # Year range slider — right side
        dbc.Col(
            [
                html.Label(
                    "Year Range",
                    style={"color": "white", "fontSize": "12px", "marginBottom": "4px"},
                ),
                dcc.RangeSlider(
                    id="year-filter",
                    min=1900,
                    max=2015,
                    step=5,
                    value=[1950, 2015],
                    marks={
                        y: {
                            "label": str(y),
                            "style": {"color": "white", "fontSize": "10px"},
                        }
                        for y in range(1900, 2016, 25)
                    },
                    tooltip={"placement": "bottom", "always_visible": True},
                ),
            ],
            width=5,
        ),
        # Reset button + badge — far right
        dbc.Col(
            [
                html.Br(),
                dbc.Button(
                    "Reset Filters",
                    id="reset-btn",
                    color="secondary",
                    size="sm",
                    style={"marginRight": "10px"},
                ),
                dbc.Badge(
                    "Active Filters",
                    id="filter-badge",
                    color="info",
                    className="ms-1",
                    style={"fontSize": "11px"},
                ),
            ],
            width=2,
            style={"paddingTop": "6px", "display": "flex", "alignItems": "center"},
        ),
    ],
    style={
        "backgroundColor": "#0f1117",
        "padding": "10px 20px",
        "marginBottom": "8px",
        "alignItems": "flex-end",
    },
)

app.layout = dbc.Container(
    fluid=True,
    style={
        "backgroundColor": PAGE_BG,
        "height": "100vh",
        "padding": "6px",
        "display": "flex",
        "flexDirection": "column",
        "overflow": "hidden",
    },
    children=[
        dbc.Row(
            dbc.Col(
                html.Div(
                    [
                        html.H3(
                            "Climate & Economic Intelligence Dashboard",
                            style={"color": "white", "margin": "0", "textAlign": "center"},
                        ),
                        html.P(
                            "SDG 13: Climate Action — Global Analysis 1750–2015",
                            style={
                                "color": "#cfd3e6",
                                "margin": "0",
                                "textAlign": "center",
                                "fontSize": "13px",
                            },
                        ),
                    ],
                    style={"padding": "4px"},
                ),
                width=12,
            ),
        ),
        filter_row,
        html.Div(
            [
                dbc.Row(
                    [
                        dbc.Col(card_graph("chart9"), md=3, style={"height": "100%"}),
                        dbc.Col(card_graph("chart2"), md=3, style={"height": "100%"}),
                        dbc.Col(card_graph("chart3"), md=3, style={"height": "100%"}),
                        dbc.Col(card_graph("chart5"), md=3, style={"height": "100%"}),
                    ],
                    className="g-1",
                    style={"height": "28%", "paddingBottom": "4px"},
                ),
                dbc.Row(
                    [
                        dbc.Col(card_graph("chart6"), md=4, style={"height": "100%"}),
                        dbc.Col(card_graph("chart10"), md=4, style={"height": "100%"}),
                        dbc.Col(card_graph("chart7"), md=4, style={"height": "100%"}),
                    ],
                    className="g-1",
                    style={"height": "28%", "paddingBottom": "4px"},
                ),
                dbc.Row(
                    [
                        dbc.Col(card_graph("chart8"), md=5, style={"height": "100%"}),
                        dbc.Col(card_graph("chart4"), md=4, style={"height": "100%"}),
                        dbc.Col(card_graph("chart1"), md=3, style={"height": "100%"}),
                    ],
                    className="g-1",
                    style={"height": "44%"},
                ),
            ],
            style={"flex": "1", "minHeight": "0"},
        ),

    ],
)


@app.callback(
    Output("chart1", "figure"),
    Output("chart2", "figure"),
    Output("chart3", "figure"),
    Output("chart4", "figure"),
    Output("chart5", "figure"),
    Output("chart6", "figure"),
    Output("chart7", "figure"),
    Output("chart8", "figure"),
    Output("chart9", "figure"),
    Output("chart10", "figure"),
    Input("country-filter", "value"),
    Input("year-filter", "value"),
)
def update_all_charts(selected_countries, year_range):
    # 1) Filter by selected year range first
    start_year, end_year = year_range
    year_df = df[(df["Year"] >= start_year) & (df["Year"] <= end_year)].copy()

    # 2) Map dropdown aliases and filter by selected countries where applicable
    if not selected_countries:
        selected_countries = ["Nepal", "China", "India", "Brazil"]
    mapped_countries = [country_alias_map.get(c, c) for c in selected_countries]
    country_df = year_df[year_df["Country"].isin(mapped_countries)].copy()

    # --------------------------
    # Chart 1: Temperature Trend (3Y Avg) - filtered by selected countries
    # --------------------------
    c1 = country_df[["Country", "Year", "Temp_RollingAvg_3Y"]].dropna()
    fig1 = px.line(
        c1,
        x="Year",
        y="Temp_RollingAvg_3Y",
        color="Country",
        title="Temperature Trend (3Y Avg)",
    )
    fig1.update_xaxes(title_text="Year")
    fig1.update_yaxes(title_text="Temp_RollingAvg_3Y")
    fig1 = apply_dark_style(fig1)

    # --------------------------
    # Chart 2 — Top 15 CO2 (always uses full df, ignores all filters)
    top15 = df.groupby("Country")["co2"].mean().dropna()
    top15 = top15.nlargest(15).reset_index()
    top15.columns = ["Country", "co2"]

    if top15.empty:
        fig2 = empty_figure("Top 15 Countries by CO2", "No CO2 data")
    else:
        top15 = top15.sort_values("co2", ascending=True)
        fig2 = go.Figure(go.Bar(
            x=top15["co2"],
            y=top15["Country"],
            orientation="h",
            marker=dict(
                color=top15["co2"],
                colorscale="Reds",
                showscale=False,
            ),
            hovertemplate="<b>%{y}</b><br>CO2: %{x:.1f}<extra></extra>",
        ))
        fig2.update_layout(
            title="Top 15 Countries by CO2",
            xaxis=dict(range=[0, top15["co2"].max() * 1.1]),
            paper_bgcolor=PAPER_BG,
            plot_bgcolor=PLOT_BG,
            font=dict(color=FONT_COLOR, size=10),
            margin=dict(l=30, r=30, t=30, b=30),
        )
        fig2.update_xaxes(
            title_text="Average CO2",
            gridcolor="#2a2f45",
            tickfont=dict(color="white"),
        )
        fig2.update_yaxes(
            title_text="",
            tickfont=dict(color="white", size=9),
        )
    # NOTE: do NOT call apply_dark_style(fig2) for this chart

    # --------------------------
    # Chart 3: GDP vs CO2 - filtered by year only
    # --------------------------
    c3 = year_df[["Year", "Decade", "gdp_per_capita", "co2_per_capita"]].dropna()
    fig3 = px.scatter(
        c3,
        x="gdp_per_capita",
        y="co2_per_capita",
        color="Decade",
        title="GDP per Capita vs CO2 per Capita",
    )
    if len(c3) > 1:
        x = c3["gdp_per_capita"].to_numpy()
        y = c3["co2_per_capita"].to_numpy()
        slope, intercept = np.polyfit(x, y, 1)
        x_line = np.linspace(x.min(), x.max(), 200)
        y_line = slope * x_line + intercept
        fig3.add_trace(
            go.Scatter(
                x=x_line,
                y=y_line,
                mode="lines",
                name="Trendline",
                line=dict(color="white", width=2),
            )
        )
    fig3.update_xaxes(title_text="GDP per Capita")
    fig3.update_yaxes(title_text="CO2 per Capita")
    fig3 = apply_dark_style(fig3)

    # --------------------------
    # Chart 4 — Correlation heatmap (px.imshow — most reliable renderer)
    use_cols = ["AverageTemperature", "co2_per_capita", "Temp_Anomaly",
                "GDP_Growth_Rate", "Temp_Change_YoY"]
    if "GDP_per_Capita" in year_df.columns:
        use_cols.append("GDP_per_Capita")
    if "Emissions_per_Person" in year_df.columns:
        use_cols.append("Emissions_per_Person")
    use_cols = [c for c in use_cols if c in year_df.columns]

    corr_src = year_df[use_cols].dropna(how="all")
    for col in corr_src.columns:
        med = corr_src[col].median()
        corr_src[col] = corr_src[col].fillna(med if pd.notna(med) else 0)
    corr_src = corr_src[[c for c in corr_src.columns if corr_src[c].std() > 0]]

    if len(corr_src) < 5 or len(corr_src.columns) < 2:
        fig4 = empty_figure("Correlation Matrix", "Not enough data")
    else:
        corr_vals = corr_src.corr(numeric_only=True)
        short = {"AverageTemperature": "Temp", "co2_per_capita": "CO2/c",
                 "Temp_Anomaly": "Anom", "GDP_Growth_Rate": "GDPgr",
                 "Temp_Change_YoY": "YoY", "GDP_per_Capita": "GDP/c",
                 "Emissions_per_Person": "Em/p"}
        labels = [short.get(c, c[:6]) for c in corr_vals.columns]

        fig4 = px.imshow(
            corr_vals.values,
            x=labels,
            y=labels,
            color_continuous_scale=[[0, "#2166ac"], [0.5, "#404060"], [1, "#b2182b"]],
            zmin=-1,
            zmax=1,
            text_auto=".2f",
            aspect="equal",
        )
        fig4.update_layout(
            title=dict(text="Correlation Matrix", font=dict(color="white", size=11)),
            paper_bgcolor=PAPER_BG,
            plot_bgcolor=PLOT_BG,
            font=dict(color="white", size=9),
            margin=dict(l=50, r=20, t=30, b=50),
            coloraxis_colorbar=dict(tickfont=dict(color="white", size=8), thickness=8),
        )
        fig4.update_xaxes(tickfont=dict(color="white", size=7), tickangle=-30)
        fig4.update_yaxes(tickfont=dict(color="white", size=7))

    # --------------------------
    # Chart 5: Box by decade - filtered by selected countries
    # --------------------------
    c5 = country_df[["Decade", "Temp_Anomaly"]].dropna()
    fig5 = px.box(
        c5,
        x="Decade",
        y="Temp_Anomaly",
        color="Decade",
        title="Temp Anomaly by Decade",
    )
    fig5.update_xaxes(title_text="Decade")
    fig5.update_yaxes(title_text="Temp_Anomaly")
    fig5 = apply_dark_style(fig5)

    # --------------------------
    # Chart 6: Histogram with manual KDE - filtered by selected countries and year
    # --------------------------
    c6 = country_df[["Temp_Change_YoY"]].dropna()
    fig6 = go.Figure()
    fig6.add_trace(
        go.Histogram(
            x=c6["Temp_Change_YoY"],
            nbinsx=35,
            name="Histogram",
            marker=dict(color="#5e81ac"),
            opacity=0.75,
        )
    )

    if len(c6) > 1:
        values = c6["Temp_Change_YoY"].to_numpy()
        x_grid = np.linspace(values.min(), values.max(), 200)
        std_val = values.std(ddof=1) if values.std(ddof=1) > 0 else 1e-6
        bandwidth = 1.06 * std_val * (len(values) ** (-1 / 5))
        bandwidth = bandwidth if bandwidth > 0 else 1e-6
        diff = (x_grid[:, None] - values[None, :]) / bandwidth
        density = np.exp(-0.5 * diff**2).mean(axis=1) / (bandwidth * np.sqrt(2 * np.pi))
        bin_size = (values.max() - values.min()) / 35 if values.max() > values.min() else 1
        scaled_density = density * len(values) * bin_size
        fig6.add_trace(
            go.Scatter(
                x=x_grid,
                y=scaled_density,
                mode="lines",
                name="KDE",
                line=dict(color="white", width=2),
            )
        )

    fig6.update_layout(title="YoY Temp Change Distribution", barmode="overlay")
    fig6.update_xaxes(title_text="Temp_Change_YoY")
    fig6.update_yaxes(title_text="Count")
    fig6 = apply_dark_style(fig6)

    # --------------------------
    # Chart 7: Multi-layer dual-axis - filtered by year only
    # --------------------------
    c7 = (
        year_df[["Year", "co2", "AverageTemperature"]]
        .dropna()
        .groupby("Year", as_index=False)
        .agg(Mean_CO2=("co2", "mean"), Mean_Temp=("AverageTemperature", "mean"))
        .sort_values("Year")
    )
    fig7 = make_subplots(specs=[[{"secondary_y": True}]])
    fig7.add_trace(
        go.Bar(x=c7["Year"], y=c7["Mean_CO2"], name="Mean CO2", marker_color="#c44e52"),
        secondary_y=False,
    )
    fig7.add_trace(
        go.Scatter(
            x=c7["Year"],
            y=c7["Mean_Temp"],
            mode="lines",
            name="Mean Temperature",
            line=dict(color="#4c78a8", width=2.5),
        ),
        secondary_y=True,
    )
    fig7.update_layout(title="CO2 Emissions vs Temperature Over Time")
    fig7.update_xaxes(title_text="Year")
    fig7.update_yaxes(title_text="Mean CO2", secondary_y=False)
    fig7.update_yaxes(title_text="Mean Temperature", secondary_y=True)
    fig7 = apply_dark_style(fig7)

    # --------------------------
    # Chart 8 — Choropleth (px.choropleth, static snapshot, no animation)
    map_df = df[df["ISO3"].notna() & df["AverageTemperature"].notna()].copy()
    map_df = map_df.groupby(["Country", "ISO3"], as_index=False)["AverageTemperature"].mean()

    if map_df.empty:
        fig8 = empty_figure("Global Temperature by Country", "No map data")
    else:
        fig8 = px.choropleth(
            map_df,
            locations="ISO3",
            color="AverageTemperature",
            hover_name="Country",
            color_continuous_scale="RdYlBu_r",
            range_color=[map_df["AverageTemperature"].quantile(0.05),
                         map_df["AverageTemperature"].quantile(0.95)],
            title="Global Temperature by Country",
            labels={"AverageTemperature": "°C"},
        )
        fig8.update_geos(
            visible=True,
            showframe=False,
            showcoastlines=True, coastlinecolor="#aaaacc",
            showland=True, landcolor="#2d3250",
            showocean=True, oceancolor="#1a1d2e",
            showlakes=False,
            showcountries=True, countrycolor="#555577",
            projection_type="natural earth",
            bgcolor="#1a1d2e",
        )
        fig8.update_layout(
            paper_bgcolor="#1a1d2e",
            plot_bgcolor="#1a1d2e",
            font=dict(color="white", size=9),
            margin=dict(l=0, r=0, t=30, b=0),
            coloraxis_colorbar=dict(
                title=dict(text="°C", font=dict(color="white", size=9)),
                tickfont=dict(color="white", size=8),
                thickness=8, len=0.5,
            ),
        )

    # --------------------------
    # Chart 9: Fixed 4-country small multiples using make_subplots - filtered by year only
    # --------------------------
    fixed_countries_requested = [
        "Nepal",
        "China",
        "India",
        "Brazil",
    ]
    fixed_countries = [country_alias_map.get(c, c) for c in fixed_countries_requested]
    c9 = year_df[["Country", "Year", "Temp_RollingAvg_3Y"]].dropna()
    c9 = c9[c9["Country"].isin(fixed_countries)].copy()

    fig9 = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=fixed_countries_requested,
        horizontal_spacing=0.08,
        vertical_spacing=0.15,
    )

    # Add one line trace per fixed country in a 2x2 grid
    c9_np = c9[c9["Country"] == "Nepal"].sort_values("Year")
    c9_cn = c9[c9["Country"] == "China"].sort_values("Year")
    c9_in = c9[c9["Country"] == "India"].sort_values("Year")
    c9_br = c9[c9["Country"] == "Brazil"].sort_values("Year")

    fig9.add_trace(go.Scatter(x=c9_np["Year"], y=c9_np["Temp_RollingAvg_3Y"], mode="lines", name="Nepal"), row=1, col=1)
    fig9.add_trace(go.Scatter(x=c9_cn["Year"], y=c9_cn["Temp_RollingAvg_3Y"], mode="lines", name="China"), row=1, col=2)
    fig9.add_trace(go.Scatter(x=c9_in["Year"], y=c9_in["Temp_RollingAvg_3Y"], mode="lines", name="India"), row=2, col=1)
    fig9.add_trace(go.Scatter(x=c9_br["Year"], y=c9_br["Temp_RollingAvg_3Y"], mode="lines", name="Brazil"), row=2, col=2)

    fig9.update_layout(
        title="Temperature Trends — Country Comparison",
        showlegend=False,
        margin=dict(l=35, r=15, t=35, b=20),
    )
    fig9.update_xaxes(tickfont=dict(size=7), nticks=4)
    fig9.update_yaxes(tickfont=dict(size=7), nticks=4)
    for ann in fig9.layout.annotations:
        ann.font = dict(size=9, color="white")
    fig9 = apply_dark_style(fig9)

    # --------------------------
    # Chart 10: Uncertainty band - filtered by year only
    # --------------------------
    c10 = year_df[["Year", "AverageTemperature", "AverageTemperatureUncertainty"]].dropna()
    c10 = (
        c10.groupby("Year", as_index=False)
        .agg(
            Mean_Temp=("AverageTemperature", "mean"),
            Mean_Uncertainty=("AverageTemperatureUncertainty", "mean"),
        )
        .sort_values("Year")
    )
    c10["Upper"] = c10["Mean_Temp"] + c10["Mean_Uncertainty"]
    c10["Lower"] = c10["Mean_Temp"] - c10["Mean_Uncertainty"]

    fig10 = go.Figure()
    fig10.add_trace(
        go.Scatter(
            x=c10["Year"],
            y=c10["Upper"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
            name="Upper Bound",
        )
    )
    fig10.add_trace(
        go.Scatter(
            x=c10["Year"],
            y=c10["Lower"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(70,130,180,0.2)",
            name="Uncertainty Band",
            hoverinfo="skip",
        )
    )
    fig10.add_trace(
        go.Scatter(
            x=c10["Year"],
            y=c10["Mean_Temp"],
            mode="lines",
            line=dict(color="steelblue", width=2.5),
            name="Global Mean Temperature",
        )
    )
    fig10.update_layout(title="Temperature with Uncertainty Band")
    fig10.update_xaxes(title_text="Year")
    fig10.update_yaxes(title_text="Average Temperature")
    fig10 = apply_dark_style(fig10)

    return fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9, fig10


if __name__ == "__main__":
    print("Dashboard running at http://localhost:8050")
    app.run(debug=True, port=8050, use_reloader=False)
