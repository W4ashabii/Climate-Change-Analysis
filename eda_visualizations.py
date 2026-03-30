import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# ----------------------------------------------------------
# Load dataset and set a consistent plotting style
# ----------------------------------------------------------
df = pd.read_csv("final_country_year_dataset.csv")
sns.set_theme(style="whitegrid", palette="coolwarm")
plt.rcParams["figure.figsize"] = (12, 6)


"""
## Chart 1 Insight
This line chart shows the long-term global temperature trend using a smoothed measure.
Using the 3-year rolling average helps reduce short-term noise so the broader warming pattern is easier to interpret.
"""
# 1) LINE CHART — Global average temperature trend over years (smoothed)
line_df = (
    df[["Year", "Temp_RollingAvg_3Y"]]
    .dropna()
    .groupby("Year", as_index=False)["Temp_RollingAvg_3Y"]
    .mean()
    .sort_values("Year")
)

plt.figure()
sns.lineplot(data=line_df, x="Year", y="Temp_RollingAvg_3Y", color=sns.color_palette("coolwarm", 10)[8], linewidth=2.5)
plt.title("Global Average Temperature Trend Over Time (Smoothed)")
plt.xlabel("Year")
plt.ylabel("Global Mean Temperature (3Y Rolling Avg)")
plt.tight_layout()
plt.savefig("chart1_line.png", dpi=300)
plt.close()


"""
## Chart 2 Insight
This bar chart compares countries by their average CO2 emissions level.
It helps identify the largest emitters, which is important for policy-focused climate analysis and stakeholder discussion.
"""
# 2) BAR CHART — Top 15 countries by average CO2 emissions
bar_df = (
    df[["Country", "co2"]]
    .dropna()
    .groupby("Country", as_index=False)["co2"]
    .mean()
    .sort_values("co2", ascending=False)
    .head(15)
)

plt.figure()
sns.barplot(data=bar_df, y="Country", x="co2", hue="Country", dodge=False, palette="coolwarm", legend=False)
plt.title("Top 15 Countries by Average CO2 Emissions")
plt.xlabel("Average CO2 Emissions")
plt.ylabel("Country")
plt.tight_layout()
plt.savefig("chart2_bar.png", dpi=300)
plt.close()


"""
## Chart 3 Insight
This scatter plot examines the relationship between economic development and emissions intensity.
Coloring by decade shows how this relationship changes over time, while the trend line summarizes the overall direction.
"""
# 3) SCATTER PLOT — GDP per capita vs CO2 per capita (after 1990) + trend line
# Use gdp_per_capita if available; otherwise fallback to engineered GDP_per_Capita.
gdp_scatter_col = "gdp_per_capita"
if gdp_scatter_col not in df.columns or df[gdp_scatter_col].isna().all():
    gdp_scatter_col = "GDP_per_Capita"

scatter_df = df[["Year", "Decade", gdp_scatter_col, "co2_per_capita"]].dropna()
scatter_df = scatter_df[scatter_df["Year"] > 1990].copy()

plt.figure()
sns.scatterplot(
    data=scatter_df,
    x=gdp_scatter_col,
    y="co2_per_capita",
    hue="Decade",
    palette="coolwarm",
    alpha=0.7,
    s=40,
)

# Add trend line with numpy polyfit
x = scatter_df[gdp_scatter_col].to_numpy()
y = scatter_df["co2_per_capita"].to_numpy()
if len(x) > 1:
    slope, intercept = np.polyfit(x, y, 1)
    x_line = np.linspace(x.min(), x.max(), 200)
    y_line = slope * x_line + intercept
    plt.plot(x_line, y_line, color="black", linewidth=2, label="Trend Line")
    plt.legend(title="Decade", bbox_to_anchor=(1.02, 1), loc="upper left")

plt.title("GDP per Capita vs CO2 per Capita (Years After 1990)")
plt.xlabel("GDP per Capita")
plt.ylabel("CO2 per Capita")
plt.tight_layout()
plt.savefig("chart3_scatter.png", dpi=300)
plt.close()


"""
## Chart 4 Insight
This heatmap shows how climate and economic indicators move together.
It quickly highlights positive and negative correlations, supporting deeper explanation of linked patterns.
"""
# 4) HEATMAP — Correlation matrix
heat_cols = [
    "AverageTemperature",
    "co2_per_capita",
    "GDP_per_Capita",
    "Emissions_per_Person",
    "Temp_Anomaly",
    "GDP_Growth_Rate",
]
heat_df = df[heat_cols].copy()
corr_matrix = heat_df.corr(numeric_only=True).reindex(index=heat_cols, columns=heat_cols)

plt.figure(figsize=(10, 7))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0, linewidths=0.5)
plt.title("Correlation Matrix: Climate and Economic Indicators")
plt.tight_layout()
plt.savefig("chart4_heatmap.png", dpi=300)
plt.close()


"""
## Chart 5 Insight
This box plot compares the spread of temperature anomalies by decade.
It helps show whether recent decades are shifted toward warmer anomaly values relative to earlier periods.
"""
# 5) BOX PLOT — Distribution of Temp_Anomaly by Decade
box_df = df[["Decade", "Temp_Anomaly"]].dropna().copy()
box_df["Decade_Start"] = box_df["Decade"].str.replace("s", "", regex=False).astype(int)
box_df = box_df.sort_values("Decade_Start")
decade_order = box_df["Decade"].drop_duplicates().tolist()

plt.figure(figsize=(13, 6))
sns.boxplot(
    data=box_df,
    x="Decade",
    y="Temp_Anomaly",
    hue="Decade",
    order=decade_order,
    palette="coolwarm",
    legend=False,
)
plt.title("Distribution of Temperature Anomaly by Decade")
plt.xlabel("Decade")
plt.ylabel("Temperature Anomaly")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("chart5_boxplot.png", dpi=300)
plt.close()


"""
## Chart 6 Insight
This histogram shows how frequently warming and cooling year-over-year changes occur.
The KDE curve overlays a smooth shape, making it easier to see the central tendency and tails of change.
"""
# 6) HISTOGRAM — Distribution of Temp_Change_YoY with KDE
hist_df = df[["Temp_Change_YoY"]].dropna()

plt.figure()
sns.histplot(
    data=hist_df,
    x="Temp_Change_YoY",
    bins=40,
    kde=True,
    color=sns.color_palette("coolwarm", 10)[7],
    edgecolor="white",
)
plt.title("Distribution of Year-over-Year Temperature Change")
plt.xlabel("Temp_Change_YoY")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("chart6_histogram.png", dpi=300)
plt.close()

print("Saved charts: chart1_line.png to chart6_histogram.png")
