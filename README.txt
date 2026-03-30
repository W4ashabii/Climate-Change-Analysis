ITS68404 Climate and Economic Intelligence Dashboard

Files included:
- final_climate_merge_beginner.py
- eda_visualizations.py
- advanced_visualizations.py
- dashboard.py
- GlobalLandTemperaturesByCountry.csv
- owid-co2-data.csv
- final_country_year_dataset.csv

Required Python packages:
- pandas
- numpy
- matplotlib
- seaborn
- plotly
- dash
- dash-bootstrap-components
- pycountry

Install packages:
pip install pandas numpy matplotlib seaborn plotly dash dash-bootstrap-components pycountry

How to run:
1. Create the merged dataset:
python final_climate_merge_beginner.py

2. Generate static EDA charts:
python eda_visualizations.py

3. Generate advanced interactive HTML charts:
python advanced_visualizations.py

4. Run the dashboard:
python dashboard.py

Notes:
- The dashboard loads data from final_country_year_dataset.csv.
- If you regenerate the merged dataset, run the visualization scripts again if needed.
