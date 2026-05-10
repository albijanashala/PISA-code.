"""
08_macro_economic_analysis.py
==============================
Macro-Economic Analysis — Correlating SHAP Importance with World Bank Data.

Goal: Link country-level predictor importance to national wealth (GDP).
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import wbgapi as wb # World Bank API
import warnings
warnings.filterwarnings('ignore')

# Configuration
BASE_PATH = "C:/Users/User/Desktop/PISA-code"

# CNT (PISA) -> ISO3 (World Bank) Mapping
CNT_TO_ISO3 = {
    # OECD
    'AUS': 'AUS', 'AUT': 'AUT', 'BEL': 'BEL', 'CAN': 'CAN',
    'CHL': 'CHL', 'COL': 'COL', 'CRI': 'CRI', 'CZE': 'CZE',
    'DNK': 'DNK', 'EST': 'EST', 'FIN': 'FIN', 'FRA': 'FRA',
    'DEU': 'DEU', 'GRC': 'GRC', 'HUN': 'HUN', 'ISL': 'ISL',
    'IRL': 'IRL', 'ISR': 'ISR', 'ITA': 'ITA', 'JPN': 'JPN',
    'KOR': 'KOR', 'LVA': 'LVA', 'LTU': 'LTU', 'LUX': 'LUX',
    'MEX': 'MEX', 'NLD': 'NLD', 'NZL': 'NZL', 'NOR': 'NOR',
    'POL': 'POL', 'PRT': 'PRT', 'SVK': 'SVK', 'SVN': 'SVN',
    'ESP': 'ESP', 'SWE': 'SWE', 'CHE': 'CHE', 'TUR': 'TUR',
    'GBR': 'GBR', 'USA': 'USA',
    # non-OECD
    'ALB': 'ALB', 'ARG': 'ARG', 'BRA': 'BRA', 'BRN': 'BRN',
    'BGR': 'BGR', 'KHM': 'KHM', 'HRV': 'HRV', 'CYP': 'CYP',
    'DOM': 'DOM', 'SLV': 'SLV', 'GEO': 'GEO', 'GTM': 'GTM',
    'HKG': 'HKG', 'IDN': 'IDN', 'JAM': 'JAM', 'JOR': 'JOR',
    'KAZ': 'KAZ', 'XKX': 'XKX', 'MAC': 'MAC', 'MYS': 'MYS',
    'MLT': 'MLT', 'MNG': 'MNG', 'MNE': 'MNE', 'MAR': 'MAR',
    'PAN': 'PAN', 'PRY': 'PRY', 'PER': 'PER', 'PHL': 'PHL',
    'QAT': 'QAT', 'ROU': 'ROU', 'SAU': 'SAU', 'SRB': 'SRB',
    'SGP': 'SGP', 'TAP': 'TWN',
    'THA': 'THA', 'ARE': 'ARE', 'URY': 'URY', 'UZB': 'UZB',
    'VNM': 'VNM', 'PSE': 'PSE',
    'MDA': 'MDA', # Moldova
    'MKD': 'MKD', # North Macedonia
    # Special PISA codes
    'QAZ': 'AZE', 'QCI': 'CHN', 'QMR': 'MAR', 'QUR': 'URY',
}

# ============================================
# STEP 1: Download World Bank Data
# ============================================
print("="*60)
print("STEP 1: Downloading from World Bank API")
print("="*60)

indicators = {
    'NY.GDP.PCAP.PP.KD': 'GDP_per_capita_PPP',
    'SE.XPD.TOTL.GD.ZS': 'Education_spending_pct_GDP',
    'SI.POV.GINI':       'Gini_index',
}

iso3_list = list(set(CNT_TO_ISO3.values()))
print(f"Downloading {len(indicators)} indicators for {len(iso3_list)} countries...")

df_macro = wb.data.DataFrame(list(indicators.keys()), economy=iso3_list, time=range(2018, 2024))
df_macro = df_macro.reset_index()
df_long = df_macro.melt(id_vars=['economy', 'series'], var_name='year', value_name='value')
df_long['year'] = df_long['year'].str.replace('YR', '').astype(int)

# Get the latest available value for each indicator
df_latest = (df_long.dropna(subset=['value'])
             .sort_values('year')
             .groupby(['economy', 'series'])
             .last()
             .reset_index())

df_wide = df_latest.pivot(index='economy', columns='series', values='value').reset_index()
df_wide = df_wide.rename(columns=indicators)
df_wide = df_wide.rename(columns={'economy': 'ISO3'})

df_wide.to_csv(f"{BASE_PATH}/macro_indicators.csv", index=False)
print(f"Saved: macro_indicators.csv ({len(df_wide)} countries)")

# ============================================
# STEP 2: Merge with SHAP Values
# ============================================
print("\n" + "="*60)
print("STEP 2: Merging with country_level_shap_values.csv")
print("="*60)

shap_df = pd.read_csv(f"{BASE_PATH}/country_level_shap_values.csv")
shap_df['ISO3'] = shap_df['CNT'].map(CNT_TO_ISO3)

merged = shap_df.merge(df_wide, on='ISO3', how='left')
merged.to_csv(f"{BASE_PATH}/shap_vs_macro.csv", index=False)
print(f"✅ Saved: shap_vs_macro.csv")

# ============================================
# STEP 3: Statistical Correlations
# ============================================
print("\n" + "="*60)
print("STEP 3: Correlating SHAP Importance vs GDP per capita")
print("="*60)

key_vars = ['HOMEPOS', 'ANXMAT', 'COGACRCO', 'ST004D01T', 'ESCS', 'COGACMCO', 'SKIPPING']
df_clean = merged.dropna(subset=['GDP_per_capita_PPP'])

results = []
for var in key_vars:
    if var in df_clean.columns:
        r, p = stats.pearsonr(df_clean[var], df_clean['GDP_per_capita_PPP'])
        results.append({
            'Variable': var,
            'Pearson_r': round(r, 3),
            'Pearson_p': round(p, 4),
            'Significant_05': 'Yes' if p < 0.05 else 'No'
        })

kor_df = pd.DataFrame(results).sort_values('Pearson_r')
print(kor_df.to_string(index=False))
kor_df.to_csv(f"{BASE_PATH}/correlations_summary.csv", index=False)

# ============================================
# STEP 4: Visualization (2x2 Panel)
# ============================================
print("\n" + "="*60)
print("STEP 4: Generating Figure 2 (2x2 Panel)")
print("="*60)

VAR_LABELS = {
    'ANXMAT': 'Math Anxiety',
    'COGACRCO': 'Cognitive activation in reading',
    'HOMEPOS': 'Home Possessions (SES)',
    'ST004D01T': 'Gender (Binary)'
}

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
panel_vars = [
    ('ANXMAT', 'A', axes[0, 0]),
    ('COGACRCO', 'B', axes[0, 1]),
    ('HOMEPOS', 'C', axes[1, 0]),
    ('ST004D01T', 'D', axes[1, 1]),
]

for var, label, ax in panel_vars:
    if var not in df_clean.columns: continue
    
    ax.scatter(df_clean['GDP_per_capita_PPP'], df_clean[var], s=50, alpha=0.6, edgecolors='black')
    
    # Annotate top and bottom 3 countries for clarity
    extreme_countries = pd.concat([df_clean.nlargest(3, 'GDP_per_capita_PPP'), df_clean.nsmallest(3, 'GDP_per_capita_PPP')])
    for _, row in extreme_countries.iterrows():
        ax.annotate(row['CNT'], (row['GDP_per_capita_PPP'], row[var]), fontsize=8, xytext=(3, 3), textcoords='offset points')
    
    # Regression line
    slope, intercept, r_val, p_val, _ = stats.linregress(df_clean['GDP_per_capita_PPP'], df_clean[var])
    x_line = np.linspace(df_clean['GDP_per_capita_PPP'].min(), df_clean['GDP_per_capita_PPP'].max(), 100)
    ax.plot(x_line, slope*x_line + intercept, 'r--', alpha=0.7)
    
    ax.set_xlabel('GDP per capita (PPP, USD)')
    ax.set_ylabel(f'SHAP Importance')
    ax.set_title(f'({label}) {VAR_LABELS[var]} | r = {r_val:.3f}, p = {p_val:.4f}', fontweight='bold')
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(f"{BASE_PATH}/figure_shap_vs_gdp_panel.png", dpi=200)
print(f" Generated: figure_shap_vs_gdp_panel.png")
print("\n Macro-Economic Analysis Finished!")