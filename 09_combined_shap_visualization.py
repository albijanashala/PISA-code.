"""
09_combined_shap_visualization.py
==================================
Combined SHAP Analysis Visualization

This script regenerates SHAP bar plots for Global, OECD, and non-OECD groups
into a single 3-panel figure with a professional design suitable for a 
research paper or repository.

Reads from:
    - shap_global.csv
    - shap_oecd.csv
    - shap_nonoecd.csv (or variants)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import os
import warnings
warnings.filterwarnings('ignore')

# Configuration
BASE_PATH = "C:/Users/User/Desktop/PISA-code"

# ============================================
# LOAD DATA FROM CSV
# ============================================
print("Loading SHAP data...")

# Try different possible filenames based on previous script versions
try:
    df_global = pd.read_csv(os.path.join(BASE_PATH, "shap_global.csv"), index_col=0)
except FileNotFoundError:
    df_global = pd.read_csv(os.path.join(BASE_PATH, "shap_Global.csv"), index_col=0)

try:
    df_oecd = pd.read_csv(os.path.join(BASE_PATH, "shap_oecd.csv"), index_col=0)
except FileNotFoundError:
    df_oecd = pd.read_csv(os.path.join(BASE_PATH, "shap_OECD.csv"), index_col=0)

# For non-OECD, check various possible naming conventions
nonoecd_found = False
for fname in ['shap_nonoecd.csv', 'shap_non-OECD.csv', 'shap_jo_oecd.csv', 'shap_jooecd.csv']:
    try:
        df_nonoecd = pd.read_csv(os.path.join(BASE_PATH, fname), index_col=0)
        print(f"Successfully loaded: {fname}")
        nonoecd_found = True
        break
    except FileNotFoundError:
        continue

if not nonoecd_found:
    print("Error: Could not find non-OECD SHAP CSV file.")
    exit()

# Get Top 15 variables
N_TOP = 15
top_global = df_global.head(N_TOP).copy()
top_oecd   = df_oecd.head(N_TOP).copy()
top_nonoecd = df_nonoecd.head(N_TOP).copy()

# Identify Universal vs. Specific variables for coloring logic
col_name = 'Variable' if 'Variable' in df_global.columns else 'Variabla'

top10_g = set(df_global.head(10)[col_name])
top10_o = set(df_oecd.head(10)[col_name])
top10_n = set(df_nonoecd.head(10)[col_name])
universal = top10_g & top10_o & top10_n

# ============================================
# CREATE 1x3 PROFESSIONAL FIGURE
# ============================================
fig, axes = plt.subplots(1, 3, figsize=(22, 9))

# Professional Color Palette
COLOR_UNIVERSAL = '#2E5EAA'    # Deep Blue (Universal)
COLOR_OECD_SPEC = '#059669'    # Emerald Green (OECD Specific)
COLOR_NONOECD_SPEC = '#D97706' # Burnt Orange (non-OECD Specific)
COLOR_OTHER = '#94A3B8'        # Slate Gray (Ranked 11-15)

panels = [
    ('Global',   top_global,   axes[0], top10_g),
    ('OECD',     top_oecd,     axes[1], top10_o),
    ('non-OECD', top_nonoecd, axes[2], top10_n),
]

for idx, (panel_name, data, ax, top10_set) in enumerate(panels):
    # Sort for horizontal bar chart (highest at the top)
    data_sorted = data.sort_values('SHAP_mean', ascending=True)

    # Determine bar colors based on importance overlap
    colors = []
    for i, row in data_sorted.iterrows():
        var = row[col_name]
        if var in top10_set:
            if var in universal:
                colors.append(COLOR_UNIVERSAL)
            elif panel_name == 'OECD' and var in (top10_o - top10_g - top10_n):
                colors.append(COLOR_OECD_SPEC)
            elif panel_name == 'non-OECD' and var in (top10_n - top10_g - top10_o):
                colors.append(COLOR_NONOECD_SPEC)
            else:
                colors.append('#6B7280') # Generic top-10 overlap
        else:
            colors.append(COLOR_OTHER)

    # Plot
    y_pos = np.arange(len(data_sorted))
    bars = ax.barh(y_pos, data_sorted['SHAP_mean'].values,
                   color=colors, edgecolor='black', linewidth=0.5,
                   alpha=0.9)

    # Styling
    ax.set_yticks(y_pos)
    ax.set_yticklabels(data_sorted[col_name].values, fontsize=11)
    ax.set_xlabel('Mean |SHAP value|', fontsize=12, fontweight='bold')
    ax.set_title(f'({["A", "B", "C"][idx]}) {panel_name}',
                 fontsize=15, fontweight='bold', pad=15)

    # Clean UI
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)

    # Add numeric values to the top 5 bars for precision
    for i, (bar, val) in enumerate(zip(bars, data_sorted['SHAP_mean'].values)):
        if i >= len(bars) - 5:
            ax.text(val + 0.005, bar.get_y() + bar.get_height()/2,
                   f'{val:.3f}',
                   va='center', fontsize=10, fontweight='bold')

# ============================================
# SHARED LEGEND
# ============================================
legend_elements = [
    Patch(facecolor=COLOR_UNIVERSAL, edgecolor='black', label='Universal (Top-10 in all samples)'),
    Patch(facecolor=COLOR_OECD_SPEC, edgecolor='black', label='OECD-Specific (Top-10 only in OECD)'),
    Patch(facecolor=COLOR_NONOECD_SPEC, edgecolor='black', label='non-OECD-Specific (Top-10 only in non-OECD)'),
    Patch(facecolor=COLOR_OTHER, edgecolor='black', label='Other Predictors (Ranked 11-15)'),
]

fig.legend(handles=legend_elements,
           loc='upper center',
           bbox_to_anchor=(0.5, -0.02),
           ncol=4,
           fontsize=11,
           frameon=True,
           edgecolor='black')

plt.tight_layout()
plt.subplots_adjust(bottom=0.12) # Leave space for the legend

# Save with high resolution
save_path = os.path.join(BASE_PATH, "figure_shap_combined.png")
plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.close()

print(f"\nFinal Figure Saved: {save_path}")
print("Design Specifications:")
print(" - 3 Horizontal Panels (A: Global, B: OECD, C: non-OECD)")
print(" - Overlap-based Color Coding")
print(" - Unified Bottom Legend")
print(" - High Resolution (300 DPI) for Publication")