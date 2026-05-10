"""
12_gender_visualization.py
===========================
Generates Figure 4 for the paper: Gender-disaggregated SHAP comparison.

Divergent Bar Chart:
- Females (Magenta/Pink, left side)
- Males (Blue, right side)
- Highlights key differences (e.g., WORKPAY importance)

Inputs:
    - shap_females.csv
    - shap_males.csv
Output:
    - figure_gender_divergent.png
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
# LOAD DATA
# ============================================
print("Loading gender-based SHAP data...")

# File names based on outputs from script 11
try:
    df_fem = pd.read_csv(f"{BASE_PATH}/shap_females.csv", index_col=0)
    df_mal = pd.read_csv(f"{BASE_PATH}/shap_males.csv", index_col=0)
except FileNotFoundError:
    # Fallback to alternative naming if files were saved differently
    df_fem = pd.read_csv(f"{BASE_PATH}/shap_femra.csv", index_col=0)
    df_mal = pd.read_csv(f"{BASE_PATH}/shap_meshkuj.csv", index_col=0)

# Top 12 predictors for the combined visualization
N_TOP = 12
top_fem = df_fem.head(N_TOP).copy()
top_mal = df_mal.head(N_TOP).copy()

# ============================================
# MERGE DATASETS
# ============================================
# Create a unique set of variables from both top-12 lists
all_vars = list(set(top_fem['Variable']).union(set(top_mal['Variable'])))

# Combine into a single DataFrame for plotting
combined = pd.DataFrame({'Variable': all_vars})
combined = combined.merge(
    top_fem[['Variable', 'SHAP_mean']].rename(columns={'SHAP_mean': 'Female'}),
    on='Variable', how='left'
)
combined = combined.merge(
    top_mal[['Variable', 'SHAP_mean']].rename(columns={'SHAP_mean': 'Male'}),
    on='Variable', how='left'
)

# Fill missing variables with 0 (if they weren't in the top 12 for one group)
combined = combined.fillna(0)

# Sort by total importance (average) for a clean visual flow
combined['Total'] = (combined['Female'] + combined['Male']) / 2
combined = combined.sort_values('Total', ascending=True)

# ============================================
# PLOTTING -- DIVERGENT BAR CHART
# ============================================
fig, ax = plt.subplots(figsize=(13, 9))

y_pos = np.arange(len(combined))

# Color palette
COLOR_FEMALE = '#D946EF'  # Vibrant Magenta
COLOR_MALE   = '#3B82F6'  # Vibrant Blue

# Bars for Females (negative values -- left side)
ax.barh(y_pos, -combined['Female'].values,
        color=COLOR_FEMALE, alpha=0.85,
        edgecolor='black', linewidth=0.5,
        label='Female')

# Bars for Males (positive values -- right side)
ax.barh(y_pos, combined['Male'].values,
        color=COLOR_MALE, alpha=0.85,
        edgecolor='black', linewidth=0.5,
        label='Male')

# ============================================
# STYLING & LABELS
# ============================================
ax.set_yticks(y_pos)
ax.set_yticklabels(combined['Variable'].values, fontsize=11)

# Center line
ax.axvline(x=0, color='black', linewidth=1.2)

ax.set_xlabel('Mean |SHAP value|', fontsize=12, fontweight='bold')
ax.set_title('Figure 4. Gender-disaggregated SHAP Feature Importance for STEM Competence',
             fontsize=14, fontweight='bold', pad=20)

# ============================================
# HIGHLIGHT WORKPAY (Key Finding)
# ============================================
if 'WORKPAY' in combined['Variable'].values:
    # Reset index to ensure positional matching
    combined_reset = combined.reset_index(drop=True)
    workpay_pos = combined_reset[combined_reset['Variable'] == 'WORKPAY'].index[0]

    f_val = combined_reset.loc[workpay_pos, 'Female']
    m_val = combined_reset.loc[workpay_pos, 'Male']

    # Add numeric labels to the bars
    ax.text(-f_val - 0.005, workpay_pos, f'{f_val:.3f}', va='center', ha='right', fontsize=10, fontweight='bold')
    ax.text(m_val + 0.005, workpay_pos, f'{m_val:.3f}', va='center', ha='left', fontsize=10, fontweight='bold')

    # Add descriptive annotation
    ratio = m_val / f_val if f_val > 0 else 0
    ax.annotate(f'Males: ~{ratio:.1f}x more impacted\nby working for pay',
                xy=(m_val, workpay_pos),
                xytext=(m_val + 0.05, workpay_pos - 1.5),
                fontsize=10, fontweight='bold', color='#B91C1C',
                arrowprops=dict(arrowstyle='->', color='#B91C1C', lw=1.5))

# ============================================
# LEGEND & GRID
# ============================================
legend_elements = [
    Patch(facecolor=COLOR_FEMALE, edgecolor='black', label='Female (n ≈ 246k)'),
    Patch(facecolor=COLOR_MALE, edgecolor='black', label='Male (n ≈ 242k)'),
]
ax.legend(handles=legend_elements, loc='lower right', fontsize=11, frameon=True)

ax.grid(axis='x', alpha=0.3, linestyle='--')
ax.set_axisbelow(True)

# Format X-axis to show positive values on both sides
xticks = ax.get_xticks()
ax.set_xticks(xticks)
ax.set_xticklabels([f'{abs(t):.2f}' for t in xticks])

# Clean spines
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
save_path = os.path.join(BASE_PATH, "figure_gender_divergent.png")
plt.savefig(save_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"\nFinal Figure Saved: {save_path}")
print("Technical Summary:")
print(" - Divergent design for gender-based predictor contrast.")
print(" - Highlighted 'WORKPAY' as a primary gender differentiator.")
print(" - X-axis labels normalized to absolute values.")