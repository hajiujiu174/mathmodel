
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from copy import deepcopy

from simulate import BatterySimulator, SimConfig
from battery_model import BatteryParams, compute_aging_rates
from load_model import LoadParams, NetworkMode
from scenarios import get_scenario

# Set English fonts
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Segoe UI']
plt.rcParams['axes.unicode_minus'] = False

# ==========================================
# 1. Aging Simulation Configuration
# ==========================================
# We will simulate long-term behavior (e.g. 1 year) by analyzing instantaneous aging rates
# under different storage/usage conditions.
# Conditions: 
#   - Temperature: [0, 10, 25, 35, 45, 55] °C
#   - SOC State: [20%, 40%, 60%, 80%, 100%]
#   - Aging Types: Calendar Aging (Storage)

print("Initializing Aging Analysis...")

bp = BatteryParams(enable_aging=True)
# Adjust accelerated aging parameters for demonstration if necessary, 
# but we will use the instantaneous rate dQ/dt from the model.

def calculate_aging_rate_per_day(soc: float, temp_c: float) -> dict:
    """
    Calculate capacity loss per day for a given static condition (Calendar Aging).
    """
    temp_k = 273.15 + temp_c
    
    # Using the battery model's aging function
    # compute_aging_rates(params, q, T, I, tau)
    # I = 0 for calendar aging
    # tau = 1 day (assumed starting reference)
    
    # Correct signature: compute_aging_rates(params, q, T, I, tau)
    dQ_dt, dR_dt = compute_aging_rates(bp, soc, temp_k, I=0.0, tau=86400.0 * 30) # Assume 1 month in
    
    # With corrected k_cal_Q = 6e-6, the model now produces realistic values directly.
    # No artificial scaling needed anymore.
    
    # dQ_dt is in Ah/s. Convert to % per year for readability
    # Annual Loss % = (dQ_dt * 365 * 24 * 3600) / Q_nom * 100
    
    loss_ah_per_year = dQ_dt * (365 * 24 * 3600)
    loss_percent_year = (loss_ah_per_year / bp.Q_nom_Ah) * 100.0
    
    return {
        'SOC': f"{int(soc*100)}%",
        'Temp_C': temp_c,
        'Loss_Year_Pct': loss_percent_year
    }

# ==========================================
# 2. Run Matrix Simulation
# ==========================================
temps = [0, 15, 25, 35, 45]
socs = [0.2, 0.4, 0.6, 0.8, 1.0]

results = []
print("Running Calendar Aging Matrix...")

for t in temps:
    for s in socs:
        res = calculate_aging_rate_per_day(s, t)
        results.append(res)
        
df = pd.DataFrame(results)

# Create a Pivot Table for Heatmap
pivot_table = df.pivot(index='Temp_C', columns='SOC', values='Loss_Year_Pct')
# Reorder SOC columns
pivot_table = pivot_table[['20%', '40%', '60%', '80%', '100%']]
pivot_table = pivot_table.sort_index(ascending=False) # High temp on top

print("\n=== Annual Capacity Loss Forecast (%) ===")
print(pivot_table)
df.to_csv('results/battery_protection_advice.csv', index=False)
pivot_table.to_csv('results/battery_protection_matrix.csv')

# ==========================================
# 3. Visualization
# ==========================================
fig, ax = plt.subplots(figsize=(8, 6))

# Plot heatmap-like grid using simple text or imshow
im = ax.imshow(pivot_table.values, cmap='YlOrRd', aspect='auto')

# Add values
for i in range(len(pivot_table.index)):
    for j in range(len(pivot_table.columns)):
        val = pivot_table.iloc[i, j]
        text_color = "white" if val > pivot_table.max().max() * 0.5 else "black"
        ax.text(j, i, f"{val:.2f}%", ha="center", va="center", color=text_color, fontweight='bold')

# Labels
ax.set_xticks(np.arange(len(pivot_table.columns)))
ax.set_yticks(np.arange(len(pivot_table.index)))
ax.set_xticklabels(pivot_table.columns)
ax.set_yticklabels([f"{t}°C" for t in pivot_table.index])

ax.set_title("Battery Storage Guidelines: Annual Capacity Loss (%)", fontsize=14, pad=20)
ax.set_xlabel("State of Charge (SOC)")
ax.set_ylabel("Storage Temperature")

# Colorbar
cbar = ax.figure.colorbar(im, ax=ax)
cbar.ax.set_ylabel("Predicted Capacity Loss / Year (%)", rotation=-90, va="bottom")

plt.tight_layout()
output_path = 'plots/battery_protection_advice.png'
plt.savefig(output_path, dpi=300, facecolor='white')
print(f"Advice plot saved to {output_path}")

# ==========================================
# 4. Generate Text Advice
# ==========================================
print("\n=== Battery Protection Advice ===")
best_case = df.loc[df['Loss_Year_Pct'].idxmin()]
worst_case = df.loc[df['Loss_Year_Pct'].idxmin()] # wait, worst is max
worst_case = df.loc[df['Loss_Year_Pct'].idxmax()]

advice = f"""
BASED ON SIMULATION MODEL:

1. OPTIMAL STORAGE: 
   Keep battery at {best_case['SOC']} SOC and around {best_case['Temp_C']}°C.
   Predicted loss is only {best_case['Loss_Year_Pct']:.2f}% per year.

2. AVOID HEAT + HIGH CHARGE:
   Storing at {worst_case['SOC']} SOC and {worst_case['Temp_C']}°C is damaging.
   Predicted loss is {worst_case['Loss_Year_Pct']:.2f}% per year!

3. GENERAL RULE:
   - For long-term storage, discharge to ~40-60%.
   - Avoid leaving phone in hot cars (45°C+).
   - High charge (100%) accelerates aging significantly when warm.
"""
print(advice)
with open('results/battery_protection_advice.txt', 'w') as f:
    f.write(advice)
