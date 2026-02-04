
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from copy import deepcopy

from simulate import BatterySimulator, SimConfig
from battery_model import BatteryParams
from load_model import LoadParams, NetworkMode
from scenarios import get_scenario

# Set font to a standard English font
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Segoe UI']
plt.rcParams['axes.unicode_minus'] = False

# ==========================================
# 1. Simulation Config
# ==========================================
print("Initializing simulation model...")
config = SimConfig(t_max=48*3600, dt_output=60.0, enable_aging=False)
bp = BatteryParams(enable_aging=False)
lp = LoadParams()
base_scenario = get_scenario('b')

# ==========================================
# 2. Helper Functions
# ==========================================
def run_tte(inputs, T_amb=None):
    # Create a copy of config to avoid side effects
    cfg = deepcopy(config)
    if T_amb is not None:
        cfg.T_amb = T_amb
    
    sim = BatterySimulator(bp, lp, inputs, cfg)
    result = sim.run()
    return result.TTE / 3600.0

def make_inputs(scale_d_comp=1.0, scale_u_tx=1.0, scale_d_bg=1.0, screen_nits=None, network_mode=None):
    sc = deepcopy(base_scenario)
    if network_mode is not None:
        sc.network_mode = network_mode
    
    # Get original functions
    f_d_comp = sc.d_comp
    f_u_tx = sc.u_tx
    f_d_bg = sc.d_bg

    # Apply scaling
    sc.d_comp = lambda t: float(np.clip(scale_d_comp * f_d_comp(t), 0.0, 1.0))
    sc.u_tx = lambda t: float(np.clip(scale_u_tx * f_u_tx(t), 0.0, 1.0))
    sc.d_bg = lambda t: float(np.clip(scale_d_bg * f_d_bg(t), 0.0, 1.0))

    if screen_nits is not None:
        sc.screen_nits = float(screen_nits)
    
    return sc.to_load_inputs()

# ==========================================
# 3. Run Sensitivity Analysis
# ==========================================
rows = []
print("Running sensitivity analysis...")

# A) Screen Brightness
print("  - Analyzing Screen Brightness...")
for nits in [50, 100, 150, 200, 250, 300]:
    inputs = make_inputs(screen_nits=nits, network_mode=NetworkMode.WIFI)
    tte = run_tte(inputs)
    rows.append({'factor': 'Screen Brightness (nits)', 'x_val': nits, 'label': f'{nits}', 'TTE_hours': tte})

# B) CPU Duty Cycle Scaling
print("  - Analyzing CPU Scaling...")
for s in [0.6, 0.8, 1.0, 1.2, 1.4]:
    inputs = make_inputs(scale_d_comp=s, network_mode=NetworkMode.WIFI)
    tte = run_tte(inputs)
    rows.append({'factor': 'CPU Load Scaling', 'x_val': s, 'label': f'{s:.1f}x', 'TTE_hours': tte})

# C) Network Duty Cycle Scaling
print("  - Analyzing Network Scaling...")
for s in [0.6, 0.8, 1.0, 1.2, 1.4]:
    inputs = make_inputs(scale_u_tx=s, network_mode=NetworkMode.WIFI)
    tte = run_tte(inputs)
    rows.append({'factor': 'Network Load Scaling', 'x_val': s, 'label': f'{s:.1f}x', 'TTE_hours': tte})

# D) Background Duty Cycle Scaling
print("  - Analyzing Background Scaling...")
for s in [0.6, 0.8, 1.0, 1.2, 1.4]:
    inputs = make_inputs(scale_d_bg=s, network_mode=NetworkMode.WIFI)
    tte = run_tte(inputs)
    rows.append({'factor': 'Background Load Scaling', 'x_val': s, 'label': f'{s:.1f}x', 'TTE_hours': tte})

# E) Network Mode
print("  - Analyzing Network Mode...")
# Mapping for line plot: 1=WiFi, 2=4G, 3=5G
net_modes = [(NetworkMode.WIFI,'WiFi', 1), (NetworkMode.LTE_4G,'4G', 2), (NetworkMode.NR_5G,'5G', 3)]
for mode, label, idx in net_modes:
    inputs = make_inputs(network_mode=mode)
    tte = run_tte(inputs)
    rows.append({'factor': 'Network Mode', 'x_val': idx, 'label': label, 'TTE_hours': tte})

# F) Ambient Temperature
print("  - Analyzing Temperature...")
for temp_c in [0, 10, 25, 35, 45]:
    inputs = make_inputs(network_mode=NetworkMode.WIFI)
    tte = run_tte(inputs, T_amb=273.15 + temp_c)
    rows.append({'factor': 'Ambient Temperature (°C)', 'x_val': temp_c, 'label': f'{temp_c}°C', 'TTE_hours': tte})

result_df = pd.DataFrame(rows)
result_df.to_csv('results/scenario_b_factor_sensitivity.csv', index=False, encoding='utf-8-sig')

# ==========================================
# 4. Statistical Analysis
# ==========================================
# Calculate range and percentage impact
summary = result_df.groupby('factor')['TTE_hours'].agg(['min','max', 'mean'])
summary['range'] = summary['max'] - summary['min']
# Impact Percentage: (Max - Min) / Max * 100%
summary['impact_percent'] = (summary['range'] / summary['max']) * 100.0
summary = summary.sort_values('range', ascending=False)

print("\n=== Sensitivity Analysis Summary ===")
print(summary)
summary.to_csv('results/scenario_b_factor_sensitivity_summary.csv', encoding='utf-8-sig')

# ==========================================
# 5. Plotting (Line Chart + Percentages)
# ==========================================
factors = result_df['factor'].unique()
fig, axes = plt.subplots(len(factors), 1, figsize=(10, 3.5*len(factors)), sharex=False)
if len(factors) == 1:
    axes = [axes]

# Colors
line_color = '#C44E52'
marker_color = '#C44E52'

for ax, factor in zip(axes, factors):
    sub = result_df[result_df['factor'] == factor]
    
    # Get stats
    stats = summary.loc[factor]
    range_val = stats['range']
    impact_pct = stats['impact_percent']
    
    # Title with impact
    title_str = f"{factor} (Range: {range_val:.2f}h, Impact: {impact_pct:.1f}%)"
    ax.set_title(title_str, fontsize=12, pad=10)
    
    # Plot Line
    ax.plot(sub['label'], sub['TTE_hours'], marker='o', linestyle='-', linewidth=2, color=line_color, label='TTE (Line)')
    
    ax.set_ylabel('Battery Life TTE (hours)')
    ax.grid(True, linestyle='--', alpha=0.5)
    
    # Annotate values
    for i, row in sub.iterrows():
        ax.annotate(f"{row['TTE_hours']:.1f}h", 
                    (row['label'], row['TTE_hours']),
                    textcoords="offset points", 
                    xytext=(0,10), 
                    ha='center',
                    color='black',
                    fontsize=9)
    
    # Annotate percentage diff relative to MIN (improvement potential)
    # or relative to Mean. Let's stick to relative to Min to show "increase" or Max to show "loss".
    # User asked for "calculate a percentage".
    # Let's show % difference from the minimum TTE in this group.
    base_val = sub['TTE_hours'].min()
    for i, row in sub.iterrows():
        pct_diff = (row['TTE_hours'] - base_val) / base_val * 100
        if pct_diff > 0.1: # ignore small diffs
            ax.annotate(f"+{pct_diff:.1f}%", 
                        (row['label'], row['TTE_hours']),
                        textcoords="offset points", 
                        xytext=(0,-15), 
                        ha='center',
                        color='blue',
                        fontsize=8)

plt.tight_layout()
output_path = 'plots/scenario_b_factor_sensitivity_line.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
print(f"\nPlot saved to: {output_path}")
