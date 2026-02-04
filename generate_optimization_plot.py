
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from copy import deepcopy

from simulate import BatterySimulator, SimConfig
from battery_model import BatteryParams
from load_model import LoadParams, NetworkMode
from scenarios import get_scenario

# Set English fonts
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Segoe UI']
plt.rcParams['axes.unicode_minus'] = False

# ==========================================
# 1. Configuration
# ==========================================
print("Initializing Power Optimization Simulation...")
config = SimConfig(t_max=48*3600, dt_output=60.0, enable_aging=False)
bp = BatteryParams(enable_aging=False) 
lp = LoadParams()

# Base Scenario: Scenario B (Standard Daily Use)
# - 200 nits fixed for active periods
# - Standard CPU/Network
# - WiFi
base_scenario = get_scenario('b')

# ==========================================
# 2. Helper Functions
# ==========================================
def run_simulation(inputs, name):
    # Copy config to ensure isolation
    cfg = deepcopy(config)
    
    sim = BatterySimulator(bp, lp, inputs, cfg)
    result = sim.run()
    
    return {
        'name': name,
        'time_h': result.t / 3600.0,
        'soc': result.q * 100.0, # Convert to %
        'tte': result.TTE / 3600.0,
        'final_time': result.t[-1] / 3600.0
    }

def make_inputs(scale_d_comp=1.0, scale_d_bg=1.0, screen_nits=None):
    sc = deepcopy(base_scenario)
    
    # Get original functions
    f_d_comp = sc.d_comp
    f_d_bg = sc.d_bg

    # Apply scaling
    sc.d_comp = lambda t: float(np.clip(scale_d_comp * f_d_comp(t), 0.0, 1.0))
    sc.d_bg = lambda t: float(np.clip(scale_d_bg * f_d_bg(t), 0.0, 1.0))

    if screen_nits is not None:
        sc.screen_nits = float(screen_nits)
    
    return sc.to_load_inputs()

# ==========================================
# 3. Define Scenarios
# ==========================================

# Scenario 1: Baseline (User's current state)
# - Scenario B default (200 nits active / 0 nits standby)
# - 100% CPU/Background load
inputs_base = make_inputs(screen_nits=None, scale_d_comp=1.0, scale_d_bg=1.0)
res_base = run_simulation(inputs_base, "Baseline (Current Usage)")

# Scenario 2: Optimized (After accepting advice)
# - Reduce Brightness to 120 nits (Comfortable indoor)
# - BUT make_inputs helper needs upgrade to scale brightness instead of overriding it with static static nits
# - Let's redefine make_inputs for this specific need

def make_inputs_scaled(scale_d_comp=1.0, scale_d_bg=1.0, brightness_scale=1.0):
    sc = deepcopy(base_scenario)
    
    # Get original functions
    f_d_comp = sc.d_comp
    f_d_bg = sc.d_bg
    f_bri = sc.brightness # Now returns 0.2 / 0.0

    # Apply scaling
    sc.d_comp = lambda t: float(np.clip(scale_d_comp * f_d_comp(t), 0.0, 1.0))
    sc.d_bg = lambda t: float(np.clip(scale_d_bg * f_d_bg(t), 0.0, 1.0))
    
    # Scale brightness: 120 nits / 200 nits = 0.6 factor
    sc.brightness = lambda t: float(np.clip(brightness_scale * f_bri(t), 0.0, 1.0))

    # Ensure no static override
    sc.screen_nits = None
    
    return sc.to_load_inputs()

# Re-run Baseline with new helper
inputs_base = make_inputs_scaled(brightness_scale=1.0) # 200 nits (0.2)
res_base = run_simulation(inputs_base, "Baseline (Current Usage)")

# Re-run Optimized
# Target: 120 nits active. 
# Current active is 0.2 (200 nits). Scale = 120/200 = 0.6.
inputs_opt = make_inputs_scaled(brightness_scale=0.6, scale_d_comp=0.8, scale_d_bg=0.5)
res_opt = run_simulation(inputs_opt, "Optimized (Recommended)")

# ==========================================
# 4. Analysis & Output text
# ==========================================
tte_gain = res_opt['tte'] - res_base['tte']
pct_gain = (tte_gain / res_base['tte']) * 100.0

advice_text = f"""
=== SHORT-TERM BATTERY EXTENSION ADVICE ===

DIAGNOSIS:
Current TTE: {res_base['tte']:.2f} hours.
Primary Drain: High Screen Brightness (200 nits) & Unrestricted Background Activity.

RECOMMENDATIONS:
1. Dim Screen: Reduce brightness to ~120 nits (Indoor comfort level).
2. Low Power Mode: Restrict background apps & slightly throttle CPU.

EXPECTED RESULT:
New TTE: {res_opt['tte']:.2f} hours.
IMPROVEMENT: +{tte_gain:.2f} hours (+{pct_gain:.1f}%)!
"""
print(advice_text)
with open('results/optimization_advice.txt', 'w') as f:
    f.write(advice_text)

# ==========================================
# 5. Visualization (SOC Curve Comparison)
# ==========================================
fig, ax = plt.subplots(figsize=(10, 6))

# Plot Baseline
ax.plot(res_base['time_h'], res_base['soc'], 
        label=f"Before: {res_base['tte']:.1f}h", 
        color='gray', linestyle='--', linewidth=2)

# Plot Optimized
ax.plot(res_opt['time_h'], res_opt['soc'], 
        label=f"After: {res_opt['tte']:.1f}h (+{tte_gain:.1f}h)", 
        color='#2ca02c', linewidth=2.5)

# Add TTE annotations
ax.scatter([res_base['tte']], [0], color='gray', s=100, zorder=5)
ax.scatter([res_opt['tte']], [0], color='#2ca02c', s=100, zorder=5)

# Styling
ax.set_title("Impact of Accepting Battery Advice (Scenario B)", fontsize=14, pad=15)
ax.set_xlabel("Time (hours)", fontsize=12)
ax.set_ylabel("State of Charge (%)", fontsize=12)
ax.set_xlim(0, max(res_opt['tte'], res_base['tte']) * 1.1)
ax.set_ylim(0, 105)
ax.grid(True, linestyle='--', alpha=0.5)
ax.legend(fontsize=11, loc='upper right')

# Fill area between curves to show gained energy
# Need to interpolate to fill correctly if time arrays differ
# Simple approach: standard fill for the duration both exist
common_time = np.linspace(0, res_base['tte'], 100)
# Interpolate SOCs
soc_base_interp = np.interp(common_time, res_base['time_h'], res_base['soc'])
soc_opt_interp = np.interp(common_time, res_opt['time_h'], res_opt['soc'])
ax.fill_between(common_time, soc_base_interp, soc_opt_interp, color='#2ca02c', alpha=0.1, label='Gained Runtime')

# Text Annotation for gain
mid_time = res_base['tte'] * 0.5
mid_soc_base = np.interp(mid_time, res_base['time_h'], res_base['soc'])
mid_soc_opt = np.interp(mid_time, res_opt['time_h'], res_opt['soc'])
ax.annotate(f"Higher SOC retention\n(Save {mid_soc_opt - mid_soc_base:.1f}%)", 
            xy=(mid_time, (mid_soc_base + mid_soc_opt)/2),
            ha='center', va='center', color='green', fontweight='bold',
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="green", alpha=0.8))

plt.tight_layout()
output_path = 'plots/optimization_comparison.png'
plt.savefig(output_path, dpi=300, facecolor='white')
print(f"Comparison plot saved to {output_path}")

