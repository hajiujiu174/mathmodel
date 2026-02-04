"""
生成老化模型长期寿命仿真图像
使用新的半经验模型 (Semi-empirical Model)
"""
import sys
[sys.modules.pop(k) for k in list(sys.modules.keys()) if 'battery' in k]

import numpy as np
import matplotlib.pyplot as plt
from battery_model import calculate_degradation, calc_lifespan

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 定义场景 (温度°C, SOC, 每天循环次数, 平均电流)
scenarios = {
    'Optimal (0°C, 20% SOC, Light)': {'temp_c': 0, 'soc': 0.2, 'cycles': 0.3, 'current': 0.3},
    'Good (15°C, 40% SOC, Normal)': {'temp_c': 15, 'soc': 0.4, 'cycles': 0.5, 'current': 0.5},
    'Normal (25°C, 50% SOC, Normal)': {'temp_c': 25, 'soc': 0.5, 'cycles': 1.0, 'current': 1.0},
    'Heavy (35°C, 80% SOC, Heavy)': {'temp_c': 35, 'soc': 0.8, 'cycles': 2.0, 'current': 1.5},
    'Worst (45°C, 100% SOC, Gaming)': {'temp_c': 45, 'soc': 1.0, 'cycles': 3.0, 'current': 2.0},
}

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Plot 1: Capacity fade over time
ax1 = axes[0, 0]
years_arr = np.linspace(0, 4, 200)

for name, p in scenarios.items():
    losses = [calculate_degradation(p['soc'], p['temp_c'], p['current'], y, p['cycles'])[0] for y in years_arr]
    ax1.plot(years_arr, losses, label=name, linewidth=2)

ax1.axhline(y=20, color='r', linestyle='--', alpha=0.7, label='20% EOL')
ax1.set_xlabel('Time (Years)', fontsize=12)
ax1.set_ylabel('Capacity Loss (%)', fontsize=12)
ax1.set_title('Battery Capacity Degradation Over Time', fontsize=14)
ax1.legend(loc='upper left', fontsize=9)
ax1.grid(True, alpha=0.3)
ax1.set_xlim([0, 4])
ax1.set_ylim([0, 50])

# Plot 2: SOH over time
ax2 = axes[0, 1]
for name, p in scenarios.items():
    soh = [100 - calculate_degradation(p['soc'], p['temp_c'], p['current'], y, p['cycles'])[0] for y in years_arr]
    ax2.plot(years_arr, soh, label=name, linewidth=2)

ax2.axhline(y=80, color='r', linestyle='--', alpha=0.7, label='80% EOL')
ax2.set_xlabel('Time (Years)', fontsize=12)
ax2.set_ylabel('State of Health (%)', fontsize=12)
ax2.set_title('Battery State of Health (SOH) Over Time', fontsize=14)
ax2.legend(loc='lower left', fontsize=9)
ax2.grid(True, alpha=0.3)
ax2.set_xlim([0, 4])
ax2.set_ylim([50, 100])

# Plot 3: Temperature effect (柱状图)
ax3 = axes[1, 0]
temps_c = np.arange(-10, 51, 10)
years_to_80 = [calc_lifespan(0.5, t) for t in temps_c]

for t, y in zip(temps_c, years_to_80):
    print(f'{t:3d}°C: {y:.2f} years')

colors = plt.cm.coolwarm(np.linspace(0, 1, len(temps_c)))
bars = ax3.bar([f'{t}°C' for t in temps_c], years_to_80, color=colors, edgecolor='black')
ax3.set_xlabel('Temperature (°C)', fontsize=12)
ax3.set_ylabel('Years to 80% SOH', fontsize=12)
ax3.set_title('Battery Lifespan vs Temperature', fontsize=14)
ax3.grid(True, alpha=0.3, axis='y')
ax3.set_ylim([0, max(years_to_80) * 1.1])

for bar, val in zip(bars, years_to_80):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, f'{val:.1f}', ha='center', fontsize=9)

# Plot 4: SOC effect (柱状图)
ax4 = axes[1, 1]
socs = np.arange(0.1, 1.01, 0.1)
annual_loss = [calculate_degradation(s, 25, 1.0, 1.0, 1.0)[0] for s in socs]

colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(socs)))
ax4.bar([f'{int(s*100)}%' for s in socs], annual_loss, color=colors, edgecolor='black')
ax4.set_xlabel('Average SOC Level', fontsize=12)
ax4.set_ylabel('Annual Capacity Loss (%)', fontsize=12)
ax4.set_title('Annual Degradation vs SOC Level (25°C)', fontsize=14)
ax4.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('plots/aging_lifetime_simulation.png', dpi=150, bbox_inches='tight')
plt.savefig('plots/aging_lifetime_simulation.pdf', bbox_inches='tight')
print('\nSaved: plots/aging_lifetime_simulation.png')

# ========== 第二组图：详细分析 ==========
fig2 = plt.figure(figsize=(14, 5))

# Plot A: 日历 vs 循环老化分解
ax_a = fig2.add_subplot(131)
years = 3
years_arr2 = np.linspace(0, years, 100)

cal_losses = []
cyc_losses = []
total_losses = []

for y in years_arr2:
    total, cal, cyc = calculate_degradation(0.5, 25, 1.0, y, 1.0)
    cal_losses.append(cal)
    cyc_losses.append(cyc)
    total_losses.append(total)

ax_a.fill_between(years_arr2, 0, cal_losses, alpha=0.7, label='Calendar Aging', color='steelblue')
ax_a.fill_between(years_arr2, cal_losses, total_losses, alpha=0.7, label='Cyclic Aging', color='coral')
ax_a.plot(years_arr2, total_losses, 'k-', linewidth=2, label='Total')
ax_a.set_xlabel('Time (Years)', fontsize=12)
ax_a.set_ylabel('Capacity Loss (%)', fontsize=12)
ax_a.set_title('Aging Components Breakdown', fontsize=14)
ax_a.legend(loc='upper left')
ax_a.grid(True, alpha=0.3)
ax_a.set_xlim([0, years])

# Plot B: 热力图 - Years to 80% SOH
ax_b = fig2.add_subplot(132)
temps = np.arange(0, 46, 5)
socs = np.arange(0.2, 1.01, 0.1)
lifespan_matrix = np.zeros((len(temps), len(socs)))

for i, temp_c in enumerate(temps):
    for j, soc in enumerate(socs):
        lifespan_matrix[i, j] = calc_lifespan(soc, temp_c)

im = ax_b.imshow(lifespan_matrix, aspect='auto', origin='lower', 
                extent=[20, 100, 0, 45], cmap='RdYlGn')
ax_b.set_xlabel('SOC Level (%)', fontsize=12)
ax_b.set_ylabel('Temperature (°C)', fontsize=12)
ax_b.set_title('Years to 80% SOH', fontsize=14)
cbar = plt.colorbar(im, ax=ax_b)
cbar.set_label('Years', fontsize=10)

# Plot C: 使用强度效应
ax_c = fig2.add_subplot(133)
currents = [0.2, 0.5, 1.0, 1.5, 2.0]
labels = ['Very Light (0.2A)', 'Light (0.5A)', 'Normal (1.0A)', 'Heavy (1.5A)', 'Gaming (2.0A)']
colors_c = ['green', 'lightgreen', 'gold', 'orange', 'red']
cycles_map = [0.3, 0.5, 1.0, 2.0, 3.0]

for curr, label, color, cyc in zip(currents, labels, colors_c, cycles_map):
    losses = [calculate_degradation(0.5, 25, curr, y, cyc)[0] for y in years_arr2]
    ax_c.plot(years_arr2, losses, label=label, linewidth=2, color=color)

ax_c.axhline(y=20, color='r', linestyle='--', alpha=0.7)
ax_c.set_xlabel('Time (Years)', fontsize=12)
ax_c.set_ylabel('Capacity Loss (%)', fontsize=12)
ax_c.set_title('Usage Intensity Effect', fontsize=14)
ax_c.legend(loc='upper left', fontsize=9)
ax_c.grid(True, alpha=0.3)
ax_c.set_xlim([0, years])

plt.tight_layout()
plt.savefig('plots/aging_detailed_analysis.png', dpi=150, bbox_inches='tight')
plt.savefig('plots/aging_detailed_analysis.pdf', bbox_inches='tight')
print('Saved: plots/aging_detailed_analysis.png')

plt.close('all')
print('\nDone!')
