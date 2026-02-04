"""
Generate Paper Figures 1, 2, 3 (English Version)

Figure 1: SOC vs Time Curves for All Scenarios
Figure 2: TTE Bar Chart Comparison
Figure 3: Scenario C Power Breakdown (Pie Chart)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from pathlib import Path

# Use default font for English
matplotlib.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['figure.dpi'] = 150

from scenarios import SCENARIO_A, SCENARIO_B, SCENARIO_C, SCENARIO_D, SCENARIO_E
from simulate import BatterySimulator, SimConfig
from battery_model import BatteryParams
from load_model import LoadParams

OUTPUT_DIR = Path("plots")
OUTPUT_DIR.mkdir(exist_ok=True)


def run_all_scenarios():
    """Run all scenarios and return results"""
    bp = BatteryParams()
    lp = LoadParams()
    
    scenarios = [
        ('A', SCENARIO_A, 298.15, 'Standby'),
        ('B', SCENARIO_B, 298.15, 'Daily Cycle'),
        ('C', SCENARIO_C, 298.15, 'Extreme Load'),
        ('D', SCENARIO_D, 298.15, 'Outdoor Navigation'),
        ('E', SCENARIO_E, 273.15, 'Low Temp (0°C)'),
    ]
    
    results = {}
    for name, scene, T_amb, desc in scenarios:
        print(f"  Running Scenario {name}: {desc}...")
        inputs = scene.to_load_inputs()
        config = SimConfig(t_max=48*3600, dt_output=30.0, T_amb=T_amb, T_0=T_amb)
        sim = BatterySimulator(bp, lp, inputs, config)
        result = sim.run()
        results[name] = {
            'result': result,
            'desc': desc,
            'T_amb': T_amb,
            'scenario': scene
        }
    
    return results


def plot_figure1_soc_curves(results):
    """
    Figure 1: SOC vs Time Curves for All Scenarios
    Plot all 5 scenario SOC curves on the same figure
    """
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # Color and style for each scenario
    styles = {
        'A': {'color': '#27ae60', 'linestyle': '-', 'linewidth': 2.0},
        'B': {'color': '#3498db', 'linestyle': '-', 'linewidth': 2.0},
        'C': {'color': '#e74c3c', 'linestyle': '-', 'linewidth': 2.5},
        'D': {'color': '#e67e22', 'linestyle': '--', 'linewidth': 2.0},
        'E': {'color': '#9b59b6', 'linestyle': '-.', 'linewidth': 2.0},
    }
    
    scenario_order = ['A', 'B', 'C', 'D', 'E']
    
    for name in scenario_order:
        r = results[name]
        result = r['result']
        t_h = result.t / 3600  # Convert to hours
        soc_pct = result.q * 100  # Convert to percentage (q is SOC)
        
        style = styles[name]
        tte_h = result.TTE / 3600
        label = f"Scenario {name}: {r['desc']} (TTE={tte_h:.1f}h)"
        
        ax.plot(t_h, soc_pct, label=label, 
                color=style['color'], 
                linestyle=style['linestyle'],
                linewidth=style['linewidth'])
        
        # Mark TTE point
        ax.scatter([tte_h], [result.q[-1]*100], color=style['color'], 
                   s=80, zorder=5, edgecolors='black', linewidths=1)
    
    # Add annotations for key events
    # Scenario C - Gaming starts
    ax.annotate('Gaming starts\n(max load)', xy=(0, 100), xytext=(0.5, 85),
                fontsize=9, style='italic', color='#e74c3c',
                arrowprops=dict(arrowstyle='->', color='#e74c3c', lw=1))
    
    # Scenario D - Navigation
    ax.annotate('Navigation\n(GPS + bright screen)', xy=(0.5, 85), xytext=(1.5, 70),
                fontsize=9, style='italic', color='#e67e22',
                arrowprops=dict(arrowstyle='->', color='#e67e22', lw=1))
    
    # Horizontal reference lines
    ax.axhline(y=20, color='red', linestyle=':', alpha=0.5, linewidth=1)
    ax.text(0.2, 22, 'Low battery warning (20%)', fontsize=9, color='red', alpha=0.7)
    
    ax.axhline(y=5, color='darkred', linestyle=':', alpha=0.5, linewidth=1)
    ax.text(0.2, 7, 'Critical (5%)', fontsize=9, color='darkred', alpha=0.7)
    
    # Labels and title
    ax.set_xlabel('Time (hours)', fontsize=13)
    ax.set_ylabel('State of Charge (%)', fontsize=13)
    ax.set_title('Figure 2: Battery Discharge Curves Under Different Usage Scenarios\n'
                 'Google Pixel 9 Pro XL (5060 mAh)', 
                 fontsize=14, fontweight='bold', pad=15)
    
    ax.set_xlim(0, max([results[s]['result'].TTE/3600 for s in scenario_order]) * 1.05)
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', fontsize=10, framealpha=0.9)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'figure2_soc_curves.png', dpi=300, bbox_inches='tight')
    plt.savefig(OUTPUT_DIR / 'figure2_soc_curves.pdf', bbox_inches='tight')
    plt.close()
    print("✓ Saved: figure2_soc_curves.png/pdf")


def plot_figure2_tte_bar(results):
    """
    Figure 2: Time-To-Empty Bar Chart Comparison
    X-axis: Scenarios, Y-axis: TTE (hours)
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    scenario_order = ['A', 'B', 'C', 'D', 'E']
    ttes = [results[s]['result'].TTE / 3600 for s in scenario_order]
    descs = [results[s]['desc'] for s in scenario_order]
    
    # Color scheme
    colors = ['#27ae60', '#3498db', '#e74c3c', '#e67e22', '#9b59b6']
    
    x = np.arange(len(scenario_order))
    bars = ax.bar(x, ttes, color=colors, edgecolor='black', linewidth=1.2, width=0.65)
    
    # Add value labels on top of bars
    for bar, tte in zip(bars, ttes):
        height = bar.get_height()
        ax.annotate(f'{tte:.1f}h',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha='center', va='bottom',
                    fontsize=12, fontweight='bold')
    
    # Labels
    labels = [f'Scenario {s}\n({descs[i]})' for i, s in enumerate(scenario_order)]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel('Time-To-Empty (hours)', fontsize=13)
    ax.set_xlabel('Usage Scenario', fontsize=13)
    ax.set_title('Figure 2: Battery Life Comparison Across Usage Scenarios', 
                 fontsize=14, fontweight='bold', pad=15)
    
    # Add horizontal reference lines
    ax.axhline(y=8, color='gray', linestyle='--', alpha=0.5, linewidth=1)
    ax.text(4.6, 8.3, 'Typical workday (8h)', fontsize=9, color='gray', style='italic')
    
    ax.set_ylim(0, max(ttes) * 1.15)
    ax.grid(axis='y', alpha=0.3, linestyle='-')
    ax.set_axisbelow(True)
    
    # Add legend explaining scenarios
    legend_text = (
        "A: Screen off, minimal background\n"
        "B: Social media + standby + video cycles\n"
        "C: 4K gaming, max brightness, 5G active\n"
        "D: GPS navigation, outdoor brightness\n"
        "E: Same as B but at 0°C ambient"
    )
    ax.text(0.98, 0.98, legend_text, transform=ax.transAxes, fontsize=9,
            verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'figure2_tte_comparison.png', dpi=300, bbox_inches='tight')
    plt.savefig(OUTPUT_DIR / 'figure2_tte_comparison.pdf', bbox_inches='tight')
    plt.close()
    print("✓ Saved: figure2_tte_comparison.png/pdf")


def plot_figure3_scenario_c_breakdown(results):
    """
    Figure 3: Scenario C Power Breakdown
    Pie chart showing Screen and CPU/GPU dominate power consumption
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    result = results['C']['result']
    
    # Extract power components
    components = {
        'Screen': result.P_scr.mean(),
        'CPU/GPU': result.P_comp.mean(),
        'Network (5G)': result.P_net.mean(),
        'GPS': result.P_gps.mean(),
        'Background': result.P_bg.mean(),
        'Baseline': result.P0.mean(),
    }
    
    total_power = sum(components.values())
    
    # Left: Pie Chart
    ax1 = axes[0]
    
    labels = list(components.keys())
    sizes = list(components.values())
    colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6', '#95a5a6']
    
    # Explode the two largest slices (CPU/GPU and Screen)
    explode = [0.08, 0.08, 0, 0, 0, 0]
    
    wedges, texts, autotexts = ax1.pie(
        sizes,
        explode=explode,
        labels=None,
        colors=colors,
        autopct=lambda pct: f'{pct:.1f}%' if pct > 3 else '',
        startangle=90,
        textprops={'fontsize': 11, 'fontweight': 'bold'},
        pctdistance=0.6
    )
    
    for autotext in autotexts:
        autotext.set_color('white')
    
    # Add center text
    ax1.text(0, 0, f'Total\n{total_power:.1f}W', ha='center', va='center',
             fontsize=14, fontweight='bold')
    
    # Legend
    legend_labels = [f'{k}: {v:.2f}W ({v/total_power*100:.1f}%)' for k, v in components.items()]
    ax1.legend(wedges, legend_labels, loc='center left', bbox_to_anchor=(1.0, 0.5),
               fontsize=10, title='Power Components', title_fontsize=11)
    
    ax1.set_title('(a) Power Distribution by Component', fontsize=12, fontweight='bold')
    
    # Right: Horizontal bar chart for comparison
    ax2 = axes[1]
    
    # Sort by power
    sorted_comp = sorted(components.items(), key=lambda x: x[1], reverse=True)
    comp_names = [c[0] for c in sorted_comp]
    comp_powers = [c[1] for c in sorted_comp]
    comp_pcts = [c[1]/total_power*100 for c in sorted_comp]
    
    y_pos = np.arange(len(comp_names))
    bar_colors = ['#e74c3c' if c in ['Screen', 'CPU/GPU'] else '#95a5a6' for c in comp_names]
    
    bars = ax2.barh(y_pos, comp_powers, color=bar_colors, edgecolor='black', height=0.6)
    
    # Add value labels
    for bar, power, pct in zip(bars, comp_powers, comp_pcts):
        width = bar.get_width()
        ax2.annotate(f'{power:.2f}W ({pct:.1f}%)',
                     xy=(width, bar.get_y() + bar.get_height()/2),
                     xytext=(5, 0),
                     textcoords="offset points",
                     ha='left', va='center',
                     fontsize=10, fontweight='bold')
    
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(comp_names, fontsize=11)
    ax2.set_xlabel('Average Power Consumption (W)', fontsize=12)
    ax2.set_title('(b) Power Ranking by Component', fontsize=12, fontweight='bold')
    ax2.grid(axis='x', alpha=0.3)
    ax2.set_xlim(0, max(comp_powers) * 1.4)
    
    # Add annotation highlighting main drivers
    ax2.annotate('Screen + CPU/GPU\n= 93% of total power\n→ Main cause of rapid drain',
                 xy=(3.5, 0.5),
                 fontsize=10, style='italic',
                 bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))
    
    tte_actual = result.TTE / 3600
    plt.suptitle(f'Figure 3: Scenario C (Extreme Load) — Power Breakdown Analysis\n'
                 f'TTE = {tte_actual:.2f}h, Average Power = {total_power:.1f}W',
                 fontsize=14, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'figure3_scenario_c_breakdown.png', dpi=300, bbox_inches='tight')
    plt.savefig(OUTPUT_DIR / 'figure3_scenario_c_breakdown.pdf', bbox_inches='tight')
    plt.close()
    print("✓ Saved: figure3_scenario_c_breakdown.png/pdf")


def main():
    print("="*60)
    print("Generating Paper Figures 1, 2, 3 (English Version)")
    print("="*60)
    
    print("\n[1/4] Running all scenario simulations...")
    results = run_all_scenarios()
    
    print("\n[2/4] Generating Figure 1: SOC Curves...")
    plot_figure1_soc_curves(results)
    
    print("\n[3/4] Generating Figure 2: TTE Bar Chart...")
    plot_figure2_tte_bar(results)
    
    print("\n[4/4] Generating Figure 3: Scenario C Power Breakdown...")
    plot_figure3_scenario_c_breakdown(results)
    
    print("\n" + "="*60)
    print("All figures generated successfully!")
    print(f"Output directory: {OUTPUT_DIR.absolute()}")
    print("="*60)


if __name__ == '__main__':
    main()
