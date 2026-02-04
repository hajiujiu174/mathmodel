"""
Generate power breakdown pie charts for each scenario

Show the specific drivers of rapid battery drain in each scenario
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
    """Run all scenarios"""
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
            'T_amb': T_amb
        }
    
    return results


def plot_all_power_breakdown_pies(results):
    """Plot power breakdown pie chart for each scenario"""
    
    # Define component colors
    component_colors = {
        'Screen': '#e74c3c',
        'CPU/GPU': '#3498db', 
        'Network': '#2ecc71',
        'GPS': '#f39c12',
        'Background': '#9b59b6',
        'Baseline': '#95a5a6',
    }
    
    fig, axes = plt.subplots(2, 3, figsize=(16, 11))
    axes = axes.flatten()
    
    scenario_order = ['A', 'B', 'C', 'D', 'E']
    
    for idx, name in enumerate(scenario_order):
        ax = axes[idx]
        r = results[name]
        result = r['result']
        
        # Extract average power for each component
        components = {
            'Screen': result.P_scr.mean(),
            'CPU/GPU': result.P_comp.mean(),
            'Network': result.P_net.mean(),
            'GPS': result.P_gps.mean(),
            'Background': result.P_bg.mean(),
            'Baseline': result.P0.mean(),
        }
        
        # Filter out components with near-zero power
        components_filtered = {k: v for k, v in components.items() if v > 0.005}
        
        labels = list(components_filtered.keys())
        sizes = list(components_filtered.values())
        total = sum(sizes)
        colors = [component_colors[k] for k in labels]
        
        # Highlight the largest component
        max_idx = sizes.index(max(sizes))
        explode = [0.05 if i == max_idx else 0 for i in range(len(sizes))]
        
        # Draw pie chart
        wedges, texts, autotexts = ax.pie(
            sizes, 
            explode=explode,
            labels=None,
            colors=colors,
            autopct=lambda pct: f'{pct:.1f}%' if pct > 5 else '',
            startangle=90,
            textprops={'fontsize': 9, 'fontweight': 'bold'}
        )
        
        # Set autopct text color to white
        for autotext in autotexts:
            autotext.set_color('white')
        
        # Title
        tte_h = result.TTE / 3600
        ax.set_title(f'Scenario {name}: {r["desc"]}\nTTE={tte_h:.1f}h, P_avg={total:.2f}W', 
                     fontsize=12, fontweight='bold')
        
        # Add legend
        legend_labels = [f'{k}: {v:.3f}W ({v/total*100:.1f}%)' for k, v in components_filtered.items()]
        ax.legend(wedges, legend_labels, loc='center left', bbox_to_anchor=(0.95, 0.5), fontsize=8)
    
    # Hide the 6th subplot
    axes[5].axis('off')
    
    # Add summary table in the 6th position
    ax_table = axes[5]
    
    # Create table data
    table_data = []
    headers = ['Scenario', 'TTE(h)', 'P_avg', 'Main Driver', 'Ratio']
    
    for name in scenario_order:
        r = results[name]
        result = r['result']
        
        components = {
            'Screen': result.P_scr.mean(),
            'CPU/GPU': result.P_comp.mean(),
            'Network': result.P_net.mean(),
            'GPS': result.P_gps.mean(),
            'Background': result.P_bg.mean(),
            'Baseline': result.P0.mean(),
        }
        
        total = sum(components.values())
        max_comp = max(components.items(), key=lambda x: x[1])
        
        table_data.append([
            f'{name}',
            f'{result.TTE/3600:.1f}',
            f'{total:.2f}W',
            max_comp[0],
            f'{max_comp[1]/total*100:.0f}%'
        ])
    
    # Draw table
    table = ax_table.table(
        cellText=table_data,
        colLabels=headers,
        loc='center',
        cellLoc='center',
        colColours=['#f0f0f0']*5
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.8)
    ax_table.set_title('Summary of Main Power Drain Drivers', fontsize=12, fontweight='bold', y=0.85)
    
    plt.suptitle('Power Breakdown Analysis by Usage Scenario\n— Identifying Drivers of Rapid Battery Drain', 
                 fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    plt.savefig(OUTPUT_DIR / 'figure_all_power_breakdown.png', dpi=300, bbox_inches='tight')
    plt.savefig(OUTPUT_DIR / 'figure_all_power_breakdown.pdf', bbox_inches='tight')
    plt.close()
    print("✓ Saved: figure_all_power_breakdown.png/pdf")


def plot_power_comparison_stacked_bar(results):
    """Stacked bar chart comparing power composition across scenarios"""
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    scenario_order = ['A', 'B', 'C', 'D', 'E']
    x = np.arange(len(scenario_order))
    width = 0.6
    
    # Extract power for each component
    components_list = ['Screen', 'CPU/GPU', 'Network', 'GPS', 'Background', 'Baseline']
    colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6', '#95a5a6']
    
    data = {comp: [] for comp in components_list}
    ttes = []
    
    for name in scenario_order:
        result = results[name]['result']
        data['Screen'].append(result.P_scr.mean())
        data['CPU/GPU'].append(result.P_comp.mean())
        data['Network'].append(result.P_net.mean())
        data['GPS'].append(result.P_gps.mean())
        data['Background'].append(result.P_bg.mean())
        data['Baseline'].append(result.P0.mean())
        ttes.append(result.TTE / 3600)
    
    # Draw stacked bar chart
    bottom = np.zeros(len(scenario_order))
    for comp, color in zip(components_list, colors):
        values = data[comp]
        ax.bar(x, values, width, label=comp, bottom=bottom, color=color, edgecolor='white', linewidth=0.5)
        bottom += values
    
    # Annotate total power above bars
    for i, (total, tte) in enumerate(zip(bottom, ttes)):
        ax.annotate(f'{total:.2f}W\n({tte:.1f}h)', 
                    xy=(i, total), xytext=(0, 5),
                    textcoords='offset points', ha='center', va='bottom',
                    fontsize=9, fontweight='bold')
    
    # Set labels
    labels = [f"Scenario {name}\n{results[name]['desc']}" for name in scenario_order]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel('Average Power (W)', fontsize=12)
    ax.set_title('Stacked Power Composition Comparison by Scenario', fontsize=14, fontweight='bold')
    ax.legend(loc='upper left', fontsize=9)
    ax.set_ylim(0, max(bottom) * 1.15)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'figure_power_stacked_bar.png', dpi=300, bbox_inches='tight')
    plt.savefig(OUTPUT_DIR / 'figure_power_stacked_bar.pdf', bbox_inches='tight')
    plt.close()
    print("✓ Saved: figure_power_stacked_bar.png/pdf")


def plot_energy_consumption_breakdown(results):
    """Energy consumption breakdown (considering time)"""
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    scenario_order = ['A', 'B', 'C', 'D', 'E']
    components_list = ['Screen', 'CPU/GPU', 'Network', 'GPS', 'Background', 'Baseline']
    colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6', '#95a5a6']
    
    # Left plot: Total energy consumption by scenario
    ax1 = axes[0]
    
    energy_data = {comp: [] for comp in components_list}
    total_energies = []
    
    for name in scenario_order:
        result = results[name]['result']
        tte_h = result.TTE / 3600
        
        energy_data['Screen'].append(result.P_scr.mean() * tte_h)
        energy_data['CPU/GPU'].append(result.P_comp.mean() * tte_h)
        energy_data['Network'].append(result.P_net.mean() * tte_h)
        energy_data['GPS'].append(result.P_gps.mean() * tte_h)
        energy_data['Background'].append(result.P_bg.mean() * tte_h)
        energy_data['Baseline'].append(result.P0.mean() * tte_h)
        
        total = sum([energy_data[comp][-1] for comp in components_list])
        total_energies.append(total)
    
    x = np.arange(len(scenario_order))
    width = 0.6
    bottom = np.zeros(len(scenario_order))
    
    for comp, color in zip(components_list, colors):
        values = energy_data[comp]
        ax1.bar(x, values, width, label=comp, bottom=bottom, color=color, edgecolor='white')
        bottom += values
    
    for i, total in enumerate(total_energies):
        ax1.annotate(f'{total:.1f}Wh', xy=(i, total), xytext=(0, 5),
                     textcoords='offset points', ha='center', fontsize=9, fontweight='bold')
    
    labels = [f"Scenario {name}" for name in scenario_order]
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel('Cumulative Energy Consumption (Wh)', fontsize=11)
    ax1.set_title('Energy Consumption Breakdown by Scenario', fontsize=12, fontweight='bold')
    ax1.legend(loc='upper right', fontsize=8)
    ax1.grid(axis='y', alpha=0.3)
    
    # Right plot: Power percentage comparison (heatmap style)
    ax2 = axes[1]
    
    # Build percentage matrix
    pct_matrix = []
    for name in scenario_order:
        result = results[name]['result']
        components = [
            result.P_scr.mean(),
            result.P_comp.mean(),
            result.P_net.mean(),
            result.P_gps.mean(),
            result.P_bg.mean(),
            result.P0.mean(),
        ]
        total = sum(components)
        pct = [c/total*100 for c in components]
        pct_matrix.append(pct)
    
    pct_matrix = np.array(pct_matrix)
    
    im = ax2.imshow(pct_matrix.T, cmap='YlOrRd', aspect='auto')
    
    # Add value annotations
    for i in range(len(scenario_order)):
        for j in range(len(components_list)):
            val = pct_matrix[i, j]
            color = 'white' if val > 30 else 'black'
            ax2.text(i, j, f'{val:.0f}%', ha='center', va='center', 
                     fontsize=10, fontweight='bold', color=color)
    
    ax2.set_xticks(np.arange(len(scenario_order)))
    ax2.set_xticklabels([f'Scenario {s}' for s in scenario_order])
    ax2.set_yticks(np.arange(len(components_list)))
    ax2.set_yticklabels(components_list)
    ax2.set_title('Power Percentage Heatmap (%)', fontsize=12, fontweight='bold')
    
    cbar = plt.colorbar(im, ax=ax2, shrink=0.8)
    cbar.set_label('Percentage (%)', fontsize=10)
    
    plt.suptitle('Battery Drain Driver Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    plt.savefig(OUTPUT_DIR / 'figure_energy_breakdown.png', dpi=300, bbox_inches='tight')
    plt.savefig(OUTPUT_DIR / 'figure_energy_breakdown.pdf', bbox_inches='tight')
    plt.close()
    print("✓ Saved: figure_energy_breakdown.png/pdf")


def print_analysis_summary(results):
    """Print analysis summary"""
    
    print("\n" + "="*80)
    print("Battery Drain Driver Analysis Summary")
    print("="*80)
    
    scenario_order = ['A', 'B', 'C', 'D', 'E']
    
    for name in scenario_order:
        r = results[name]
        result = r['result']
        
        components = {
            'Screen': result.P_scr.mean(),
            'CPU/GPU': result.P_comp.mean(),
            'Network': result.P_net.mean(),
            'GPS': result.P_gps.mean(),
            'Background': result.P_bg.mean(),
            'Baseline': result.P0.mean(),
        }
        
        total = sum(components.values())
        sorted_comp = sorted(components.items(), key=lambda x: x[1], reverse=True)
        
        print(f"\n[Scenario {name}: {r['desc']}]")
        print(f"  TTE: {result.TTE/3600:.2f}h | Total Power: {total:.3f}W")
        print(f"  Power Ranking:")
        for i, (comp_name, power) in enumerate(sorted_comp[:3], 1):
            pct = power / total * 100
            print(f"    {i}. {comp_name}: {power:.3f}W ({pct:.1f}%)")
        
        # Main driver analysis
        main_driver = sorted_comp[0][0]
        main_pct = sorted_comp[0][1] / total * 100
        
        if name == 'A':
            print(f"  Analysis: In standby mode, screen is off. CPU/GPU and network maintain")
            print(f"            minimal power. Background and baseline dominate at {total:.2f}W total.")
        elif name == 'B':
            print(f"  Analysis: Daily mixed usage. CPU/GPU accounts for {main_pct:.0f}%.")
            print(f"            Cyclic social/standby/video switching, power 2-3W, ~7-8h battery life.")
        elif name == 'C':
            print(f"  Analysis: Extreme load - Screen({sorted_comp[0][1]:.1f}W)+CPU/GPU({sorted_comp[1][1]:.1f}W)")
            print(f"            account for {(sorted_comp[0][1]+sorted_comp[1][1])/total*100:.0f}% of total, main cause of rapid drain.")
        elif name == 'D':
            print(f"  Analysis: Navigation - GPS({result.P_gps.mean():.2f}W) continuously active,")
            print(f"            plus high-brightness screen({sorted_comp[0][1]:.1f}W), power exceeds 6W.")
        elif name == 'E':
            print(f"  Analysis: 0°C low temp causes +85% internal resistance, -15% capacity.")
            print(f"            Same load yields ~15% shorter battery life than room temp.")
    
    print("\n" + "="*80)


def main():
    print("="*60)
    print("Generating Power Breakdown Charts for All Scenarios")
    print("="*60)
    
    print("\n[1/4] Running all scenario simulations...")
    results = run_all_scenarios()
    
    print("\n[2/4] Generating pie charts for each scenario...")
    plot_all_power_breakdown_pies(results)
    
    print("\n[3/4] Generating stacked bar chart...")
    plot_power_comparison_stacked_bar(results)
    
    print("\n[4/4] Generating energy breakdown chart...")
    plot_energy_consumption_breakdown(results)
    
    # Print analysis summary
    print_analysis_summary(results)
    
    print("\n" + "="*60)
    print("All charts generated successfully!")
    print(f"Output directory: {OUTPUT_DIR.absolute()}")
    print("="*60)


if __name__ == '__main__':
    main()
