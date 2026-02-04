"""
绘图模块 v2.1

生成各类可视化图表：
- SOC/V/T/I/P 时间序列
- 功率分量堆叠图
- TTE 场景比较条形图
- 蒙特卡洛分布直方图
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes
from typing import Dict, List, Tuple, Optional
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def plot_timeseries(df: pd.DataFrame,
                    title: str = "Battery Simulation",
                    output_path: Optional[str] = None,
                    figsize: Tuple[float, float] = (12, 10)) -> Figure:
    """
    绘制 SOC/V/T/I 时间序列
    
    参数:
        df: simulate.run() 返回的 DataFrame
        title: 图表标题
        output_path: 保存路径（可选）
        figsize: 图形尺寸
    
    返回:
        Figure 对象
    """
    fig, axes = plt.subplots(4, 1, figsize=figsize, sharex=True)
    
    # 支持多种列名格式
    if 't_hours' in df.columns:
        t_hours = df['t_hours']
    elif 't_s' in df.columns:
        t_hours = df['t_s'] / 3600
    else:
        t_hours = df['t'] / 3600
    
    # SOC
    ax = axes[0]
    q_col = 'q_Ah' if 'q_Ah' in df.columns else 'q'
    q_data = df[q_col]
    soc = q_data / q_data.iloc[0] * 100 if q_data.iloc[0] > 0 else q_data
    ax.plot(t_hours, soc, 'b-', linewidth=1.5)
    ax.set_ylabel('SOC (%)', fontsize=11)
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)
    ax.set_title(title, fontsize=13, fontweight='bold')
    
    # Voltage
    ax = axes[1]
    V_avg_col = 'V_avg_V' if 'V_avg_V' in df.columns else 'V_avg'
    ax.plot(t_hours, df[V_avg_col], 'g-', linewidth=1.5, label='V_avg')
    V_peak_col = 'V_peak_V' if 'V_peak_V' in df.columns else 'V_peak'
    if V_peak_col in df.columns:
        ax.plot(t_hours, df[V_peak_col], 'r--', linewidth=1.0, alpha=0.7, label='V_peak')
    ax.set_ylabel('Voltage (V)', fontsize=11)
    ax.set_ylim(2.8, 4.3)
    ax.axhline(y=3.0, color='r', linestyle=':', linewidth=1, label='V_cut')
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3)
    
    # Temperature
    ax = axes[2]
    if 'T_celsius' in df.columns:
        T_celsius = df['T_celsius']
    elif 'T_K' in df.columns:
        T_celsius = df['T_K'] - 273.15
    else:
        T_celsius = df['T'] - 273.15
    ax.plot(t_hours, T_celsius, 'm-', linewidth=1.5)
    ax.set_ylabel('Temperature (°C)', fontsize=11)
    ax.grid(True, alpha=0.3)
    
    # Current
    ax = axes[3]
    I_avg_col = 'I_avg_A' if 'I_avg_A' in df.columns else 'I_avg'
    ax.plot(t_hours, df[I_avg_col], 'c-', linewidth=1.5, label='I_avg')
    I_peak_col = 'I_peak_A' if 'I_peak_A' in df.columns else 'I_peak'
    if I_peak_col in df.columns:
        ax.plot(t_hours, df[I_peak_col], 'orange', linewidth=1.0, alpha=0.7, label='I_peak')
    ax.set_ylabel('Current (A)', fontsize=11)
    ax.set_xlabel('Time (hours)', fontsize=11)
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_path:
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"图表已保存: {output_path}")
    
    return fig


def plot_power_stack(df: pd.DataFrame,
                     title: str = "Power Breakdown",
                     output_path: Optional[str] = None,
                     figsize: Tuple[float, float] = (12, 6)) -> Figure:
    """
    绘制功率分量堆叠图
    
    参数:
        df: 包含 P0, P_screen, P_comp, P_net, P_gps, P_bg 的 DataFrame
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # 支持多种列名格式
    if 't_hours' in df.columns:
        t_hours = df['t_hours']
    elif 't_s' in df.columns:
        t_hours = df['t_s'] / 3600
    else:
        t_hours = df['t'] / 3600
    
    # 获取功率分量（支持带/不带 _W 后缀）
    components = []
    labels = []
    colors = []
    
    P0_col = 'P0_W' if 'P0_W' in df.columns else 'P0'
    if P0_col in df.columns:
        components.append(df[P0_col].values)
        labels.append('P₀ (idle)')
        colors.append('#2ecc71')
    
    P_scr_col = 'P_screen_W' if 'P_screen_W' in df.columns else 'P_scr'
    if P_scr_col in df.columns:
        components.append(df[P_scr_col].values)
        labels.append('P_screen')
        colors.append('#f39c12')
    
    P_comp_col = 'P_comp_W' if 'P_comp_W' in df.columns else 'P_comp'
    if P_comp_col in df.columns:
        components.append(df[P_comp_col].values)
        labels.append('P_comp')
        colors.append('#e74c3c')
    
    P_net_col = 'P_net_W' if 'P_net_W' in df.columns else 'P_net'
    if P_net_col in df.columns:
        components.append(df[P_net_col].values)
        labels.append('P_net')
        colors.append('#3498db')
    
    P_gps_col = 'P_gps_W' if 'P_gps_W' in df.columns else 'P_gps'
    if P_gps_col in df.columns:
        components.append(df[P_gps_col].values)
        labels.append('P_gps')
        colors.append('#9b59b6')
    
    P_bg_col = 'P_bg_W' if 'P_bg_W' in df.columns else 'P_bg'
    if P_bg_col in df.columns:
        components.append(df[P_bg_col].values)
        labels.append('P_bg')
        colors.append('#1abc9c')
    
    if components:
        ax.stackplot(t_hours, *components, labels=labels, colors=colors, alpha=0.8)
    
    # 叠加 P_use（支持多种列名）
    P_use_col = 'P_use_avg_W' if 'P_use_avg_W' in df.columns else 'P_use_avg'
    if P_use_col in df.columns:
        ax.plot(t_hours, df[P_use_col], 'k-', linewidth=1.5, label='P_use (total)')
    
    ax.set_xlabel('Time (hours)', fontsize=11)
    ax.set_ylabel('Power (W)', fontsize=11)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, t_hours.iloc[-1])
    ax.set_ylim(0, None)
    
    plt.tight_layout()
    
    if output_path:
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"图表已保存: {output_path}")
    
    return fig


def plot_tte_comparison(tte_dict: Dict[str, float],
                        title: str = "TTE Comparison by Scenario",
                        output_path: Optional[str] = None,
                        figsize: Tuple[float, float] = (10, 6)) -> Figure:
    """
    绘制 TTE 场景比较条形图
    
    参数:
        tte_dict: {scenario_name: TTE_hours}
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    scenarios = list(tte_dict.keys())
    ttes = list(tte_dict.values())
    
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(scenarios)))
    
    bars = ax.bar(scenarios, ttes, color=colors, edgecolor='black', linewidth=1)
    
    # 添加数值标签
    for bar, tte in zip(bars, ttes):
        height = bar.get_height()
        ax.annotate(f'{tte:.2f}h',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.set_xlabel('Scenario', fontsize=11)
    ax.set_ylabel('Time To Empty (hours)', fontsize=11)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if output_path:
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"图表已保存: {output_path}")
    
    return fig


def plot_mc_distribution(tte_samples: np.ndarray,
                         scenario: str = "gaming",
                         title: Optional[str] = None,
                         output_path: Optional[str] = None,
                         figsize: Tuple[float, float] = (10, 6)) -> Figure:
    """
    绘制蒙特卡洛 TTE 分布直方图
    
    参数:
        tte_samples: TTE 样本数组 (hours)
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    tte_hours = tte_samples / 3600 if tte_samples.max() > 100 else tte_samples
    
    # 直方图
    n, bins, patches = ax.hist(tte_hours, bins=30, density=True,
                                alpha=0.7, color='steelblue', edgecolor='black')
    
    # 统计量
    mean_tte = np.mean(tte_hours)
    std_tte = np.std(tte_hours)
    p5 = np.percentile(tte_hours, 5)
    p95 = np.percentile(tte_hours, 95)
    
    # 标注均值和置信区间
    ax.axvline(mean_tte, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_tte:.2f}h')
    ax.axvline(p5, color='orange', linestyle=':', linewidth=1.5, label=f'5%: {p5:.2f}h')
    ax.axvline(p95, color='orange', linestyle=':', linewidth=1.5, label=f'95%: {p95:.2f}h')
    
    # 添加阴影区域
    ax.axvspan(p5, p95, alpha=0.2, color='orange', label='90% CI')
    
    ax.set_xlabel('Time To Empty (hours)', fontsize=11)
    ax.set_ylabel('Probability Density', fontsize=11)
    ax.set_title(title or f'Monte Carlo TTE Distribution ({scenario})', fontsize=13, fontweight='bold')
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3)
    
    # 添加统计信息文本框
    textstr = f'n = {len(tte_hours)}\nμ = {mean_tte:.2f}h\nσ = {std_tte:.2f}h'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', bbox=props)
    
    plt.tight_layout()
    
    if output_path:
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"图表已保存: {output_path}")
    
    return fig


def plot_sensitivity(sensitivity_df: pd.DataFrame,
                     parameter: str,
                     output_path: Optional[str] = None,
                     figsize: Tuple[float, float] = (10, 6)) -> Figure:
    """
    绘制敏感性分析图
    
    参数:
        sensitivity_df: 包含 parameter, value, TTE_hours 的 DataFrame
        parameter: 参数名
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    df = sensitivity_df[sensitivity_df['parameter'] == parameter]
    
    ax.plot(df['value'], df['TTE_hours'], 'o-', markersize=8, linewidth=2, color='steelblue')
    
    ax.set_xlabel(parameter, fontsize=11)
    ax.set_ylabel('Time To Empty (hours)', fontsize=11)
    ax.set_title(f'Sensitivity Analysis: {parameter}', fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_path:
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"图表已保存: {output_path}")
    
    return fig


def generate_all_plots(results_dir: str = "results",
                       plots_dir: str = "plots") -> None:
    """
    从 results 目录读取数据并生成所有图表
    """
    os.makedirs(plots_dir, exist_ok=True)
    
    # 场景结果
    scenarios = ["standby", "video", "navigation", "gaming"]
    tte_dict = {}
    
    for scenario in scenarios:
        csv_path = os.path.join(results_dir, f"{scenario}_results.csv")
        if os.path.exists(csv_path):
            print(f"\n处理 {scenario}...")
            df = pd.read_csv(csv_path)
            
            # 时间序列图
            plot_timeseries(
                df,
                title=f"{scenario.capitalize()} Scenario - Battery Simulation",
                output_path=os.path.join(plots_dir, f"{scenario}_timeseries.png")
            )
            
            # 功率堆叠图
            plot_power_stack(
                df,
                title=f"{scenario.capitalize()} Scenario - Power Breakdown",
                output_path=os.path.join(plots_dir, f"{scenario}_power.png")
            )
            
            # TTE（支持多种列名）
            t_col = 't_hours' if 't_hours' in df.columns else ('t_s' if 't_s' in df.columns else 't')
            if t_col == 't_hours':
                tte_hours = df[t_col].iloc[-1]
            else:
                tte_hours = df[t_col].iloc[-1] / 3600
            tte_dict[scenario] = tte_hours
    
    # TTE 比较图
    if tte_dict:
        plot_tte_comparison(
            tte_dict,
            title="TTE Comparison Across Scenarios",
            output_path=os.path.join(plots_dir, "tte_comparison.png")
        )
    
    # 敏感性分析图
    sens_path = os.path.join(results_dir, "sensitivity_analysis.csv")
    if os.path.exists(sens_path):
        sens_df = pd.read_csv(sens_path)
        for param in sens_df['parameter'].unique():
            plot_sensitivity(
                sens_df,
                param,
                output_path=os.path.join(plots_dir, f"sensitivity_{param}.png")
            )
    
    # 蒙特卡洛分布图
    for scenario in scenarios:
        mc_path = os.path.join(results_dir, f"monte_carlo_{scenario}.csv")
        if os.path.exists(mc_path):
            mc_df = pd.read_csv(mc_path)
            if 'TTE_s' in mc_df.columns:
                valid_tte = mc_df['TTE_s'].dropna().values
                if len(valid_tte) > 0:
                    plot_mc_distribution(
                        valid_tte,
                        scenario=scenario,
                        output_path=os.path.join(plots_dir, f"mc_dist_{scenario}.png")
                    )
    
    print(f"\n所有图表已保存到 {plots_dir}/")


if __name__ == "__main__":
    generate_all_plots()
