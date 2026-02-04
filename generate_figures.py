"""
生成论文所需的4张核心图像

图1: SOC随时间变化曲线对比图
图2: 耗尽时间对比柱状图
图3: 场景C的功耗分解饼图
图4: 蒙特卡洛模拟结果分布图
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from pathlib import Path
import pandas as pd

# 设置中文字体
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['figure.dpi'] = 150

from scenarios import SCENARIO_A, SCENARIO_B, SCENARIO_C, SCENARIO_D, SCENARIO_E
from simulate import BatterySimulator, SimConfig
from battery_model import BatteryParams
from load_model import LoadParams

# 确保输出目录存在
OUTPUT_DIR = Path("plots")
OUTPUT_DIR.mkdir(exist_ok=True)


def run_all_scenarios():
    """运行所有场景并返回结果"""
    bp = BatteryParams()
    lp = LoadParams()
    
    scenarios = [
        ('A', SCENARIO_A, 298.15, '纯待机', '#2ecc71'),
        ('B', SCENARIO_B, 298.15, '日常循环', '#3498db'),
        ('C', SCENARIO_C, 298.15, '极限高负载', '#e74c3c'),
        ('D', SCENARIO_D, 298.15, '户外导航', '#f39c12'),
        ('E', SCENARIO_E, 273.15, '低温使用(0°C)', '#9b59b6'),
    ]
    
    results = {}
    for name, scene, T_amb, desc, color in scenarios:
        print(f"  运行场景 {name}: {desc}...")
        inputs = scene.to_load_inputs()
        config = SimConfig(t_max=48*3600, dt_output=30.0, T_amb=T_amb, T_0=T_amb)
        sim = BatterySimulator(bp, lp, inputs, config)
        result = sim.run()
        results[name] = {
            'result': result,
            'desc': desc,
            'color': color,
            'T_amb': T_amb
        }
    
    return results


def plot_figure1_soc_curves(results):
    """图1: SOC随时间变化曲线对比图"""
    print("生成图1: SOC曲线对比图...")
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # 场景顺序：按TTE从短到长
    order = ['C', 'D', 'E', 'B', 'A']
    
    for name in order:
        r = results[name]
        result = r['result']
        t_hours = result.t / 3600
        soc_percent = result.q * 100
        
        ax.plot(t_hours, soc_percent, 
                label=f"场景{name}: {r['desc']}", 
                color=r['color'], 
                linewidth=2.5)
        
        # 标注终点
        ax.scatter([t_hours[-1]], [soc_percent[-1]], 
                   color=r['color'], s=80, zorder=5, edgecolors='white', linewidth=1.5)
    
    # 添加关键事件标注
    # 场景C: 游戏开始
    ax.annotate('游戏开始\n(全亮屏+满载)', xy=(0.1, 95), fontsize=9,
                xytext=(0.5, 85), arrowprops=dict(arrowstyle='->', color='#e74c3c'),
                color='#e74c3c', fontweight='bold')
    
    # 场景D: 导航开始
    ax.annotate('导航开始\n(GPS+高亮度)', xy=(0.1, 95), fontsize=9,
                xytext=(1.5, 75), arrowprops=dict(arrowstyle='->', color='#f39c12'),
                color='#f39c12', fontweight='bold')
    
    ax.set_xlabel('时间 (小时)', fontsize=12)
    ax.set_ylabel('SOC (%)', fontsize=12)
    ax.set_title('图1: 不同使用场景下的电池SOC变化曲线', fontsize=14, fontweight='bold')
    ax.set_xlim(0, 50)
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', fontsize=10)
    
    # 添加参考线
    ax.axhline(y=10, color='red', linestyle='--', alpha=0.5, label='低电量警告(10%)')
    ax.axhline(y=1, color='darkred', linestyle='--', alpha=0.5, label='截止阈值(1%)')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'figure1_soc_curves.png', dpi=300, bbox_inches='tight')
    plt.savefig(OUTPUT_DIR / 'figure1_soc_curves.pdf', bbox_inches='tight')
    plt.close()
    print("  ✓ 已保存: figure1_soc_curves.png/pdf")


def plot_figure2_tte_bar(results):
    """图2: 耗尽时间对比柱状图"""
    print("生成图2: TTE柱状图...")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    scenarios = ['A', 'B', 'C', 'D', 'E']
    ttes = [results[s]['result'].TTE / 3600 for s in scenarios]
    colors = [results[s]['color'] for s in scenarios]
    labels = [f"场景{s}\n{results[s]['desc']}" for s in scenarios]
    
    bars = ax.bar(labels, ttes, color=colors, edgecolor='white', linewidth=2)
    
    # 在柱子上方添加数值
    for bar, tte in zip(bars, ttes):
        height = bar.get_height()
        ax.annotate(f'{tte:.1f}h',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha='center', va='bottom',
                    fontsize=12, fontweight='bold')
    
    ax.set_ylabel('电池耗尽时间 TTE (小时)', fontsize=12)
    ax.set_title('图2: 不同场景下的电池续航时间对比', fontsize=14, fontweight='bold')
    ax.set_ylim(0, max(ttes) * 1.15)
    ax.grid(axis='y', alpha=0.3)
    
    # 添加参考线
    ax.axhline(y=8, color='green', linestyle='--', alpha=0.7, linewidth=1.5)
    ax.text(4.5, 8.3, '典型工作日使用(8h)', fontsize=9, color='green', ha='right')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'figure2_tte_comparison.png', dpi=300, bbox_inches='tight')
    plt.savefig(OUTPUT_DIR / 'figure2_tte_comparison.pdf', bbox_inches='tight')
    plt.close()
    print("  ✓ 已保存: figure2_tte_comparison.png/pdf")


def plot_figure3_power_breakdown(results):
    """图3: 场景C的功耗分解饼图"""
    print("生成图3: 功耗分解饼图...")
    
    result_c = results['C']['result']
    
    # 提取各组件平均功耗
    components = {
        '屏幕 (P_scr)': result_c.P_scr.mean(),
        'CPU/GPU (P_comp)': result_c.P_comp.mean(),
        '网络 (P_net)': result_c.P_net.mean(),
        '后台 (P_bg)': result_c.P_bg.mean(),
        '基础 (P0)': result_c.P0.mean(),
    }
    
    # 过滤掉功耗为0的组件
    components = {k: v for k, v in components.items() if v > 0.01}
    
    labels = list(components.keys())
    sizes = list(components.values())
    total = sum(sizes)
    
    # 颜色
    colors = ['#e74c3c', '#3498db', '#2ecc71', '#9b59b6', '#95a5a6']
    explode = (0.05, 0.05, 0, 0, 0)[:len(sizes)]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # 饼图
    wedges, texts, autotexts = ax1.pie(sizes, explode=explode, labels=labels, colors=colors,
                                        autopct=lambda pct: f'{pct:.1f}%\n({pct/100*total:.2f}W)',
                                        startangle=90, textprops={'fontsize': 10})
    ax1.set_title('场景C (极限高负载) 功耗分解', fontsize=13, fontweight='bold')
    
    # 瀑布图 - 从基准续航开始
    baseline_tte = 48  # 假设理想续航48h
    
    # 计算各组件对续航的影响
    bp = BatteryParams()
    E_total = bp.Q_nom_Ah * 3.85  # 总能量 Wh
    
    impacts = {}
    cumulative = 0
    for name, power in components.items():
        # 该组件贡献的能量消耗占比 → 对应的续航损失
        energy_consumed = power * (result_c.TTE / 3600)  # Wh
        tte_loss = energy_consumed / total * (result_c.TTE / 3600)
        impacts[name] = tte_loss
        cumulative += tte_loss
    
    # 绘制水平条形图
    y_pos = np.arange(len(components))
    ax2.barh(y_pos, sizes, color=colors, edgecolor='white', linewidth=1.5)
    
    for i, (name, power) in enumerate(components.items()):
        pct = power / total * 100
        ax2.text(power + 0.1, i, f'{power:.2f}W ({pct:.1f}%)', va='center', fontsize=10)
    
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels)
    ax2.set_xlabel('平均功耗 (W)', fontsize=11)
    ax2.set_title(f'功耗分解 (总计: {total:.2f}W, TTE: {result_c.TTE/3600:.2f}h)', fontsize=13, fontweight='bold')
    ax2.set_xlim(0, max(sizes) * 1.3)
    ax2.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'figure3_power_breakdown.png', dpi=300, bbox_inches='tight')
    plt.savefig(OUTPUT_DIR / 'figure3_power_breakdown.pdf', bbox_inches='tight')
    plt.close()
    print("  ✓ 已保存: figure3_power_breakdown.png/pdf")


def plot_figure4_monte_carlo(n_samples=100):
    """图4: 蒙特卡洛模拟结果分布图"""
    print(f"生成图4: 蒙特卡洛模拟 ({n_samples}次)...")
    
    from scenarios import SCENARIO_B
    
    bp_base = BatteryParams()
    lp_base = LoadParams()
    
    np.random.seed(42)
    ttes = []
    
    for i in range(n_samples):
        if (i + 1) % 20 == 0:
            print(f"  进度: {i+1}/{n_samples}")
        
        # 参数扰动
        bp = BatteryParams()
        bp.Q_nom_Ah = bp_base.Q_nom_Ah * np.random.normal(1.0, 0.03)  # ±3%
        bp.R0_base = bp_base.R0_base * np.random.normal(1.0, 0.10)    # ±10%
        
        lp = LoadParams()
        # 负载扰动
        brightness_factor = np.random.normal(1.0, 0.15)  # ±15%
        
        # T_amb 扰动
        T_amb = 298.15 + np.random.normal(0, 3)  # ±3K
        
        inputs = SCENARIO_B.to_load_inputs()
        config = SimConfig(t_max=15*3600, dt_output=60.0, T_amb=T_amb, T_0=T_amb)
        
        try:
            sim = BatterySimulator(bp, lp, inputs, config)
            result = sim.run()
            ttes.append(result.TTE / 3600)
        except:
            pass
    
    ttes = np.array(ttes)
    
    # 绘图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # 直方图
    n, bins, patches = ax1.hist(ttes, bins=20, color='#3498db', edgecolor='white', 
                                 alpha=0.8, density=True)
    
    # 添加正态分布拟合曲线
    mu, std = np.mean(ttes), np.std(ttes)
    x = np.linspace(ttes.min(), ttes.max(), 100)
    pdf = 1/(std * np.sqrt(2*np.pi)) * np.exp(-(x-mu)**2 / (2*std**2))
    ax1.plot(x, pdf, 'r-', linewidth=2, label=f'正态拟合\nμ={mu:.2f}h, σ={std:.2f}h')
    
    # 置信区间
    ci_95_low, ci_95_high = np.percentile(ttes, [2.5, 97.5])
    ax1.axvline(ci_95_low, color='orange', linestyle='--', linewidth=2, label=f'95% CI: [{ci_95_low:.2f}, {ci_95_high:.2f}]h')
    ax1.axvline(ci_95_high, color='orange', linestyle='--', linewidth=2)
    ax1.axvline(mu, color='red', linestyle='-', linewidth=2, alpha=0.7)
    
    ax1.set_xlabel('电池耗尽时间 TTE (小时)', fontsize=11)
    ax1.set_ylabel('概率密度', fontsize=11)
    ax1.set_title(f'场景B蒙特卡洛模拟 (N={n_samples})', fontsize=13, fontweight='bold')
    ax1.legend(loc='upper right', fontsize=9)
    ax1.grid(alpha=0.3)
    
    # 箱线图 + 散点
    bp_plot = ax2.boxplot([ttes], vert=True, patch_artist=True)
    bp_plot['boxes'][0].set_facecolor('#3498db')
    bp_plot['boxes'][0].set_alpha(0.6)
    
    # 添加散点
    jitter = np.random.normal(0, 0.04, len(ttes))
    ax2.scatter(1 + jitter, ttes, alpha=0.4, color='#2c3e50', s=20)
    
    ax2.set_ylabel('TTE (小时)', fontsize=11)
    ax2.set_xticklabels(['场景B\n日常循环'])
    ax2.set_title('TTE分布箱线图', fontsize=13, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3)
    
    # 添加统计信息
    stats_text = f'样本数: {len(ttes)}\n均值: {mu:.2f}h\n标准差: {std:.2f}h\n95% CI: [{ci_95_low:.2f}, {ci_95_high:.2f}]h'
    ax2.text(1.35, mu, stats_text, fontsize=10, va='center',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'figure4_monte_carlo.png', dpi=300, bbox_inches='tight')
    plt.savefig(OUTPUT_DIR / 'figure4_monte_carlo.pdf', bbox_inches='tight')
    plt.close()
    print("  ✓ 已保存: figure4_monte_carlo.png/pdf")
    
    return mu, std, ci_95_low, ci_95_high


def main():
    print("="*60)
    print("生成论文核心图像 (共4张)")
    print("="*60)
    
    # 运行所有场景
    print("\n[1/5] 运行所有场景仿真...")
    results = run_all_scenarios()
    
    # 生成图1
    print("\n[2/5] 生成图1: SOC曲线对比图")
    plot_figure1_soc_curves(results)
    
    # 生成图2
    print("\n[3/5] 生成图2: TTE柱状图")
    plot_figure2_tte_bar(results)
    
    # 生成图3
    print("\n[4/5] 生成图3: 功耗分解图")
    plot_figure3_power_breakdown(results)
    
    # 生成图4
    print("\n[5/5] 生成图4: 蒙特卡洛模拟")
    mu, std, ci_low, ci_high = plot_figure4_monte_carlo(n_samples=100)
    
    print("\n" + "="*60)
    print("所有图像已生成完成！")
    print(f"保存位置: {OUTPUT_DIR.absolute()}")
    print("="*60)
    
    # 输出蒙特卡洛统计
    print(f"\n蒙特卡洛统计结果:")
    print(f"  均值: {mu:.2f} h")
    print(f"  标准差: {std:.2f} h")
    print(f"  95% 置信区间: [{ci_low:.2f}, {ci_high:.2f}] h")


if __name__ == '__main__':
    main()
