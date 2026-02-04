"""
为5个场景生成延长TTE的建议和SOC前后对比图

场景列表：
- A: 纯待机（息屏低功耗）
- B: 日常循环（社交→待机→视频）
- C: 极限高负载（游戏/压力测试）
- D: 导航场景（纯户外）
- E: 低温使用（0°C）
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Tuple, List

from battery_model import BatteryParams
from load_model import LoadParams, NetworkMode, CompMode
from simulate import BatterySimulator, SimConfig, SimResult
from scenarios import (
    SCENARIO_A, SCENARIO_B, SCENARIO_C, SCENARIO_D, SCENARIO_E,
    ScenarioConfig, create_cyclic_scenario
)

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


@dataclass
class OptimizationAdvice:
    """优化建议"""
    scenario_name: str
    original_tte: float  # 小时
    optimized_tte: float  # 小时
    improvement_hours: float
    improvement_percent: float
    advice_list: List[str]
    original_config: ScenarioConfig
    optimized_config: ScenarioConfig


def get_tte_hours(result: SimResult) -> float:
    """从仿真结果获取TTE（小时）"""
    return result.TTE / 3600


def simulate_scenario(scenario: ScenarioConfig, T_amb: float = 298.15) -> Tuple[SimResult, np.ndarray, np.ndarray]:
    """仿真场景，返回结果和SOC曲线"""
    bp = BatteryParams()
    lp = LoadParams()
    
    # 设置场景特定参数
    if hasattr(scenario, 'comp_mode') and scenario.comp_mode:
        lp.comp_mode = scenario.comp_mode
    lp.network_mode = scenario.network_mode
    
    # 获取 LoadInputs
    load_inputs = scenario.to_load_inputs()
    
    config = SimConfig(
        t_max=100 * 3600,  # 最多100小时
        dt_output=10.0,
        T_amb=T_amb,
        enable_aging=False
    )
    
    sim = BatterySimulator(bp, lp, load_inputs, config)
    result = sim.run()
    
    # 提取时间和SOC
    t_hours = result.t / 3600
    soc_percent = result.q * 100
    
    return result, t_hours, soc_percent


def create_optimized_scenario_a() -> Tuple[ScenarioConfig, List[str]]:
    """场景A优化：纯待机 - 进一步降低后台活动"""
    advice = [
        "1. 关闭不必要的后台应用同步",
        "2. 启用超级省电模式",
        "3. 禁用位置服务和蓝牙",
        "4. 降低网络检查频率"
    ]
    
    optimized = create_cyclic_scenario(
        name="ScenarioA_Optimized",
        description="纯待机（优化后）",
        phases=[
            (3600, 0.0, 0.01, 0.01, 0, 0, 0.02),  # 降低计算/网络/后台
        ],
        sky=0.05,
        network_mode=NetworkMode.WIFI,
        cyclic=True,
        u_spk=0.0
    )
    return optimized, advice


def create_optimized_scenario_b() -> Tuple[ScenarioConfig, List[str]]:
    """场景B优化：日常使用 - 降低亮度和后台"""
    advice = [
        "1. 降低屏幕亮度至150 nits",
        "2. 减少社交应用刷新频率",
        "3. 视频播放时使用深色主题",
        "4. 关闭不必要的通知推送"
    ]
    
    # 优化版本：使用表格式定义，与原版相同结构但参数更优化
    optimized = create_cyclic_scenario(
        name="ScenarioB_Optimized",
        description="日常循环（优化后）",
        #        (结束时间, 亮度, 计算, 网络, GPS, 定位, 后台)
        phases=[
            (1800,  0.15, 0.25, 0.15,   0,   0, 0.08),  # 社交 (优化)
            (3600,  0.0,  0.02, 0.01,   0,   0, 0.03),  # 待机 (优化)
            (5400,  0.15, 0.55, 0.30,   0,   0, 0.10),  # 视频 (优化)
        ],
        sky=0.05,
        network_mode=NetworkMode.WIFI,
        cyclic=True,
        u_spk=0.5  # 降低音量
    )
    return optimized, advice


def create_optimized_scenario_c() -> Tuple[ScenarioConfig, List[str]]:
    """场景C优化：游戏 - 降低亮度和画质"""
    advice = [
        "1. 降低屏幕亮度至500 nits",
        "2. 使用中等画质设置",
        "3. 启用游戏模式限制后台",
        "4. 关闭游戏内振动反馈"
    ]
    
    optimized = create_cyclic_scenario(
        name="ScenarioC_Optimized",
        description="游戏（优化后）",
        phases=[
            (3600, 0.5, 0.70, 0.20, 0, 0, 0.10),  # 降低亮度0.5, 计算0.70, 网络0.20
        ],
        sky=0.05,
        network_mode=NetworkMode.WIFI,
        cyclic=True,
        u_spk=0.5  # 降低音量
    )
    return optimized, advice


def create_optimized_scenario_d() -> Tuple[ScenarioConfig, List[str]]:
    """场景D优化：导航 - 降低亮度和定位频率"""
    advice = [
        "1. 使用自动亮度或降至400 nits",
        "2. 降低GPS定位频率至0.5Hz",
        "3. 使用离线地图减少网络",
        "4. 关闭语音导航用文字提示"
    ]
    
    optimized = create_cyclic_scenario(
        name="ScenarioD_Optimized",
        description="导航（优化后）",
        phases=[
            (3600, 0.4, 0.40, 0.15, 1, 0.5, 0.10),  # 亮度0.4, 定位0.5Hz
        ],
        sky=0.8,
        network_mode=NetworkMode.WIFI,
        cyclic=True,
        u_spk=0.0  # 关闭语音
    )
    return optimized, advice


def create_optimized_scenario_e() -> Tuple[ScenarioConfig, List[str]]:
    """场景E优化：低温 - 减少活动保温"""
    advice = [
        "1. 将手机放在口袋保温",
        "2. 降低屏幕亮度节省电量",
        "3. 减少视频播放时间",
        "4. 使用省电模式"
    ]
    
    optimized = create_cyclic_scenario(
        name="ScenarioE_Optimized",
        description="低温使用（优化后）",
        phases=[
            (1800, 0.15, 0.25, 0.15, 0, 0, 0.08),  # 社交优化
            (3600, 0.15, 0.55, 0.30, 0, 0, 0.10),  # 视频优化
        ],
        sky=0.05,
        network_mode=NetworkMode.WIFI,
        cyclic=True,
        u_spk=0.5
    )
    return optimized, advice


def plot_soc_comparison(
    scenario_name: str,
    t_before: np.ndarray, soc_before: np.ndarray, tte_before: float,
    t_after: np.ndarray, soc_after: np.ndarray, tte_after: float,
    advice_list: List[str],
    save_path: str
):
    """绘制SOC前后对比图"""
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # 绘制原始曲线
    ax.plot(t_before, soc_before, '--', color='gray', linewidth=2, 
            label=f'Before: {tte_before:.1f}h')
    
    # 绘制优化后曲线
    ax.plot(t_after, soc_after, '-', color='green', linewidth=2.5,
            label=f'After: {tte_after:.1f}h (+{tte_after - tte_before:.1f}h)')
    
    # 填充差异区域
    # 找到共同的时间范围
    max_time = min(t_before[-1], t_after[-1])
    mask_before = t_before <= max_time
    mask_after = t_after <= max_time
    
    # 插值对齐
    common_t = np.linspace(0, max_time, 500)
    soc_before_interp = np.interp(common_t, t_before[mask_before], soc_before[mask_before])
    soc_after_interp = np.interp(common_t, t_after[mask_after], soc_after[mask_after])
    
    # 只在优化后SOC更高的区域填充
    ax.fill_between(common_t, soc_before_interp, soc_after_interp,
                   where=(soc_after_interp > soc_before_interp),
                   alpha=0.3, color='green', interpolate=True)
    
    # 添加改进标注
    improvement_pct = (tte_after - tte_before) / tte_before * 100
    mid_time = max_time * 0.5
    mid_idx = int(len(common_t) * 0.5)
    soc_diff = soc_after_interp[mid_idx] - soc_before_interp[mid_idx]
    
    if soc_diff > 1:
        ax.annotate(f'Higher SOC retention\n(Save {soc_diff:.1f}%)',
                   xy=(mid_time, (soc_before_interp[mid_idx] + soc_after_interp[mid_idx])/2),
                   fontsize=11, color='green', fontweight='bold',
                   bbox=dict(boxstyle='round', facecolor='white', edgecolor='green', alpha=0.9),
                   ha='center')
    
    # 标记TTE终点
    ax.scatter([tte_before], [0], color='gray', s=100, zorder=5)
    ax.scatter([tte_after], [0], color='green', s=100, zorder=5)
    
    # 设置图表
    ax.set_xlabel('Time (hours)', fontsize=12)
    ax.set_ylabel('State of Charge (%)', fontsize=12)
    ax.set_title(f'Impact of Accepting Battery Advice ({scenario_name})', fontsize=14)
    ax.legend(loc='upper right', fontsize=11)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_xlim([0, max(tte_before, tte_after) * 1.05])
    ax.set_ylim([0, 105])
    
    # 添加建议文本框
    advice_text = '\n'.join(advice_list)
    props = dict(boxstyle='round', facecolor='lightyellow', alpha=0.9, edgecolor='orange')
    ax.text(0.02, 0.02, f"Optimization Advice:\n{advice_text}",
            transform=ax.transAxes, fontsize=9,
            verticalalignment='bottom', bbox=props)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {save_path}')
    
    return improvement_pct


def main():
    """主函数：生成所有场景的对比图"""
    
    print("=" * 60)
    print("电池续航优化建议生成器")
    print("=" * 60)
    
    # 场景配置
    scenarios = [
        ("Scenario A: Standby", SCENARIO_A, create_optimized_scenario_a(), 298.15),
        ("Scenario B: Daily Use", SCENARIO_B, create_optimized_scenario_b(), 298.15),
        ("Scenario C: Gaming", SCENARIO_C, create_optimized_scenario_c(), 298.15),
        ("Scenario D: Navigation", SCENARIO_D, create_optimized_scenario_d(), 298.15),
        ("Scenario E: Low Temp", SCENARIO_E, create_optimized_scenario_e(), 273.15),  # 0°C
    ]
    
    results_summary = []
    
    for name, original, (optimized, advice), T_amb in scenarios:
        print(f"\n{'='*50}")
        print(f"Processing: {name}")
        print(f"{'='*50}")
        
        # 仿真原始场景
        print(f"  Simulating original scenario...")
        result_before, t_before, soc_before = simulate_scenario(original, T_amb)
        tte_before = get_tte_hours(result_before)
        print(f"  Original TTE: {tte_before:.2f} hours")
        
        # 仿真优化后场景
        print(f"  Simulating optimized scenario...")
        result_after, t_after, soc_after = simulate_scenario(optimized, T_amb)
        tte_after = get_tte_hours(result_after)
        print(f"  Optimized TTE: {tte_after:.2f} hours")
        
        # 计算改进
        improvement_hours = tte_after - tte_before
        improvement_pct = improvement_hours / tte_before * 100
        print(f"  Improvement: +{improvement_hours:.2f}h (+{improvement_pct:.1f}%)")
        
        # 打印建议
        print(f"\n  Optimization Advice:")
        for adv in advice:
            print(f"    {adv}")
        
        # 生成对比图
        safe_name = name.replace(":", "").replace(" ", "_")
        save_path = f"plots/soc_comparison_{safe_name}.png"
        plot_soc_comparison(
            name, t_before, soc_before, tte_before,
            t_after, soc_after, tte_after, advice, save_path
        )
        
        results_summary.append({
            'name': name,
            'tte_before': tte_before,
            'tte_after': tte_after,
            'improvement_hours': improvement_hours,
            'improvement_pct': improvement_pct,
            'advice': advice
        })
    
    # 打印总结
    print("\n" + "=" * 60)
    print("SUMMARY: Battery Life Optimization Results")
    print("=" * 60)
    print(f"{'Scenario':<30} {'Before':<10} {'After':<10} {'Gain':<10} {'%':<8}")
    print("-" * 68)
    for r in results_summary:
        print(f"{r['name']:<30} {r['tte_before']:<10.1f} {r['tte_after']:<10.1f} "
              f"+{r['improvement_hours']:<9.1f} +{r['improvement_pct']:<7.1f}")
    
    # 生成综合对比图
    print("\nGenerating summary comparison chart...")
    generate_summary_chart(results_summary)
    
    print("\n" + "=" * 60)
    print("All plots saved to plots/ directory")
    print("=" * 60)


def generate_summary_chart(results: List[dict]):
    """生成所有场景的综合对比条形图"""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    names = [r['name'].replace('Scenario ', 'S') for r in results]
    tte_before = [r['tte_before'] for r in results]
    tte_after = [r['tte_after'] for r in results]
    
    x = np.arange(len(names))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, tte_before, width, label='Before Optimization', 
                   color='lightcoral', edgecolor='black')
    bars2 = ax.bar(x + width/2, tte_after, width, label='After Optimization',
                   color='lightgreen', edgecolor='black')
    
    # 添加数值标签
    for bar, val in zip(bars1, tte_before):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
               f'{val:.1f}h', ha='center', va='bottom', fontsize=9)
    
    for bar, val, r in zip(bars2, tte_after, results):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
               f'{val:.1f}h\n(+{r["improvement_pct"]:.0f}%)', 
               ha='center', va='bottom', fontsize=9, color='darkgreen')
    
    ax.set_xlabel('Scenario', fontsize=12)
    ax.set_ylabel('Time to Empty (hours)', fontsize=12)
    ax.set_title('Battery Life Improvement Across All Scenarios', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10)
    ax.legend(loc='upper left', fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('plots/optimization_summary_all_scenarios.png', dpi=150, bbox_inches='tight')
    plt.close()
    print('Saved: plots/optimization_summary_all_scenarios.png')


if __name__ == "__main__":
    main()
