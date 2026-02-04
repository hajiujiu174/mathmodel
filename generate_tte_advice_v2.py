"""
生成 TTE 延长建议和 SOC 对比图
针对场景 A, C, D, E
"""
import sys
import os

# 清除模块缓存
for k in list(sys.modules.keys()):
    if 'scenario' in k or 'simulate' in k or 'battery' in k or 'load' in k:
        sys.modules.pop(k)

import numpy as np
import matplotlib.pyplot as plt
from scenarios import SCENARIO_A, SCENARIO_C, SCENARIO_D, SCENARIO_E, ScenarioConfig
from simulate import BatterySimulator, SimConfig
from battery_model import BatteryParams
from load_model import LoadParams, NetworkMode, CompMode

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


def run_scenario(scenario_config):
    """运行仿真并返回结果"""
    bp = BatteryParams()
    lp = LoadParams()
    config = SimConfig(t_max=24*3600)
    
    sim = BatterySimulator(bp, lp, scenario_config.to_load_inputs(), config)
    result = sim.run()
    return result


def create_optimized_scenario_A():
    """优化的待机场景"""
    return ScenarioConfig(
        name="Standby_Optimized",
        description="优化待机：更低后台活动",
        brightness=lambda t: 0.0,
        d_comp=lambda t: 0.01,  # 更低计算
        u_tx=lambda t: 0.3 if (t % 1800) < 3 else 0.0,  # 每30分钟同步一次
        gps_on=lambda t: 0.0,
        f_loc=lambda t: 0.0,
        d_bg=lambda t: 0.01,  # 更低后台功耗
        network_mode=NetworkMode.WIFI,
        comp_mode=CompMode.DEFAULT
    )


def create_optimized_scenario_C():
    """优化的游戏场景"""
    return ScenarioConfig(
        name="Gaming_Optimized",
        description="优化游戏：降低画质和帧率",
        brightness=lambda t: 0.5,  # 降低亮度
        screen_nits=250,  # 原500 -> 250
        d_comp=lambda t: 0.6,  # 降低计算负载（原0.9 -> 0.6）
        u_tx=lambda t: 0.3,  # 降低网络（使用WiFi）
        gps_on=lambda t: 0.0,
        f_loc=lambda t: 0.0,
        d_bg=lambda t: 0.05,
        network_mode=NetworkMode.WIFI,
        comp_mode=CompMode.VIDEO,  # 降级到视频模式
        u_spk=lambda t: 0.5,  # 降低音量
    )


def create_optimized_scenario_D():
    """优化的视频场景"""
    return ScenarioConfig(
        name="Video_Optimized",
        description="优化视频：降低分辨率和亮度",
        brightness=lambda t: 0.4,  # 降低亮度
        screen_nits=200,  # 原400 -> 200
        d_comp=lambda t: 0.15,  # 离线播放降低计算
        u_tx=lambda t: 0.1,  # WiFi下载后离线观看
        gps_on=lambda t: 0.0,
        f_loc=lambda t: 0.0,
        d_bg=lambda t: 0.05,
        network_mode=NetworkMode.WIFI,
        comp_mode=CompMode.DEFAULT,
    )


def create_optimized_scenario_E():
    """优化的混合使用场景"""
    def brightness_opt(t: float) -> float:
        hour = (t / 3600) % 24
        if 23 <= hour or hour < 7:
            return 0.0
        elif 7 <= hour < 9:
            return 0.3
        elif 9 <= hour < 18:
            return 0.4  # 降低
        else:
            return 0.3
    
    def d_comp_opt(t: float) -> float:
        hour = (t / 3600) % 24
        if 23 <= hour or hour < 7:
            return 0.02
        elif 12 <= hour < 14:
            return 0.4  # 午休娱乐降低
        elif 19 <= hour < 21:
            return 0.5  # 晚间娱乐降低
        else:
            return 0.2
    
    return ScenarioConfig(
        name="Mixed_Optimized",
        description="优化混合：自适应亮度+限制后台",
        brightness=brightness_opt,
        screen_nits=200,  # 平均亮度降低
        d_comp=d_comp_opt,
        u_tx=lambda t: 0.2,  # 降低网络使用
        gps_on=lambda t: 0.0,  # 关闭持续GPS
        f_loc=lambda t: 0.0,
        d_bg=lambda t: 0.08,  # 降低后台
        network_mode=NetworkMode.WIFI,
        comp_mode=CompMode.DEFAULT,
    )


# =====================================================================
# 定义场景信息
# =====================================================================

scenarios_info = {
    'A': {
        'name': 'Standby / Light Use',
        'original': SCENARIO_A,
        'optimized': create_optimized_scenario_A(),
        'advice': [
            "1. 启用省电模式 (Battery Saver)",
            "2. 关闭后台应用刷新",
            "3. 降低屏幕刷新率至 60Hz",
            "4. 关闭蓝牙/NFC 等不使用的连接",
        ],
    },
    'C': {
        'name': 'Gaming',
        'original': SCENARIO_C,
        'optimized': create_optimized_scenario_C(),
        'advice': [
            "1. 降低游戏画质至中等",
            "2. 限制帧率至 30fps",
            "3. 降低屏幕亮度至 50%",
            "4. 使用 WiFi 替代移动数据",
            "5. 关闭游戏内震动反馈",
        ],
    },
    'D': {
        'name': 'Video Streaming',
        'original': SCENARIO_D,
        'optimized': create_optimized_scenario_D(),
        'advice': [
            "1. 下载视频离线观看",
            "2. 降低视频分辨率至 720p",
            "3. 降低屏幕亮度至 40%",
            "4. 使用 WiFi 替代 4G/5G",
            "5. 关闭弹幕和互动功能",
        ],
    },
    'E': {
        'name': 'Mixed Daily Use',
        'original': SCENARIO_E,
        'optimized': create_optimized_scenario_E(),
        'advice': [
            "1. 启用自适应亮度",
            "2. 限制高耗电应用的后台活动",
            "3. 使用深色主题",
            "4. 定时检查邮件而非实时推送",
            "5. 优化位置服务为「仅使用时」",
        ],
    },
}


def generate_comparison_plot(key, info, save_dir='plots'):
    """生成单个场景的 SOC 对比图"""
    original = info['original']
    optimized = info['optimized']
    
    # 运行仿真 - 场景A需要更长时间
    if key == 'A':
        bp = BatteryParams()
        lp = LoadParams()
        config = SimConfig(t_max=48*3600)  # 48小时
        sim_before = BatterySimulator(bp, lp, original.to_load_inputs(), config)
        result_before = sim_before.run()
        sim_after = BatterySimulator(bp, lp, optimized.to_load_inputs(), config)
        result_after = sim_after.run()
    else:
        result_before = run_scenario(original)
        result_after = run_scenario(optimized)
    
    tte_before = result_before.TTE / 3600
    tte_after = result_after.TTE / 3600
    improvement = tte_after - tte_before
    
    # 创建图表
    fig, ax = plt.subplots(figsize=(10, 6))
    
    t_before = result_before.t / 3600
    t_after = result_after.t / 3600
    soc_before = result_before.q * 100
    soc_after = result_after.q * 100
    
    # 绘制曲线
    ax.plot(t_before, soc_before, '--', color='gray', linewidth=2, 
            label=f'Before: {tte_before:.1f}h')
    ax.plot(t_after, soc_after, '-', color='green', linewidth=2.5, 
            label=f'After: {tte_after:.1f}h (+{improvement:.1f}h)')
    
    # 填充整个三角形区域（从 Before 曲线结束到 After 曲线结束）
    # 首先填充共同时间段内的差异
    t_max_common = min(tte_before, tte_after)
    t_common = np.linspace(0, t_max_common, 200)
    soc_before_interp = np.interp(t_common, t_before, soc_before)
    soc_after_interp = np.interp(t_common, t_after, soc_after)
    
    # 填充整个区域（不加 where 条件）
    ax.fill_between(t_common, soc_before_interp, soc_after_interp, 
                    alpha=0.3, color='green')
    
    # 如果 After 曲线更长，填充从 Before 结束到 After 结束的三角形
    if tte_after > tte_before:
        # 创建三角形：从 (tte_before, 0) 到 After 曲线剩余部分
        t_extra = np.linspace(tte_before, tte_after, 100)
        soc_after_extra = np.interp(t_extra, t_after, soc_after)
        ax.fill_between(t_extra, 0, soc_after_extra, alpha=0.3, color='green')
    
    # 计算平均 SOC 保留率
    avg_soc_diff = np.mean(soc_after_interp - soc_before_interp)
    
    # 添加标注 - 放在图的中心偏左位置
    mid_idx = len(t_common) // 3
    ax.annotate(f'Higher SOC retention\n(Save {avg_soc_diff:.1f}%)',
                xy=(t_common[mid_idx], (soc_before_interp[mid_idx] + soc_after_interp[mid_idx]) / 2),
                fontsize=11, color='green', fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='white', edgecolor='green', alpha=0.9),
                ha='center')
    
    # 标记终点
    ax.scatter([tte_before], [0], color='gray', s=80, zorder=5)
    ax.scatter([tte_after], [0], color='green', s=80, zorder=5)
    
    ax.set_xlabel('Time (hours)', fontsize=12)
    ax.set_ylabel('State of Charge (%)', fontsize=12)
    ax.set_title(f'Impact of Accepting Battery Advice (Scenario {key})', fontsize=14)
    ax.legend(loc='upper right', fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, max(tte_before, tte_after) * 1.05])
    ax.set_ylim([0, 105])
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/tte_advice_scenario_{key}.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    return tte_before, tte_after, improvement, avg_soc_diff


# =====================================================================
# 主程序
# =====================================================================

if __name__ == '__main__':
    os.makedirs('plots', exist_ok=True)
    
    print('=' * 70)
    print('TTE 延长建议与效果分析')
    print('=' * 70)
    
    results_summary = []
    
    for key in ['A', 'C', 'D', 'E']:
        info = scenarios_info[key]
        print(f'\n{"="*70}')
        print(f'场景 {key}: {info["name"]}')
        print('=' * 70)
        
        # 生成对比图
        tte_before, tte_after, improvement, avg_soc_diff = generate_comparison_plot(key, info)
        
        print(f'\n原始 TTE: {tte_before:.2f} 小时')
        print(f'优化后 TTE: {tte_after:.2f} 小时')
        print(f'提升: +{improvement:.2f} 小时 ({improvement/tte_before*100:.1f}%)')
        print(f'平均 SOC 保留提升: {avg_soc_diff:.1f}%')
        
        print('\n📋 优化建议:')
        for advice in info['advice']:
            print(f'   {advice}')
        
        results_summary.append({
            'scenario': key,
            'name': info['name'],
            'tte_before': tte_before,
            'tte_after': tte_after,
            'improvement_h': improvement,
            'improvement_pct': improvement / tte_before * 100,
        })
        
        print(f'\n✅ 图表已保存: plots/tte_advice_scenario_{key}.png')
    
    # 汇总表格
    print('\n' + '=' * 70)
    print('📊 汇总表格')
    print('=' * 70)
    print(f'{"场景":<8} {"名称":<20} {"原TTE(h)":<10} {"优化TTE(h)":<12} {"提升(h)":<10} {"提升(%)":<10}')
    print('-' * 70)
    for r in results_summary:
        print(f'{r["scenario"]:<8} {r["name"]:<20} {r["tte_before"]:<10.2f} {r["tte_after"]:<12.2f} '
              f'{r["improvement_h"]:<10.2f} {r["improvement_pct"]:<10.1f}')
    
    print('\n✅ 所有图表已生成完成!')
