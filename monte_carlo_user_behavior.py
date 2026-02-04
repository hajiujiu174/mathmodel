"""
用户行为蒙特卡洛模拟 v2.1

使用科学的概率分布模拟用户行为随机性：
- 应用使用时长 (Session Duration): 对数正态分布 (Log-Normal)
- 应用到达间隔 (Inter-arrival Time): 指数分布 (Exponential / Poisson Process)
- 屏幕亮度 (Screen Brightness): Beta分布
- 网络数据包大小 (Network Traffic): 韦布尔分布 (Weibull)

关键设计原则：
- 不改动硬件物理参数 (k_scr, P_5g, R_int 等)
- 只随机化用户行为系数 (调用物理参数的系数)
- I(t) = f(user_behavior_coefficients) × physical_constants
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy import stats
from dataclasses import dataclass
from typing import Callable, List, Tuple, Optional, Union
import os
import warnings
warnings.filterwarnings('ignore')

from battery_model import BatteryParams
from load_model import LoadParams, LoadInputs, NetworkMode, CompMode
from simulate import BatterySimulator, SimConfig


# ============================================================================
# 用户行为概率分布定义
# ============================================================================

@dataclass
class UserBehaviorSample:
    """一次用户行为采样"""
    session_duration: float        # 应用使用时长 (s)
    inter_arrival_time: float      # 应用到达间隔 (s)
    brightness_factor: float       # 亮度系数 [0, 1]
    network_traffic_factor: float  # 网络流量系数
    active_ratio: float            # 活跃时间占比


@dataclass
class ScenarioBSample:
    """场景B随机采样参数"""
    screen_nits: float
    d_comp_social: float
    d_comp_standby: float
    d_comp_video: float
    u_tx_social: float
    u_tx_standby: float
    u_tx_video: float
    d_bg_social: float
    d_bg_standby: float
    d_bg_video: float


class UserBehaviorDistributions:
    """
    用户行为概率分布
    
    基于文献的分布选择：
    - Session Duration: Log-Normal (长尾分布，大部分短会话，少数长会话)
    - Inter-arrival Time: Exponential (泊松过程假设)
    - Brightness: Beta (有界 [0,1]，通常集中在中等亮度)
    - Network Traffic: Weibull (常用于互联网流量建模)
    """
    
    def __init__(self, seed: int = None):
        self.rng = np.random.default_rng(seed)
        
        # ===== 应用使用时长: 对数正态分布 =====
        # 文献参考: "Mean session length is 4.5 minutes, tail extends to 60+ minutes"
        # μ = ln(median), σ 控制分散程度
        # 设置: 中位数 ~2.5 min, 均值 ~4.5 min, 尾部可达 30+ min
        self.session_mu = np.log(150)   # ln(2.5 min = 150s)
        self.session_sigma = 0.9        # 控制长尾程度
        
        # ===== 应用到达间隔: 指数分布 (泊松过程) =====
        # 假设: 平均每小时查看手机 30-50 次
        # λ = 40 次/小时 = 40/3600 次/秒
        self.arrival_rate = 40 / 3600   # events per second
        
        # ===== 屏幕亮度: Beta分布 =====
        # 大多数用户使用 40%-70% 亮度
        # Beta(α=2.5, β=2.0) 峰值约在 0.55
        self.brightness_alpha = 2.5
        self.brightness_beta = 2.0
        self.brightness_min = 0.15   # 最低亮度
        self.brightness_max = 1.0    # 最高亮度
        
        # ===== 网络流量: 韦布尔分布 =====
        # 浏览网页: 小数据包突发; 视频: 大数据流持续
        # Weibull(k=1.2, λ=0.5) 用于流量因子
        self.traffic_shape = 1.2     # k (形状参数)
        self.traffic_scale = 0.5     # λ (尺度参数)
    
    def sample_session_duration(self) -> float:
        """
        采样应用使用时长 (对数正态分布)
        
        Returns:
            session duration in seconds
        """
        duration = self.rng.lognormal(self.session_mu, self.session_sigma)
        # 限制在合理范围 [5s, 3600s]
        return np.clip(duration, 5, 3600)
    
    def sample_inter_arrival(self) -> float:
        """
        采样应用到达间隔 (指数分布 -> 泊松过程)
        
        Returns:
            inter-arrival time in seconds
        """
        # 指数分布: E[X] = 1/λ
        return self.rng.exponential(1.0 / self.arrival_rate)
    
    def sample_brightness(self) -> float:
        """
        采样屏幕亮度 (Beta分布)
        
        Returns:
            brightness factor in [brightness_min, brightness_max]
        """
        raw = self.rng.beta(self.brightness_alpha, self.brightness_beta)
        # 映射到实际亮度范围
        return self.brightness_min + (self.brightness_max - self.brightness_min) * raw
    
    def sample_traffic(self) -> float:
        """
        采样网络流量系数 (韦布尔分布)
        
        Returns:
            traffic factor (typically 0-2, capped at 3)
        """
        raw = self.rng.weibull(self.traffic_shape) * self.traffic_scale
        # 限制在合理范围
        return np.clip(raw, 0.05, 3.0)
    
    def compute_active_ratio(self, session_duration: float, 
                              inter_arrival: float) -> float:
        """
        计算活跃时间占比
        
        active_ratio = session_duration / (session_duration + inter_arrival)
        
        这决定了屏幕亮/灭的占空比
        """
        total_cycle = session_duration + inter_arrival
        return session_duration / total_cycle if total_cycle > 0 else 0.5
    
    def sample(self) -> UserBehaviorSample:
        """采样一组完整的用户行为参数"""
        session = self.sample_session_duration()
        arrival = self.sample_inter_arrival()
        
        return UserBehaviorSample(
            session_duration=session,
            inter_arrival_time=arrival,
            brightness_factor=self.sample_brightness(),
            network_traffic_factor=self.sample_traffic(),
            active_ratio=self.compute_active_ratio(session, arrival)
        )


class ScenarioBDistributions:
    """
    场景B（日常循环）随机分布
    基于 Scenario B 校准参数进行轻微随机化
    """
    def __init__(self, seed: int = None):
        self.rng = np.random.default_rng(seed)
        
        # 基准参数（来自 scenarios.py）
        self.screen_nits_mean = 200.0
        self.screen_nits_std = 40.0
        self.screen_nits_min = 50.0
        self.screen_nits_max = 300.0
        
        self.d_comp_social = 0.30
        self.d_comp_standby = 0.03
        self.d_comp_video = 0.70
        self.d_comp_std = 0.10
        
        self.u_tx_social = 0.20
        self.u_tx_standby = 0.02
        self.u_tx_video = 0.40
        self.u_tx_std = 0.08
        
        self.d_bg_social = 0.12
        self.d_bg_standby = 0.05
        self.d_bg_video = 0.15
        self.d_bg_std = 0.03
    
    def _clip(self, x: float, low: float, high: float) -> float:
        return float(np.clip(x, low, high))
    
    def _sample_norm(self, mean: float, std: float, low: float, high: float) -> float:
        return self._clip(self.rng.normal(mean, std), low, high)
    
    def sample(self) -> ScenarioBSample:
        return ScenarioBSample(
            screen_nits=self._sample_norm(self.screen_nits_mean, self.screen_nits_std,
                                          self.screen_nits_min, self.screen_nits_max),
            d_comp_social=self._sample_norm(self.d_comp_social, self.d_comp_std, 0.05, 0.80),
            d_comp_standby=self._sample_norm(self.d_comp_standby, self.d_comp_std, 0.01, 0.20),
            d_comp_video=self._sample_norm(self.d_comp_video, self.d_comp_std, 0.30, 0.95),
            u_tx_social=self._sample_norm(self.u_tx_social, self.u_tx_std, 0.02, 0.80),
            u_tx_standby=self._sample_norm(self.u_tx_standby, self.u_tx_std, 0.00, 0.20),
            u_tx_video=self._sample_norm(self.u_tx_video, self.u_tx_std, 0.05, 1.00),
            d_bg_social=self._sample_norm(self.d_bg_social, self.d_bg_std, 0.02, 0.40),
            d_bg_standby=self._sample_norm(self.d_bg_standby, self.d_bg_std, 0.01, 0.20),
            d_bg_video=self._sample_norm(self.d_bg_video, self.d_bg_std, 0.03, 0.50)
        )


# ============================================================================
# 随机化负载模型
# ============================================================================

def create_scenario_b_load_inputs(
    sample: ScenarioBSample,
    cycle_seconds: float = 5400.0
) -> LoadInputs:
    """
    场景B（日常循环）随机化负载
    周期: 社交30min → 待机30min → 视频30min
    """
    def _phase(t: float) -> float:
        return t % cycle_seconds
    
    def d_comp_func(t: float) -> float:
        t_mod = _phase(t)
        if t_mod < 1800:
            return sample.d_comp_social
        if t_mod < 3600:
            return sample.d_comp_standby
        return sample.d_comp_video
    
    def u_tx_func(t: float) -> float:
        t_mod = _phase(t)
        if t_mod < 1800:
            return sample.u_tx_social
        if t_mod < 3600:
            return sample.u_tx_standby
        return sample.u_tx_video
    
    def d_bg_func(t: float) -> float:
        t_mod = _phase(t)
        if t_mod < 1800:
            return sample.d_bg_social
        if t_mod < 3600:
            return sample.d_bg_standby
        return sample.d_bg_video
    
    def u_spk_func(t: float) -> float:
        return 1.0 if (_phase(t) >= 3600) else 0.0
    
    return LoadInputs(
        brightness=lambda t: 0.0,
        screen_nits=sample.screen_nits,
        d_comp=d_comp_func,
        u_tx=u_tx_func,
        gps_on=lambda t: 0.0,
        f_loc=lambda t: 0.0,
        sky=0.05,
        d_bg=d_bg_func,
        u_spk=u_spk_func,
        network_mode=NetworkMode.WIFI,
        comp_mode=CompMode.VIDEO
    )

def create_stochastic_load_inputs(
    sample: UserBehaviorSample,
    base_d_comp: float = 0.4,
    simulation_duration: float = 24 * 3600
) -> LoadInputs:
    """
    根据用户行为采样创建随机化负载输入
    
    关键：只随机化用户行为系数，不修改物理参数
    
    I(t) 的构成要素随机化:
    - brightness(t): 由 Beta 分布采样决定
    - d_comp(t): 受 session_duration 影响
    - u_tx(t): 由 Weibull 分布采样决定
    - 屏幕占空比: 由 active_ratio (来自泊松过程) 决定
    """
    
    # 活跃比例决定屏幕亮/灭周期
    active_ratio = sample.active_ratio
    session_dur = sample.session_duration
    inter_arrival = sample.inter_arrival_time
    cycle_period = session_dur + inter_arrival
    
    # ===== 亮度函数: 活跃时使用采样亮度，休眠时为 0 =====
    def brightness_func(t: float) -> float:
        if cycle_period <= 0:
            return sample.brightness_factor * 0.5
        phase = t % cycle_period
        if phase < session_dur:
            # 活跃期: 使用采样的亮度
            return sample.brightness_factor
        else:
            # 休眠期: 屏幕关闭
            return 0.0
    
    # ===== 计算占空比: 与 session_duration 正相关 =====
    # session 越长 -> 用户越投入 -> 计算负载越高
    session_intensity = min(sample.session_duration / 300, 1.5)  # 归一化到 5min
    
    def d_comp_func(t: float) -> float:
        if cycle_period <= 0:
            return base_d_comp
        phase = t % cycle_period
        if phase < session_dur:
            # 活跃期: 较高计算负载
            return min(base_d_comp * session_intensity, 0.95)
        else:
            # 休眠期: 后台负载
            return 0.05
    
    # ===== 网络传输: 由 Weibull 分布决定基础流量 =====
    base_tx = 0.15  # 基础传输占空比
    
    def u_tx_func(t: float) -> float:
        if cycle_period <= 0:
            return base_tx * sample.network_traffic_factor
        phase = t % cycle_period
        if phase < session_dur:
            # 活跃期: 使用采样的流量因子
            return min(base_tx * sample.network_traffic_factor, 1.0)
        else:
            # 休眠期: 极低后台流量
            return 0.02
    
    # ===== 后台负载: 与活跃比例相关 =====
    d_bg_val = 0.03 + 0.05 * active_ratio  # 活跃度越高，后台任务越多
    
    return LoadInputs(
        brightness=brightness_func,
        d_comp=d_comp_func,
        u_tx=u_tx_func,
        gps_on=lambda t: 0.0,
        f_loc=lambda t: 0.0,
        sky=0.5,
        d_bg=lambda t: d_bg_val,
        u_spk=lambda t: 0.0,
        network_mode=NetworkMode.LTE_4G
    )


# ============================================================================
# 蒙特卡洛模拟引擎
# ============================================================================

def run_single_simulation(
    sample: Union[UserBehaviorSample, ScenarioBSample],
    bp: BatteryParams,
    lp: LoadParams,
    config: SimConfig,
    create_inputs_func: Callable[[Union[UserBehaviorSample, ScenarioBSample]], LoadInputs] = create_stochastic_load_inputs
) -> float:
    """运行单次仿真，返回 TTE (小时)"""
    inputs = create_inputs_func(sample)
    sim = BatterySimulator(bp, lp, inputs, config)
    result = sim.run()
    return result.TTE / 3600


def run_monte_carlo_simulation(
    n_samples: int = 1000,
    seed: int = 42,
    output_dir: str = "plots",
    verbose: bool = True,
    scenario: str = "generic"
) -> pd.DataFrame:
    """
    运行蒙特卡洛模拟
    
    外层循环包裹 ODE 解算器，运行 n_samples 次仿真
    
    Args:
        n_samples: 模拟次数
        seed: 随机种子
        output_dir: 输出目录
        verbose: 是否打印进度
    
    Returns:
        包含所有仿真结果的 DataFrame
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 初始化分布采样器
    if scenario.lower() in ["b", "scenario_b"]:
        distributions = ScenarioBDistributions(seed=seed)
        create_inputs_func = create_scenario_b_load_inputs
        scenario_name = "Scenario B: Daily Cycle"
        output_basename = "monte_carlo_scenario_b"
    else:
        distributions = UserBehaviorDistributions(seed=seed)
        create_inputs_func = create_stochastic_load_inputs
        scenario_name = "Generic Mixed Usage"
        output_basename = "monte_carlo_user_behavior"
    
    # 固定的物理参数（不随机化）
    bp = BatteryParams()
    lp = LoadParams()
    config = SimConfig(t_max=48 * 3600, dt_output=60.0)  # 最长48小时
    
    results = []
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"用户行为蒙特卡洛模拟 - {scenario_name} - {n_samples} 次仿真")
        print(f"{'='*60}")
        print("\n概率分布配置:")
        if scenario.lower() in ["b", "scenario_b"]:
            print(f"  • Screen nits: Normal(μ={distributions.screen_nits_mean:.0f}, σ={distributions.screen_nits_std:.0f})")
            print(f"  • d_comp: Normal(σ={distributions.d_comp_std:.2f}) [social/standby/video]")
            print(f"  • u_tx: Normal(σ={distributions.u_tx_std:.2f}) [social/standby/video]")
            print(f"  • d_bg: Normal(σ={distributions.d_bg_std:.2f}) [social/standby/video]")
            print("  • Network: WiFi | CompMode: VIDEO")
        else:
            print(f"  • 应用使用时长: Log-Normal(μ={distributions.session_mu:.2f}, σ={distributions.session_sigma:.2f})")
            print(f"  • 应用到达间隔: Exponential(λ={distributions.arrival_rate*3600:.1f}/hour) [泊松过程]")
            print(f"  • 屏幕亮度: Beta(α={distributions.brightness_alpha}, β={distributions.brightness_beta})")
            print(f"  • 网络流量: Weibull(k={distributions.traffic_shape}, λ={distributions.traffic_scale})")
        print(f"\n开始仿真...")
    
    for i in range(n_samples):
        if verbose and (i + 1) % 100 == 0:
            print(f"  进度: {i+1}/{n_samples} ({(i+1)/n_samples*100:.0f}%)")
        
        # 采样用户行为
        sample = distributions.sample()
        
        # 运行仿真
        tte_hours = run_single_simulation(sample, bp, lp, config, create_inputs_func)
        
        if scenario.lower() in ["b", "scenario_b"]:
            results.append({
                'run': i + 1,
                'TTE_hours': tte_hours,
                'screen_nits': sample.screen_nits,
                'd_comp_social': sample.d_comp_social,
                'd_comp_standby': sample.d_comp_standby,
                'd_comp_video': sample.d_comp_video,
                'u_tx_social': sample.u_tx_social,
                'u_tx_standby': sample.u_tx_standby,
                'u_tx_video': sample.u_tx_video,
                'd_bg_social': sample.d_bg_social,
                'd_bg_standby': sample.d_bg_standby,
                'd_bg_video': sample.d_bg_video
            })
        else:
            results.append({
                'run': i + 1,
                'TTE_hours': tte_hours,
                'session_duration_s': sample.session_duration,
                'inter_arrival_s': sample.inter_arrival_time,
                'brightness': sample.brightness_factor,
                'traffic_factor': sample.network_traffic_factor,
                'active_ratio': sample.active_ratio
            })
    
    df = pd.DataFrame(results)
    
    # 保存结果
    csv_path = os.path.join(output_dir, f'{output_basename}.csv')
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    
    if verbose:
        print(f"\n✓ 结果已保存: {csv_path}")
    
    return df


# ============================================================================
# 可视化
# ============================================================================

def plot_tte_distribution(
    df: pd.DataFrame,
    output_dir: str = "plots",
    show_plot: bool = True,
    scenario_name: str = "Generic Mixed Usage",
    output_basename: str = "monte_carlo_tte_distribution"
) -> None:
    """
    绘制 TTE 分布图 - 直方图 + 箱线图组合
    
    布局:
    - 上方: 直方图 + 正态拟合曲线
    - 下方: 水平箱线图 (同步 x 轴)
    """
    
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    fig = plt.figure(figsize=(12, 9))
    gs = GridSpec(3, 1, height_ratios=[4, 1, 0.3], hspace=0.05)
    
    tte = df['TTE_hours']
    
    # ===== 上方: 直方图 + 拟合曲线 =====
    ax1 = fig.add_subplot(gs[0])
    
    # 直方图
    n, bins, patches = ax1.hist(tte, bins=40, density=True, alpha=0.7,
                                 color='#4C72B0', edgecolor='white', linewidth=0.5)
    
    # 正态分布拟合
    mu, std = tte.mean(), tte.std()
    x = np.linspace(tte.min() - 0.5, tte.max() + 0.5, 200)
    pdf_norm = stats.norm.pdf(x, mu, std)
    ax1.plot(x, pdf_norm, 'r-', linewidth=2.5, 
             label=f'Normal Fit: μ={mu:.2f}h, σ={std:.2f}h')
    
    # 核密度估计
    kde = stats.gaussian_kde(tte)
    pdf_kde = kde(x)
    ax1.plot(x, pdf_kde, 'g--', linewidth=2, alpha=0.8,
             label='Kernel Density Estimate')
    
    ax1.set_ylabel('Probability Density', fontsize=12)
    ax1.set_title(f'Monte Carlo TTE Distribution - {scenario_name} (n={len(df)} simulations)', 
                  fontsize=14, fontweight='bold')
    ax1.legend(loc='upper right', fontsize=10)
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.set_xlim(tte.min() - 1, tte.max() + 1)
    
    # 添加统计信息框
    q025, q975 = tte.quantile(0.025), tte.quantile(0.975)
    q05, q95 = tte.quantile(0.05), tte.quantile(0.95)
    cv = std / mu * 100
    
    stats_text = (
        f'Statistics Summary\n'
        f'─────────────────\n'
        f'Mean:     {mu:.2f} h\n'
        f'Std Dev:  {std:.2f} h\n'
        f'Median:   {tte.median():.2f} h\n'
        f'Min:      {tte.min():.2f} h\n'
        f'Max:      {tte.max():.2f} h\n'
        f'─────────────────\n'
        f'90% CI:   [{q05:.2f}, {q95:.2f}] h\n'
        f'95% CI:   [{q025:.2f}, {q975:.2f}] h\n'
        f'CV:       {cv:.1f}%'
    )
    ax1.text(0.02, 0.98, stats_text, transform=ax1.transAxes,
             fontsize=10, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#FFFACD', 
                       edgecolor='#DEB887', alpha=0.9))
    
    # 标记均值和置信区间
    ax1.axvline(mu, color='red', linestyle='-', linewidth=1.5, alpha=0.8)
    ax1.axvline(q025, color='orange', linestyle=':', linewidth=1.5, alpha=0.8)
    ax1.axvline(q975, color='orange', linestyle=':', linewidth=1.5, alpha=0.8)
    ax1.axvspan(q025, q975, alpha=0.1, color='orange')
    
    # ===== 下方: 箱线图 =====
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    
    bp = ax2.boxplot(tte, vert=False, widths=0.6, patch_artist=True,
                      boxprops=dict(facecolor='#4C72B0', alpha=0.7),
                      medianprops=dict(color='red', linewidth=2),
                      whiskerprops=dict(color='#4C72B0', linewidth=1.5),
                      capprops=dict(color='#4C72B0', linewidth=1.5),
                      flierprops=dict(marker='o', markerfacecolor='#4C72B0', 
                                     markersize=4, alpha=0.5))
    
    ax2.set_xlabel('Time-to-Empty (hours)', fontsize=12)
    ax2.set_yticks([])
    ax2.grid(True, alpha=0.3, axis='x', linestyle='--')
    
    # 隐藏上图 x 轴刻度
    plt.setp(ax1.get_xticklabels(), visible=False)
    
    plt.tight_layout()
    
    # 保存图片
    for fmt in ['png', 'pdf']:
        filepath = os.path.join(output_dir, f'{output_basename}.{fmt}')
        plt.savefig(filepath, dpi=300, bbox_inches='tight', facecolor='white')
    
    print(f"✓ 已保存: {output_basename}.png/pdf")
    
    if show_plot:
        plt.show()
    else:
        plt.close()


def plot_input_distributions(
    df: pd.DataFrame,
    output_dir: str = "plots",
    show_plot: bool = True
) -> None:
    """绘制输入参数分布图 - 验证采样是否符合预期分布"""
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Session Duration - 应该是 Log-Normal
    ax = axes[0, 0]
    ax.hist(df['session_duration_s'] / 60, bins=50, density=True, 
            alpha=0.7, color='steelblue', edgecolor='white')
    ax.set_xlabel('Session Duration (minutes)')
    ax.set_ylabel('Density')
    ax.set_title('Session Duration (Log-Normal)')
    ax.axvline(df['session_duration_s'].mean() / 60, color='red', 
               linestyle='--', label=f'Mean={df["session_duration_s"].mean()/60:.1f}min')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Inter-arrival Time - 应该是 Exponential
    ax = axes[0, 1]
    ax.hist(df['inter_arrival_s'] / 60, bins=50, density=True, 
            alpha=0.7, color='forestgreen', edgecolor='white')
    ax.set_xlabel('Inter-arrival Time (minutes)')
    ax.set_ylabel('Density')
    ax.set_title('Inter-arrival Time (Exponential)')
    ax.axvline(df['inter_arrival_s'].mean() / 60, color='red', 
               linestyle='--', label=f'Mean={df["inter_arrival_s"].mean()/60:.1f}min')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Brightness - 应该是 Beta
    ax = axes[1, 0]
    ax.hist(df['brightness'], bins=40, density=True, 
            alpha=0.7, color='orange', edgecolor='white')
    ax.set_xlabel('Brightness Factor')
    ax.set_ylabel('Density')
    ax.set_title('Screen Brightness (Beta)')
    ax.axvline(df['brightness'].mean(), color='red', 
               linestyle='--', label=f'Mean={df["brightness"].mean():.2f}')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Traffic Factor - 应该是 Weibull
    ax = axes[1, 1]
    ax.hist(df['traffic_factor'], bins=40, density=True, 
            alpha=0.7, color='purple', edgecolor='white')
    ax.set_xlabel('Network Traffic Factor')
    ax.set_ylabel('Density')
    ax.set_title('Network Traffic (Weibull)')
    ax.axvline(df['traffic_factor'].mean(), color='red', 
               linestyle='--', label=f'Mean={df["traffic_factor"].mean():.2f}')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.suptitle('User Behavior Input Distributions', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    # 保存
    for fmt in ['png', 'pdf']:
        filepath = os.path.join(output_dir, f'monte_carlo_input_distributions.{fmt}')
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
    
    print(f"✓ 已保存: monte_carlo_input_distributions.png/pdf")
    
    if show_plot:
        plt.show()
    else:
        plt.close()


def plot_correlation_analysis(
    df: pd.DataFrame,
    output_dir: str = "plots",
    show_plot: bool = True
) -> None:
    """绘制输入参数与 TTE 的相关性分析"""
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    params = [
        ('active_ratio', 'Active Ratio'),
        ('brightness', 'Brightness'),
        ('traffic_factor', 'Traffic Factor'),
        ('session_duration_s', 'Session Duration (s)')
    ]
    
    for ax, (param, label) in zip(axes.flatten(), params):
        ax.scatter(df[param], df['TTE_hours'], alpha=0.3, s=10, c='steelblue')
        
        # 添加趋势线
        z = np.polyfit(df[param], df['TTE_hours'], 1)
        p = np.poly1d(z)
        x_line = np.linspace(df[param].min(), df[param].max(), 100)
        ax.plot(x_line, p(x_line), 'r-', linewidth=2)
        
        # 计算相关系数
        corr = df[param].corr(df['TTE_hours'])
        ax.set_xlabel(label)
        ax.set_ylabel('TTE (hours)')
        ax.set_title(f'{label} vs TTE (r={corr:.3f})')
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('Correlation: User Behavior → TTE', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    # 保存
    for fmt in ['png', 'pdf']:
        filepath = os.path.join(output_dir, f'monte_carlo_correlation.{fmt}')
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
    
    print(f"✓ 已保存: monte_carlo_correlation.png/pdf")
    
    if show_plot:
        plt.show()
    else:
        plt.close()


# ============================================================================
# 主函数
# ============================================================================

def main():
    """主函数 - 运行完整的蒙特卡洛分析"""
    import argparse
    
    parser = argparse.ArgumentParser(description="User behavior Monte Carlo simulation")
    parser.add_argument("-n", "--samples", type=int, default=1000, help="Number of samples")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--scenario", type=str, default="generic",
                        choices=["generic", "b", "scenario_b"],
                        help="Scenario: generic or b (Scenario B: Daily Cycle)")
    parser.add_argument("--no-plot", action="store_true", help="Skip plotting")
    args = parser.parse_args()
    
    print("\n" + "="*70)
    print("   用户行为蒙特卡洛模拟 - 电池续航不确定性分析")
    print("="*70)
    
    # 运行模拟
    df = run_monte_carlo_simulation(n_samples=args.samples, seed=args.seed, verbose=True, scenario=args.scenario)
    
    # 统计摘要
    tte = df['TTE_hours']
    print("\n" + "="*70)
    print("   TTE 统计摘要")
    print("="*70)
    print(f"\n  样本数:    {len(df)}")
    print(f"  均值:      {tte.mean():.2f} h")
    print(f"  标准差:    {tte.std():.2f} h")
    print(f"  中位数:    {tte.median():.2f} h")
    print(f"  最小值:    {tte.min():.2f} h")
    print(f"  最大值:    {tte.max():.2f} h")
    print(f"  5% 分位:   {tte.quantile(0.05):.2f} h")
    print(f"  95% 分位:  {tte.quantile(0.95):.2f} h")
    print(f"  变异系数:  {tte.std()/tte.mean()*100:.1f}%")
    
    # 绘制图表
    if not args.no_plot:
        print("\n" + "="*70)
        print("   生成可视化图表")
        print("="*70)
        
        if args.scenario.lower() in ["b", "scenario_b"]:
            plot_tte_distribution(
                df,
                show_plot=False,
                scenario_name="Scenario B: Daily Cycle",
                output_basename="monte_carlo_scenario_b_tte_distribution"
            )
        else:
            plot_tte_distribution(df, show_plot=False)
            plot_input_distributions(df, show_plot=False)
            plot_correlation_analysis(df, show_plot=False)
    
    print("\n" + "="*70)
    print("   完成！所有结果已保存到 plots/ 目录")
    print("="*70)
    
    return df


if __name__ == "__main__":
    main()
