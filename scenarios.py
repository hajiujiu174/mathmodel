"""
场景定义模块 v2.1

支持两种定义方式：
1. 函数式定义（原有方式，适合复杂场景）
2. 表格式定义（新增，适合分段场景）

表格式定义示例：
    scenario = create_cyclic_scenario(
        name="ScenarioB",
        description="日常使用循环",
        phases=[
            # (结束时间, 亮度, 计算占空比, 网络占空比, GPS开, 定位频率, 后台占空比)
            (1800,  0.5, 0.50, 0.30, 0, 0, 0.1),  # 社交
            (3600,  0.0, 0.10, 0.10, 0, 0, 0.1),  # 待机
            (5400,  0.7, 0.75, 0.50, 0, 0, 0.1),  # 视频
        ],
        sky=0.05,
        network_mode=NetworkMode.WIFI,
        cyclic=True  # 循环
    )
"""

from dataclasses import dataclass, field
from typing import Callable, List, Tuple, Union, Optional
import numpy as np

from load_model import LoadParams, LoadInputs, NetworkMode, CompMode


# ============================================================================
# 表格式场景生成器（新增）
# ============================================================================

# 阶段元组格式: (end_time, brightness, d_comp, u_tx, gps_on, f_loc, d_bg)
PhaseRow = Tuple[float, float, float, float, float, float, float]


def create_cyclic_scenario(
    name: str,
    description: str,
    phases: List[PhaseRow],
    sky: float = 0.8,
    network_mode: NetworkMode = NetworkMode.WIFI,
    cyclic: bool = True,
    u_spk: float = 1.0  # 扬声器开关：默认开启
) -> "ScenarioConfig":
    """
    通用分段循环场景生成器
    
    参数:
        name: 场景名称
        description: 场景描述
        phases: 分段列表，每段格式:
            (end_time, brightness, d_comp, u_tx, gps_on, f_loc, d_bg)
            - end_time: 该阶段结束时间(s)
            - brightness: 屏幕亮度 [0,1]
            - d_comp: 计算占空比 [0,1]
            - u_tx: 网络活跃占空比 [0,1]
            - gps_on: GPS开关 {0,1}
            - f_loc: 定位更新频率 (Hz)
            - d_bg: 后台占空比 [0,1]
        sky: 天空可见度/遮挡因子 [0,1]
        network_mode: 网络模式 (WIFI, LTE_4G, LTE_5G)
        cyclic: 是否循环
        u_spk: 扬声器开关 {0,1}，默认1（开启）
    
    返回:
        ScenarioConfig 对象
    """
    # 计算周期长度
    cycle = phases[-1][0]
    
    # 扬声器常数
    _u_spk = u_spk
    
    # 构建查找函数
    def _get_phase_value(t: float, col_idx: int) -> float:
        if cyclic:
            t = t % cycle
        for phase in phases:
            if t < phase[0]:
                return phase[col_idx]
        return phases[-1][col_idx]  # 超出范围返回最后阶段
    
    return ScenarioConfig(
        name=name,
        description=description,
        brightness=lambda t: _get_phase_value(t, 1),
        d_comp=lambda t: _get_phase_value(t, 2),
        u_tx=lambda t: _get_phase_value(t, 3),
        gps_on=lambda t: _get_phase_value(t, 4),
        f_loc=lambda t: _get_phase_value(t, 5),
        d_bg=lambda t: _get_phase_value(t, 6),
        sky=sky,
        network_mode=network_mode,
        u_spk=lambda t: _u_spk
    )


# ============================================================================
# 核心数据结构
# ============================================================================

@dataclass
class ScenarioConfig:
    """场景配置（支持 nits 口径和分场景计算上限）"""
    name: str
    description: str
    brightness: Callable[[float], float]
    d_comp: Callable[[float], float]
    u_tx: Callable[[float], float]
    gps_on: Callable[[float], float]
    f_loc: Callable[[float], float]
    d_bg: Callable[[float], float]
    sky: float = 0.8
    network_mode: NetworkMode = NetworkMode.LTE_4G  # 4G 为最常用移动网络
    # 扬声器开关：默认开启，standby/social 场景关闭
    u_spk: Callable[[float], float] = field(default_factory=lambda: lambda t: 1.0)
    # nits 口径亮度（可选，若设置则优先于 brightness）
    screen_nits: Optional[float] = None
    # 计算模式（选择 P_comp_hi 上限）
    comp_mode: str = CompMode.DEFAULT
    
    def to_load_inputs(self) -> LoadInputs:
        return LoadInputs(
            brightness=self.brightness,
            d_comp=self.d_comp,
            u_tx=self.u_tx,
            gps_on=self.gps_on,
            f_loc=self.f_loc,
            sky=self.sky,
            d_bg=self.d_bg,
            network_mode=self.network_mode,
            u_spk=self.u_spk,
            screen_nits=self.screen_nits,
            comp_mode=self.comp_mode
        )


def create_standby_scenario() -> ScenarioConfig:
    """
    待机场景
    
    特点：
    - 屏幕关闭 (b=0)
    - 极低计算 (d_comp≈0.02)
    - 偶尔推送同步（每 15 分钟）
    - 无 GPS
    """
    def brightness(t: float) -> float:
        return 0.0
    
    def d_comp(t: float) -> float:
        # 极低基础 + 周期性推送检查
        period = 900  # 15 min
        if (t % period) < 8:
            return 0.12  # 推送检查
        return 0.02
    
    def u_tx(t: float) -> float:
        # 每 15 分钟同步一次
        period = 900
        if (t % period) < 5:
            return 0.7
        return 0.0
    
    def gps_on(t: float) -> float:
        return 0.0
    
    def f_loc(t: float) -> float:
        return 0.0
    
    def d_bg(t: float) -> float:
        return 0.03
    
    return ScenarioConfig(
        name="Standby",
        description="屏幕关闭待机 + 推送同步",
        brightness=brightness,
        d_comp=d_comp,
        u_tx=u_tx,
        gps_on=gps_on,
        f_loc=f_loc,
        d_bg=d_bg,
        sky=0.8,
        network_mode=NetworkMode.WIFI,
        u_spk=lambda t: 0.0  # 待机关闭扬声器
    )


def create_video_scenario() -> ScenarioConfig:
    """
    视频播放场景
    
    特点：
    - 中等亮度 (b=0.55)
    - 中等计算 (d_comp≈0.3，硬件解码)
    - 无网络（本地播放）
    - 无 GPS
    """
    def brightness(t: float) -> float:
        return 0.55
    
    def d_comp(t: float) -> float:
        # 稳定的硬件解码负载
        return 0.30 + 0.03 * np.sin(2 * np.pi * t / 60)
    
    def u_tx(t: float) -> float:
        return 0.0
    
    def gps_on(t: float) -> float:
        return 0.0
    
    def f_loc(t: float) -> float:
        return 0.0
    
    def d_bg(t: float) -> float:
        return 0.06
    
    return ScenarioConfig(
        name="Video",
        description="本地视频播放",
        brightness=brightness,
        d_comp=d_comp,
        u_tx=u_tx,
        gps_on=gps_on,
        f_loc=f_loc,
        d_bg=d_bg,
        sky=0.8,
        network_mode=NetworkMode.WIFI,
        u_spk=lambda t: 1.0  # 视频开启扬声器
    )


def create_navigation_scenario() -> ScenarioConfig:
    """
    导航场景（重点场景，展示 GPS 状态机）
    
    特点：
    - 高亮度 (b=0.85)
    - 中等计算 (d_comp≈0.35，地图渲染)
    - 频繁 GPS (g=1, f_loc=1Hz)
    - 持续网络（路况更新、地图瓦片）
    - 使用 4G
    - sky=0.5（车内遮挡）
    """
    def brightness(t: float) -> float:
        return 0.85
    
    def d_comp(t: float) -> float:
        # 地图渲染 + 路径计算
        base = 0.35
        # 路径重算（每分钟）
        if (t % 60) < 4:
            return 0.65
        return base + 0.08 * np.sin(2 * np.pi * t / 15)
    
    def u_tx(t: float) -> float:
        # 路况更新 + 地图瓦片
        period = 25  # 25s 周期
        phase = t % period
        if phase < 4:
            return 0.65
        return 0.12
    
    def gps_on(t: float) -> float:
        return 1.0
    
    def f_loc(t: float) -> float:
        return 1.0  # 1Hz 定位
    
    def d_bg(t: float) -> float:
        return 0.12
    
    return ScenarioConfig(
        name="Navigation",
        description="车载导航（GPS + 地图 + 网络）",
        brightness=brightness,
        d_comp=d_comp,
        u_tx=u_tx,
        gps_on=gps_on,
        f_loc=f_loc,
        d_bg=d_bg,
        sky=0.5,  # 车内遮挡
        network_mode=NetworkMode.LTE_4G,
        u_spk=lambda t: 1.0  # 语音导航开启扬声器
    )


def create_gaming_scenario() -> ScenarioConfig:
    """
    游戏场景
    
    特点：
    - 屏幕全亮 (b=1.0)
    - 高计算占空比 (d_comp≈0.85，峰值 CPU/GPU)
    - 持续网络（在线游戏同步）
    - 无 GPS
    - 使用 WiFi
    """
    def brightness(t: float) -> float:
        return 1.0
    
    def d_comp(t: float) -> float:
        # 持续高负载，加载画面时下降
        period = 120  # 2 min 周期
        phase = (t % period) / period
        if phase < 0.08:  # 加载阶段
            return 0.45
        # 游戏波动
        return 0.82 + 0.08 * np.sin(2 * np.pi * t / 20)
    
    def u_tx(t: float) -> float:
        # 周期性网络同步
        period = 0.4  # 400ms 周期
        phase = (t % period) / period
        return 0.55 if phase < 0.35 else 0.15
    
    def gps_on(t: float) -> float:
        return 0.0
    
    def f_loc(t: float) -> float:
        return 0.0
    
    def d_bg(t: float) -> float:
        return 0.04  # 游戏时后台抑制
    
    return ScenarioConfig(
        name="Gaming",
        description="高性能在线游戏",
        brightness=brightness,
        d_comp=d_comp,
        u_tx=u_tx,
        gps_on=gps_on,
        f_loc=f_loc,
        d_bg=d_bg,
        sky=0.8,
        network_mode=NetworkMode.WIFI,
        u_spk=lambda t: 1.0  # 游戏开启扬声器
    )


# ============================================================================
# 用户自定义场景（表格式定义 - 简洁易改）
# ============================================================================
#
# 格式说明：每行 = (结束时间, 亮度, 计算占空比, 网络占空比, GPS开, 定位频率, 后台占空比)
#   - end_time: 该阶段结束时间(s)，各阶段从0开始累加
#   - brightness: 屏幕亮度 [0,1]
#   - d_comp: 计算占空比 [0,1]  
#   - u_tx: 网络活跃占空比 [0,1]
#   - gps_on: GPS开关 {0,1}
#   - f_loc: 定位更新频率 (Hz), 通常 0~1
#   - d_bg: 后台占空比 [0,1]
#
# 网络模式: NetworkMode.WIFI, NetworkMode.LTE_4G, NetworkMode.NR_5G
# ============================================================================

# ------------------------------------------------------------------------------
# 场景 A: 纯待机（息屏低功耗）
# 特点：屏幕关闭，极低计算/网络活动，WiFi，室温25°C
# 参数来源：用户校准表 A_pure_standby
# screen_nits=0, d_comp=0.02, u_tx=0.02, d_bg=0.05, u_spk=0, gps_on=0
# ------------------------------------------------------------------------------
SCENARIO_A = create_cyclic_scenario(
    name="ScenarioA",
    description="纯待机（息屏低功耗）",
    #        (结束时间, 亮度, 计算, 网络, GPS, 定位, 后台)
    phases=[
        (3600,   0.0, 0.02, 0.02,   0,   0, 0.05),  # 纯待机
    ],
    sky=0.05,
    network_mode=NetworkMode.WIFI,
    cyclic=True,
    u_spk=0.0  # 待机关闭扬声器
)

# ------------------------------------------------------------------------------
# 场景 B: 日常循环使用（社交→待机→视频，周期1.5h）
# 特点：典型混合使用，WiFi，室温25°C
# 参数来源：用户校准表 B_mix_social/idle/video
# B_mix_social:  screen_nits=200, d_comp=0.30, u_tx=0.20, d_bg=0.12, u_spk=0
# B_mix_idle:    screen_nits=0,   d_comp=0.03, u_tx=0.02, d_bg=0.05, u_spk=0
# B_mix_video:   screen_nits=200, d_comp=0.70, u_tx=0.40, d_bg=0.15, u_spk=1, comp_mode=VIDEO
# 使用 VIDEO comp_mode（P_comp_hi=2.0W），适合社交+视频混合场景
# ------------------------------------------------------------------------------
def _scenario_b_brightness(t: float) -> float:
    cycle = 5400  # 1.5h
    t_mod = t % cycle
    if t_mod < 1800:
        return 0.0  # brightness不用，由screen_nits决定
    elif t_mod < 3600:
        return 0.0  # 待机
    else:
        return 0.0  # brightness不用

def _scenario_b_d_comp(t: float) -> float:
    cycle = 5400
    t_mod = t % cycle
    if t_mod < 1800:
        return 0.30  # 社交
    elif t_mod < 3600:
        return 0.03  # 待机
    else:
        return 0.70  # 视频

def _scenario_b_u_tx(t: float) -> float:
    cycle = 5400
    t_mod = t % cycle
    if t_mod < 1800:
        return 0.20  # 社交
    elif t_mod < 3600:
        return 0.02  # 待机
    else:
        return 0.40  # 视频

def _scenario_b_d_bg(t: float) -> float:
    cycle = 5400
    t_mod = t % cycle
    if t_mod < 1800:
        return 0.12  # 社交
    elif t_mod < 3600:
        return 0.05  # 待机
    else:
        return 0.15  # 视频

def _scenario_b_screen_nits(t: float) -> float:
    """分阶段亮度(nits)"""
    cycle = 5400
    t_mod = t % cycle
    if t_mod < 1800:
        return 0.2  # 社交 (200 nits / 1000 nits peak = 0.2)
    elif t_mod < 3600:
        return 0.0    # 待机
    else:
        return 0.2  # 视频 (200 nits / 1000 nits peak = 0.2)

SCENARIO_B = ScenarioConfig(
    name="ScenarioB",
    description="日常循环（社交30min→待机30min→视频30min）",
    brightness=_scenario_b_brightness,
    d_comp=_scenario_b_d_comp,
    u_tx=_scenario_b_u_tx,
    gps_on=lambda t: 0.0,
    f_loc=lambda t: 0.0,
    d_bg=_scenario_b_d_bg,
    sky=0.05,
    network_mode=NetworkMode.WIFI,
    u_spk=lambda t: 1.0 if (t % 5400) >= 3600 else 0.0,  # 视频阶段开扬声器
    screen_nits=None,  # 使用 brightness 函数控制动态亮度
    comp_mode=CompMode.VIDEO  # 使用 VIDEO 模式 P_comp_hi=2.0W
)

# ------------------------------------------------------------------------------
# 场景 C: 极限高负载（游戏/压力测试）
# 特点：全亮屏、满载CPU/GPU、持续网络，WiFi，室温25°C
# 参数来源：用户校准表 C_stress_extreme
# screen_nits=1000, d_comp=0.90, u_tx=0.30, d_bg=0.20, u_spk=1
# 使用 DEFAULT comp_mode（P_comp_hi=4.5W），极限负载
# ------------------------------------------------------------------------------
SCENARIO_C = create_cyclic_scenario(
    name="ScenarioC",
    description="极限高负载（全亮屏+满载计算+持续网络）",
    #        (结束时间, 亮度, 计算, 网络, GPS, 定位, 后台)
    phases=[
        (3600,   1.0, 0.90, 0.30,   0,   0, 0.20),  # 极限负载 (1000 nits)
    ],
    sky=0.05,
    network_mode=NetworkMode.WIFI,
    cyclic=True,
    u_spk=1.0  # 游戏开启扬声器
)

# ------------------------------------------------------------------------------
# 场景 D: 导航场景（纯户外）
# 特点：GPS持续开启，高亮度户外环境，WiFi
# 参数来源：用户校准表 D_navigation_outdoor
# screen_nits=700, d_comp=0.50, u_tx=0.30, d_bg=0.18, u_spk=1, gps_on=1, f_loc=1
# ------------------------------------------------------------------------------
SCENARIO_D = create_cyclic_scenario(
    name="ScenarioD",
    description="导航场景（纯户外，高亮度）",
    #        (结束时间, 亮度,  计算, 网络, GPS, 定位, 后台)
    phases=[
        (3600,   0.7, 0.50, 0.30,   1, 1.0, 0.18),  # 户外导航 (700 nits)
    ],
    sky=0.8,  # 户外天空可见度高
    network_mode=NetworkMode.WIFI,
    cyclic=True,
    u_spk=1.0  # 语音导航开启扬声器
)

# ------------------------------------------------------------------------------
# 场景 E: 低温使用（0°C，社交+视频循环）
# 特点：低温环境，需配合 T_amb=273.15K 使用
# 
# 低温影响建模（已在 battery_model.py 中实现）：
# 1. 内阻增大：Arrhenius 温度依赖，R(T) = R0_base * exp(beta_R * (1/T - 1/T_ref))
#    - 0°C 时内阻约为 25°C 时的 1.5~2 倍
# 2. 容量降低：Q(T) = Q_nom * (1 - a_Q * (T - T_ref)²)
#    - 0°C 时可用容量约为 25°C 时的 85~90%
# 
# 参数来源：用户校准表 E_low_temp（恢复循环结构）
# 注意：T_amb 在 SimConfig 中设置 T_amb=273.15K
# ------------------------------------------------------------------------------
SCENARIO_E = create_cyclic_scenario(
    name="ScenarioE",
    description="低温使用（0°C，社交+视频循环）- 需设T_amb=273.15",
    #        (结束时间, 亮度,  计算, 网络, GPS, 定位, 后台)
    phases=[
        (1800,   0.2, 0.30, 0.20,   0,   0, 0.12),  # 社交 30min (200 nits)
        (3600,   0.2, 0.70, 0.40,   0,   0, 0.15),  # 视频 30min (200 nits)
    ],
    sky=0.05,
    network_mode=NetworkMode.WIFI,
    cyclic=True,
    u_spk=1.0  # 视频阶段外放
)


# ============================================================================
# Benchmark 场景（测评口径校准：200 nits）
# ============================================================================
# 目标锚点（Pixel 9 Pro XL, Tom's Guide 测试）:
#   - video_streaming TTE ≈ 9h24m
#   - 3D_gaming TTE ≈ 10h04m
# ============================================================================

def create_video_benchmark_200nits() -> ScenarioConfig:
    """
    视频播放 Benchmark 场景 (200 nits)
    
    测评口径：
    - 屏幕亮度: 200 nits（标准测评亮度）
    - 网络: WiFi 流媒体
    - 扬声器: 开启
    - 目标 TTE: ≈ 9h24m (9.4h)
    
    校准参数 v2（提高功耗以匹配目标）:
    - d_comp: 0.70（视频解码 + 显示处理）
    - u_tx: 0.40（流媒体持续下载）
    - d_bg: 0.12
    """
    return ScenarioConfig(
        name="VideoBenchmark200nits",
        description="视频流媒体测评 (200 nits, WiFi)",
        brightness=lambda t: 0.0,  # 不使用，由 screen_nits 覆盖
        d_comp=lambda t: 0.70,
        u_tx=lambda t: 0.40,
        gps_on=lambda t: 0.0,
        f_loc=lambda t: 0.0,
        d_bg=lambda t: 0.12,
        sky=0.8,
        network_mode=NetworkMode.WIFI,
        u_spk=lambda t: 1.0,
        screen_nits=200.0,  # 测评标准亮度
        comp_mode=CompMode.VIDEO  # 使用视频 P_comp_hi
    )


def create_gaming_benchmark_200nits() -> ScenarioConfig:
    """
    游戏 Benchmark 场景 (200 nits)
    
    测评口径：
    - 屏幕亮度: 200 nits（标准测评亮度）
    - 网络: WiFi
    - 扬声器: 开启
    - 目标 TTE: ≈ 10h04m (10.07h)
    
    校准参数 v4（已校准）:
    - d_comp: 0.33（中等 GPU 负载）
    - u_tx: 0.10（在线同步）
    - d_bg: 0.10
    
    注：Benchmark 游戏与实际重度游戏功耗有差异
    """
    return ScenarioConfig(
        name="GamingBenchmark200nits",
        description="游戏测评 (200 nits, WiFi)",
        brightness=lambda t: 0.0,  # 不使用，由 screen_nits 覆盖
        d_comp=lambda t: 0.33,
        u_tx=lambda t: 0.10,
        gps_on=lambda t: 0.0,
        f_loc=lambda t: 0.0,
        d_bg=lambda t: 0.10,
        sky=0.8,
        network_mode=NetworkMode.WIFI,
        u_spk=lambda t: 1.0,
        screen_nits=200.0,  # 测评标准亮度
        comp_mode=CompMode.GAME  # 使用游戏 P_comp_hi
    )


# ============================================================================
# Stress 场景（原有场景，用于压力测试）
# ============================================================================

def create_video_stress() -> ScenarioConfig:
    """
    视频播放 Stress 场景（高亮度压力测试）
    
    原 video 场景，用于压力测试：
    - brightness = 0.55（约 550 nits）
    - d_comp = 0.30 + 波动
    """
    def brightness(t: float) -> float:
        return 0.55
    
    def d_comp(t: float) -> float:
        return 0.30 + 0.03 * np.sin(2 * np.pi * t / 60)
    
    return ScenarioConfig(
        name="VideoStress",
        description="视频压力测试 (55% 亮度)",
        brightness=brightness,
        d_comp=d_comp,
        u_tx=lambda t: 0.0,
        gps_on=lambda t: 0.0,
        f_loc=lambda t: 0.0,
        d_bg=lambda t: 0.06,
        sky=0.8,
        network_mode=NetworkMode.WIFI,
        u_spk=lambda t: 1.0,
        comp_mode=CompMode.VIDEO
    )


def create_gaming_stress() -> ScenarioConfig:
    """
    游戏 Stress 场景（满载压力测试）
    
    原 gaming 场景，用于压力测试：
    - brightness = 1.0（100% 亮度）
    - d_comp = 0.82~0.90（GPU 满载）
    """
    def brightness(t: float) -> float:
        return 1.0
    
    def d_comp(t: float) -> float:
        period = 120
        phase = (t % period) / period
        if phase < 0.08:
            return 0.45
        return 0.82 + 0.08 * np.sin(2 * np.pi * t / 20)
    
    def u_tx(t: float) -> float:
        period = 0.4
        phase = (t % period) / period
        return 0.55 if phase < 0.35 else 0.15
    
    return ScenarioConfig(
        name="GamingStress",
        description="游戏压力测试 (100% 亮度, GPU 满载)",
        brightness=brightness,
        d_comp=d_comp,
        u_tx=u_tx,
        gps_on=lambda t: 0.0,
        f_loc=lambda t: 0.0,
        d_bg=lambda t: 0.04,
        sky=0.8,
        network_mode=NetworkMode.WIFI,
        u_spk=lambda t: 1.0,
        comp_mode=CompMode.GAME
    )


# ============================================================================
# 场景工厂（注册所有场景）
# ============================================================================

# 场景工厂
SCENARIOS = {
    # Benchmark 场景（测评口径）
    "video_benchmark_200nits": create_video_benchmark_200nits,
    "video_benchmark": create_video_benchmark_200nits,
    "gaming_benchmark_200nits": create_gaming_benchmark_200nits,
    "gaming_benchmark": create_gaming_benchmark_200nits,
    # Stress 场景（压力测试）
    "video_stress": create_video_stress,
    "gaming_stress": create_gaming_stress,
    # 内置场景（保留原有接口，指向 stress 版本）
    "standby": create_standby_scenario,
    "video": create_video_scenario,  # 原有版本
    "navigation": create_navigation_scenario,
    "gaming": create_gaming_scenario,  # 原有版本
    # 用户自定义场景（表格式）
    "scenario_a": lambda: SCENARIO_A,
    "a": lambda: SCENARIO_A,
    "scenario_b": lambda: SCENARIO_B,
    "b": lambda: SCENARIO_B,
    "scenario_c": lambda: SCENARIO_C,
    "c": lambda: SCENARIO_C,
    "scenario_d": lambda: SCENARIO_D,
    "d": lambda: SCENARIO_D,
    "scenario_e": lambda: SCENARIO_E,
    "e": lambda: SCENARIO_E,
}


def get_scenario(name: str) -> ScenarioConfig:
    """根据名称获取场景配置"""
    name_lower = name.lower()
    if name_lower not in SCENARIOS:
        available = list(SCENARIOS.keys())
        raise ValueError(f"未知场景: {name}. 可用场景: {available}")
    return SCENARIOS[name_lower]()


def list_scenarios() -> list:
    """列出所有可用场景"""
    return list(SCENARIOS.keys())


if __name__ == "__main__":
    from load_model import LoadParams, LoadModel
    
    print("可用场景:")
    print("-" * 60)
    
    for name in list_scenarios():
        scenario = get_scenario(name)
        print(f"\n{scenario.name}: {scenario.description}")
        
        # 测试功率曲线
        params = LoadParams()
        inputs = scenario.to_load_inputs()
        model = LoadModel(params, inputs)
        
        # 采样几个时间点
        for t in [0, 60, 300, 900]:
            P_avg, P_peak, _ = model(t, 0.3, 0.2)
            print(f"  t={t:4d}s: P_avg={P_avg:.2f}W, P_peak={P_peak:.2f}W")
