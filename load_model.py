"""
负载模型模块 v2.1

实现三层架构的上层：
- 占空比驱动的功率模型
- 网络 tail energy 状态机
- GPS acquisition 状态机 + 机制耦合
- P_avg 与 P_peak 双输出
"""

from dataclasses import dataclass, field, asdict
from typing import Callable, Dict, Any, Tuple, Optional, List
from enum import Enum
import numpy as np
import json


class NetworkMode(Enum):
    """网络模式"""
    WIFI = "WiFi"
    LTE_4G = "4G"
    NR_5G = "5G"


@dataclass
class LoadParams:
    """
    负载模型参数 v2.1（锚定 Google Pixel 9 Pro XL 实测数据）
    
    数据来源：
    - 极客湾 Geekerwan 游戏/跑分实测 (2024)
    - NotebookCheck 续航测试
    - PCMag 5G 能耗测试
    
    设备规格：
    - SoC: Google Tensor G4
    - 屏幕: 6.8" Super Actua OLED, 2992×1344, LTPO 1-120Hz
    - 电池: 5060 mAh / 19.48 Wh
    - Modem: Exynos 5400
    """
    
    # 基础静态功率（息屏待机含后台心跳）
    P0: float = 0.12  # [W] 息屏综合待机功耗
    
    # 屏幕参数（Super Actua OLED，LTPO）
    # 实测：手动最高亮度(1000nits)≈3.8W，日常500nits≈1.6W
    P_scr_0: float = 0.0   # [W] OLED 纯黑功耗≈0
    k_scr: float = 3.8     # [W] 100%亮度(非HBM)功耗
    
    # nits 口径亮度映射参数（Pixel 9 Pro XL）
    # 使用手动最高亮度（非 HDR）作为参考，这样测评 200 nits 更合理
    nits_ref_peak: float = 1000.0  # [nits] 手动最高亮度参考（非 HBM/HDR）
    
    # 计算参数（Tensor G4 CPU+GPU）
    # 实测：深度睡眠≈0.05W，日常滑动≈0.8W，原神稳态≈4.5W
    # P_comp = P_comp_lo + d_comp * (P_comp_hi - P_comp_lo)
    # d_comp=0: 深度睡眠, d_comp=0.2: 轻负载滑动, d_comp=1: 满载游戏
    P_comp_lo: float = 0.05  # [W] CPU 深度睡眠（息屏待机）
    P_comp_hi: float = 4.5   # [W] 持续高负载（游戏稳态，默认）
    
    # 分场景计算上限（Benchmark 口径校准）
    # video：硬件解码为主，CPU/GPU 负载较低
    # game：GPU 满载渲染 + CPU 逻辑计算
    P_comp_hi_video: float = 2.0   # [W] 视频场景上限（硬件解码）
    P_comp_hi_game: float = 4.5    # [W] 游戏场景上限（GPU 满载）
    
    # GPS→CPU 耦合系数
    k_gps_cpu: float = 0.08  # GPS 导致 CPU 占空比增加
    
    # 网络参数（Exynos 5400 Modem）
    tau_tail: float = 1.5  # [s] 5G RRC 释放时间
    
    # 网络功率（按模式，Pixel 9 Pro XL 实测）
    # WiFi 6E/7
    P_net_idle_wifi: float = 0.05  # [W] WiFi 待机
    P_net_hi_wifi: float = 0.9     # [W] WiFi 满速下载
    # 4G LTE（估算，介于 WiFi 和 5G 之间）
    P_net_idle_4g: float = 0.12    # [W] 4G 驻网待机
    P_net_hi_4g: float = 1.8       # [W] 4G 下载
    # 5G Sub-6（Exynos 5400 比旧款省 20-30%）
    P_net_idle_5g: float = 0.18    # [W] 5G 驻网待机
    P_net_hi_5g: float = 2.6       # [W] 5G Sub-6 下载
    
    # GPS→网络耦合系数（A-GNSS）
    k_assist: float = 0.15
    
    # GPS 参数
    tau_fix: float = 25.0    # [s] GPS 定位时间常数
    lambda_0: float = 0.08   # [1/s] 基础启动率
    lambda_int: float = 0.04 # 网络辅助加速
    lambda_env: float = 0.015  # 环境因素（遮挡）
    
    P_acq: float = 0.35      # [W] GPS acquisition 功率
    P_trk_base: float = 0.02 # [W] GPS tracking 基础功率
    P_trk_1Hz: float = 0.12  # [W] GPS tracking @1Hz 功率
    f_ref: float = 1.0       # [Hz] GPS 参考频率
    
    # 后台参数
    P_bg_lo: float = 0.08    # [W] 后台低功耗态
    P_bg_hi: float = 0.30    # [W] 后台高功耗态
    
    # 扬声器参数（Speaker Power Module）
    # 工程简化假设：75 dB SPL @ 15 cm 近场口径 -> 固定功率
    # 把功放+音频链路固定开销吸收到固定功率，避免引入不可辨识参数
    P_spk_75db_15cm: float = 0.06  # [W] 外放功率 @ 75dB/15cm
    
    def get_network_params(self, mode: NetworkMode) -> Tuple[float, float]:
        """获取网络模式对应的功率参数 (P_idle, P_hi)"""
        if mode == NetworkMode.WIFI:
            return self.P_net_idle_wifi, self.P_net_hi_wifi
        elif mode == NetworkMode.LTE_4G:
            return self.P_net_idle_4g, self.P_net_hi_4g
        elif mode == NetworkMode.NR_5G:
            return self.P_net_idle_5g, self.P_net_hi_5g
        return self.P_net_idle_wifi, self.P_net_hi_wifi
    
    @classmethod
    def from_json(cls, filepath: str) -> "LoadParams":
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class CompMode:
    """计算模式枚举（用于选择 P_comp_hi 上限）"""
    DEFAULT = "default"  # 使用 P_comp_hi
    VIDEO = "video"      # 使用 P_comp_hi_video
    GAME = "game"        # 使用 P_comp_hi_game


@dataclass
class LoadInputs:
    """
    负载输入函数集合
    
    场景通过这些函数定义时变行为
    """
    
    # 屏幕亮度 b(t) ∈ [0, 1]（传统接口）
    brightness: Callable[[float], float] = field(default_factory=lambda: lambda t: 0.5)
    
    # 屏幕亮度 nits 口径（可选，优先于 brightness）
    # 若设置，则 brightness = clamp(screen_nits / nits_ref_peak, 0, 1)
    screen_nits: Optional[float] = None
    
    # 计算模式：选择 P_comp_hi 上限
    comp_mode: str = CompMode.DEFAULT
    
    # 计算占空比 d_comp(t) ∈ [0, 1]
    d_comp: Callable[[float], float] = field(default_factory=lambda: lambda t: 0.2)
    
    # 网络活跃占空比 u_tx(t) ∈ [0, 1]
    u_tx: Callable[[float], float] = field(default_factory=lambda: lambda t: 0.0)
    
    # GPS 开关 g(t) ∈ {0, 1}
    gps_on: Callable[[float], float] = field(default_factory=lambda: lambda t: 0.0)
    
    # GPS 定位频率 f_loc(t) (Hz)
    f_loc: Callable[[float], float] = field(default_factory=lambda: lambda t: 0.0)
    
    # 天空可见度 sky ∈ [0, 1]（场景常数）
    sky: float = 0.8
    
    # 后台占空比 d_bg(t) ∈ [0, 1]
    d_bg: Callable[[float], float] = field(default_factory=lambda: lambda t: 0.1)
    
    # 网络模式（4G 为最常用移动网络）
    network_mode: NetworkMode = NetworkMode.LTE_4G
    
    # 扬声器开关 u_spk(t) ∈ {0, 1}
    # 默认开启，standby/social 场景关闭
    u_spk: Callable[[float], float] = field(default_factory=lambda: lambda t: 1.0)


@dataclass
class PowerBreakdown:
    """功率分解结果"""
    P0: float = 0.0
    P_scr: float = 0.0
    P_comp: float = 0.0
    P_net: float = 0.0
    P_gps: float = 0.0
    P_bg: float = 0.0
    P_spk: float = 0.0      # 扬声器功率
    P_avg: float = 0.0
    P_peak: float = 0.0
    
    # 中间变量（用于调试/分析）
    d_comp_eff: float = 0.0
    u_tx_eff: float = 0.0
    d_gps: float = 0.0
    lambda_start: float = 0.0
    u_spk: float = 0.0      # 扬声器开关状态
    
    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


class LoadModel:
    """
    综合负载模型 v2.1
    
    P_avg = P0 + P_scr + P_comp + P_net + P_gps + P_bg
    P_peak = P0 + P_scr + P_comp_hi + P_net_peak + P_gps_peak + P_bg_hi
    """
    
    def __init__(self, params: LoadParams, inputs: LoadInputs):
        self.params = params
        self.inputs = inputs
        self._P_idle, self._P_hi = params.get_network_params(inputs.network_mode)
        
        # 根据 comp_mode 选择 P_comp_hi 上限
        if inputs.comp_mode == CompMode.VIDEO:
            self._P_comp_hi = params.P_comp_hi_video
        elif inputs.comp_mode == CompMode.GAME:
            self._P_comp_hi = params.P_comp_hi_game
        else:
            self._P_comp_hi = params.P_comp_hi  # 默认
        
        # 预计算常量（性能优化）
        self._P_comp_range = self._P_comp_hi - params.P_comp_lo
        self._P_net_range = self._P_hi - self._P_idle
        self._P_bg_range = params.P_bg_hi - params.P_bg_lo
        self._P_trk_range = params.P_trk_1Hz - params.P_trk_base
        self._P_acq_trk_diff = params.P_acq - params.P_trk_base
        self._inv_f_ref = 1.0 / params.f_ref
        
        # 处理 screen_nits → brightness 映射
        if inputs.screen_nits is not None:
            # nits 口径优先
            nits = inputs.screen_nits
            self._brightness_from_nits = np.clip(nits / params.nits_ref_peak, 0.0, 1.0)
            self._use_nits = True
        else:
            self._brightness_from_nits = 0.0
            self._use_nits = False
    
    def get_brightness(self, t: float) -> float:
        """获取亮度（支持 nits 口径向后兼容）"""
        if self._use_nits:
            return self._brightness_from_nits
        return np.clip(self.inputs.brightness(t), 0.0, 1.0)
    
    def compute_d_comp_eff(self, t: float) -> float:
        """
        计算有效计算占空比（含 GPS→CPU 耦合）
        
        d_comp_eff = clip(d_comp + k_gps_cpu * g * f_loc, 0, 1)
        """
        d_comp = self.inputs.d_comp(t)
        g = self.inputs.gps_on(t)
        f_loc = self.inputs.f_loc(t)
        
        d_eff = d_comp + self.params.k_gps_cpu * g * f_loc
        return np.clip(d_eff, 0.0, 1.0)
    
    def compute_u_tx_eff(self, t: float, w: float) -> float:
        """
        计算有效网络占空比（含 GPS→网络耦合）
        
        u_tx_eff = clip(u_tx + k_assist * w, 0, 1)
        """
        u_tx = self.inputs.u_tx(t)
        u_eff = u_tx + self.params.k_assist * w
        return np.clip(u_eff, 0.0, 1.0)
    
    def compute_lambda_start(self, t: float, x: float) -> float:
        """
        计算 GPS 启动率（含网络→GPS 耦合）
        
        λ_start = λ_0 * g + λ_int * x + λ_env * (1 - sky)
        """
        g = self.inputs.gps_on(t)
        sky = self.inputs.sky
        
        return (self.params.lambda_0 * g + 
                self.params.lambda_int * x + 
                self.params.lambda_env * (1.0 - sky))
    
    def compute_d_gps(self, t: float) -> float:
        """
        计算 GPS 占空比 - 优化版
        
        d_gps = clip(f_loc / f_ref, 0, 1)
        """
        f_loc = self.inputs.f_loc(t)
        return np.clip(f_loc * self._inv_f_ref, 0.0, 1.0)
    
    def compute_P_scr(self, t: float) -> float:
        """屏幕功率（支持 nits 口径）"""
        b = self.get_brightness(t)
        return self.params.P_scr_0 + self.params.k_scr * b
    
    def compute_P_comp(self, t: float, d_comp_eff: Optional[float] = None) -> float:
        """
        计算功率（占空比模型）- 优化版
        
        P_comp = P_lo + d_eff * (P_hi - P_lo)
        """
        if d_comp_eff is None:
            d_comp_eff = self.compute_d_comp_eff(t)
        
        return self.params.P_comp_lo + d_comp_eff * self._P_comp_range
    
    def compute_P_net(self, x: float) -> float:
        """
        网络功率（含 tail 状态）- 优化版
        
        P_net = P_idle + (P_hi - P_idle) * x
        """
        return self._P_idle + self._P_net_range * x
    
    def compute_P_gps(self, t: float, w: float) -> float:
        """
        GPS 功率 - 优化版
        
        P_gps = g * [P_trk(d_gps) + (P_acq - P_trk) * w]
        """
        g = self.inputs.gps_on(t)
        if g <= 0:
            return 0.0
        
        d_gps = self.compute_d_gps(t)
        P_trk = self.params.P_trk_base + self._P_trk_range * d_gps
        
        return g * (P_trk + (self.params.P_acq - P_trk) * w)
    
    def compute_P_bg(self, t: float) -> float:
        """后台功率（占空比模型）- 优化版"""
        d_bg = np.clip(self.inputs.d_bg(t), 0.0, 1.0)
        return self.params.P_bg_lo + d_bg * self._P_bg_range
    
    def compute_P_spk(self, t: float) -> Tuple[float, float]:
        """
        扬声器功率模块
        
        工程简化假设：
        - 声学口径：75 dB SPL @ 15 cm 近场
        - 固定功率：P_spk_75db_15cm = 0.06 W
        - 把功放+音频链路固定开销吸收到固定功率
        
        返回:
            (P_spk, u_spk): 扬声器功率和开关状态
        """
        u_spk = np.clip(self.inputs.u_spk(t), 0.0, 1.0)
        P_spk = u_spk * self.params.P_spk_75db_15cm
        return P_spk, u_spk
    
    def compute_power_breakdown(self, t: float, x: float, w: float) -> PowerBreakdown:
        """
        计算功率分解（P_avg 和 P_peak）
        """
        # 中间变量
        d_comp_eff = self.compute_d_comp_eff(t)
        u_tx_eff = self.compute_u_tx_eff(t, w)
        d_gps = self.compute_d_gps(t)
        lambda_start = self.compute_lambda_start(t, x)
        
        # 分项功率（平均）
        P0 = self.params.P0
        P_scr = self.compute_P_scr(t)
        P_comp = self.compute_P_comp(t, d_comp_eff)
        P_net = self.compute_P_net(x)
        P_gps = self.compute_P_gps(t, w)
        P_bg = self.compute_P_bg(t)
        P_spk, u_spk = self.compute_P_spk(t)
        
        P_avg = P0 + P_scr + P_comp + P_net + P_gps + P_bg + P_spk
        
        # 峰值功率（占空比取高态，使用分场景 P_comp_hi）
        P_comp_peak = self._P_comp_hi  # d=1, 使用分场景上限
        P_net_peak = self._P_hi  # x=1
        g = self.inputs.gps_on(t)
        P_gps_peak = g * self.params.P_acq  # w=1
        P_bg_peak = self.params.P_bg_hi  # d_bg=1
        # P_spk 在峰值时也加入（若外放开启）
        P_spk_peak = u_spk * self.params.P_spk_75db_15cm
        
        P_peak = P0 + P_scr + P_comp_peak + P_net_peak + P_gps_peak + P_bg_peak + P_spk_peak
        
        return PowerBreakdown(
            P0=P0,
            P_scr=P_scr,
            P_comp=P_comp,
            P_net=P_net,
            P_gps=P_gps,
            P_bg=P_bg,
            P_spk=P_spk,
            P_avg=P_avg,
            P_peak=P_peak,
            d_comp_eff=d_comp_eff,
            u_tx_eff=u_tx_eff,
            d_gps=d_gps,
            lambda_start=lambda_start,
            u_spk=u_spk
        )
    
    def __call__(self, t: float, x: float, w: float) -> Tuple[float, float, PowerBreakdown]:
        """
        计算功率
        
        Returns:
            (P_avg, P_peak, breakdown)
        """
        breakdown = self.compute_power_breakdown(t, x, w)
        return breakdown.P_avg, breakdown.P_peak, breakdown
    
    def compute_power_fast(self, t: float, x: float, w: float) -> Tuple[float, float, float, float]:
        """
        快速功率计算（仅返回数值，避免对象创建）
        
        Returns:
            (P_avg, P_peak, u_tx_eff, lambda_start)
        """
        # 内联所有计算以最大化性能
        params = self.params
        inputs = self.inputs
        
        # 获取输入值（一次性调用所有 lambda）
        if self._use_nits:
            b = self._brightness_from_nits
        else:
            b = inputs.brightness(t)
        d_comp = inputs.d_comp(t)
        u_tx = inputs.u_tx(t)
        g = inputs.gps_on(t)
        f_loc = inputs.f_loc(t)
        d_bg = inputs.d_bg(t)
        sky = inputs.sky
        
        # 裁剪
        if b < 0.0: b = 0.0
        elif b > 1.0: b = 1.0
        if d_comp < 0.0: d_comp = 0.0
        elif d_comp > 1.0: d_comp = 1.0
        if u_tx < 0.0: u_tx = 0.0
        elif u_tx > 1.0: u_tx = 1.0
        if d_bg < 0.0: d_bg = 0.0
        elif d_bg > 1.0: d_bg = 1.0
        
        # GPS→CPU 耦合
        d_comp_eff = d_comp + params.k_gps_cpu * g * f_loc
        if d_comp_eff > 1.0: d_comp_eff = 1.0
        
        # GPS→网络耦合
        u_tx_eff = u_tx + params.k_assist * w
        if u_tx_eff > 1.0: u_tx_eff = 1.0
        
        # 网络→GPS 耦合
        lambda_start = params.lambda_0 * g + params.lambda_int * x + params.lambda_env * (1.0 - sky)
        
        # GPS 占空比
        d_gps = f_loc * self._inv_f_ref
        if d_gps > 1.0: d_gps = 1.0
        
        # 分项功率（平均）
        P0 = params.P0
        P_scr = params.P_scr_0 + params.k_scr * b
        P_comp = params.P_comp_lo + d_comp_eff * self._P_comp_range
        P_net = self._P_idle + self._P_net_range * x
        
        # GPS 功率
        if g > 0:
            P_trk = params.P_trk_base + self._P_trk_range * d_gps
            P_gps = g * (P_trk + (params.P_acq - P_trk) * w)
        else:
            P_gps = 0.0
        
        P_bg = params.P_bg_lo + d_bg * self._P_bg_range
        
        P_avg = P0 + P_scr + P_comp + P_net + P_gps + P_bg
        
        # 峰值功率
        P_peak = (P0 + P_scr + params.P_comp_hi + self._P_hi + 
                  g * params.P_acq + params.P_bg_hi)
        
        return P_avg, P_peak, u_tx_eff, lambda_start
    
    def get_tau_tail(self) -> float:
        return self.params.tau_tail
    
    def get_tau_fix(self) -> float:
        return self.params.tau_fix
    
    def get_network_idle_power(self) -> float:
        return self._P_idle
    
    def get_network_hi_power(self) -> float:
        return self._P_hi


if __name__ == "__main__":
    # 测试
    params = LoadParams()
    inputs = LoadInputs(
        brightness=lambda t: 0.8,
        d_comp=lambda t: 0.6,
        u_tx=lambda t: 0.3,
        gps_on=lambda t: 1.0,
        f_loc=lambda t: 1.0,
        sky=0.6,
        d_bg=lambda t: 0.15
    )
    
    model = LoadModel(params, inputs)
    
    # 测试功率计算
    P_avg, P_peak, breakdown = model(0, 0.4, 0.3)
    
    print("功率分解:")
    print(f"  P0:     {breakdown.P0:.3f} W")
    print(f"  P_scr:  {breakdown.P_scr:.3f} W")
    print(f"  P_comp: {breakdown.P_comp:.3f} W")
    print(f"  P_net:  {breakdown.P_net:.3f} W")
    print(f"  P_gps:  {breakdown.P_gps:.3f} W")
    print(f"  P_bg:   {breakdown.P_bg:.3f} W")
    print(f"\n  P_avg:  {P_avg:.2f} W")
    print(f"  P_peak: {P_peak:.2f} W")
    print(f"\n  d_comp_eff: {breakdown.d_comp_eff:.3f}")
    print(f"  u_tx_eff:   {breakdown.u_tx_eff:.3f}")
    print(f"  λ_start:    {breakdown.lambda_start:.4f}")
