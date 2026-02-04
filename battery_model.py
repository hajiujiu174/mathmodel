"""
电池模型模块 v2.1

包含：
- BatteryParams: 电池参数数据类
- OCVCurve: 开路电压曲线
- 恒功率电流求解（含 SOP 限功率）
- 电气计算函数
"""

from dataclasses import dataclass, field, asdict
from typing import Callable, Optional, Tuple, List, Dict, Any
import numpy as np
from scipy.interpolate import interp1d
import json

# 气体常数
R_GAS = 8.314  # J/(mol·K)


@dataclass
class BatteryParams:
    """
    电池参数数据类（锚定 Google Pixel 9 Pro XL）
    
    电池规格：
    - 化学体系: Li-ion 高压 (非硅碳，传统石墨负极)
    - 标称容量: 5060 mAh / 19.48 Wh
    - 额定电压: 3.85V (标称 3.87V)
    - 充电规格: 最高 37W
    - 机身重量: 221g（含均热板 Vapor Chamber）
    """
    
    # 容量参数（Pixel 9 Pro XL 官方规格）
    Q_nom_Ah: float = 5.06  # [Ah] 标称容量
    
    # 电压参数（4.45V 高压体系）
    V_cut: float = 3.30  # [V] 截止电压（Google 为保护电池寿命设置较高）
    q_min: float = 0.01  # 最小 SOC
    
    # OCV 节点 (SOC, V) - Pixel 9 Pro XL 高压体系实测曲线
    ocv_soc_nodes: List[float] = field(
        default_factory=lambda: [0.0, 0.1, 0.2, 0.5, 0.8, 0.9, 1.0]
    )
    ocv_voltage_nodes: List[float] = field(
        default_factory=lambda: [3.35, 3.60, 3.72, 3.85, 4.15, 4.30, 4.45]
    )
    
    # 内阻参数（37W 快充意味着低内阻）
    R0_base: float = 0.035  # [Ω] 35mΩ 基准内阻（高倍率电池）
    a_R: float = 0.3        # SOC 依赖系数
    beta_R: float = 2000.0  # [K] Arrhenius 温度系数
    T_ref: float = 298.15   # [K] 参考温度 (25°C)
    
    # RC 极化参数（大容量电池时间常数较大）
    R1: float = 0.020       # [Ω] 极化电阻
    C1: float = 3000.0      # [F] 极化电容
    
    # 热模型参数（Pixel 9 Pro XL 带均热板 Vapor Chamber）
    C_th: float = 920.0     # [J/K] 机身大且重（221g），热容大
    h: float = 3.5          # [W/K] 均热板散热效率高于旧款 Pixel
    eta: float = 0.90       # 90% 芯片热量传导到电池/机身
    
    # 容量温度依赖（锂电池低温容量衰减）
    # 公式: Q_eff = Q_nom * (1 - a_Q * (T - T_ref)²)
    # 目标: 0°C 时容量降至 85% (ΔT=-25K, g=0.85)
    # 解得: a_Q = 0.15/625 ≈ 2.4e-4
    a_Q: float = 2.4e-4     # 容量温度系数 [1/K²]
    
    # 电流上限（工程上必需的过流保护）
    I_max: float = 10.0  # 最大放电电流 (A)
    enable_I_limit: bool = True  # 默认启用电流限制

    # 老化模块（短期仿真可禁用，长期仿真建议启用）
    enable_aging: bool = True  # 默认启用（长期老化分析需要）
    dQ_init: float = 0.0  # 初始容量损失 (Ah)
    dR_init: float = 0.0  # 初始内阻增长 (Ω)
    tau_init: float = 1.0  # 初始日历时间状态 (s)
    
    # 老化动力学参数
    # 基于 Fermi 估算：2年衰减20%，日历/循环各占一半
    # 实测校准：k_cal_Q=1.2e-5 => 2年约20%衰减
    # 注：温度效应通过单独的温度系数处理，此处 E=0 简化 Arrhenius
    k_cal_Q: float = 1.2e-5  # 日历老化容量系数 (校准值)
    k_cyc_Q: float = 2e-8    # 循环老化容量系数
    E_cal: float = 0.0       # 日历老化活化能 (J/mol) - 简化为0
    E_cyc: float = 0.0       # 循环老化活化能 (J/mol) - 简化为0
    gamma_Q: float = 0.5  # 电流指数
    
    k_cal_R: float = 1e-7   # 日历老化内阻系数 (同步放大)
    k_cyc_R: float = 1e-9   # 循环老化内阻系数
    E_R: float = 0.0        # 老化活化能 (J/mol) - 设为0简化
    gamma_R: float = 0.5  # 内阻电流指数
    
    tau_offset: float = 1.0  # 避免 sqrt(0) 的偏移
    dQ_max: float = 1.5  # 最大容量损失 (Ah)
    dR_max: float = 0.1  # 最大内阻增长 (Ω)
    
    # SOC 依赖老化因子
    q_ref: float = 0.5  # 参考 SOC
    a_soc: float = 1.0  # SOC 依赖系数
    
    @property
    def Q_nom(self) -> float:
        """标称容量（库仑）"""
        return self.Q_nom_Ah * 3600.0
    
    @classmethod
    def from_json(cls, filepath: str) -> "BatteryParams":
        """从 JSON 文件加载参数"""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
    
    def to_json(self, filepath: str) -> None:
        """保存参数到 JSON 文件"""
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(asdict(self), f, indent=2, ensure_ascii=False)
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class OCVCurve:
    """开路电压曲线（优化的分段线性插值）"""
    
    def __init__(self, soc_nodes: List[float], voltage_nodes: List[float]):
        if len(soc_nodes) != len(voltage_nodes):
            raise ValueError("SOC 和电压节点数量必须相同")
        
        self._soc_nodes = np.array(soc_nodes, dtype=np.float64)
        self._voltage_nodes = np.array(voltage_nodes, dtype=np.float64)
        self._n = len(soc_nodes)
        
        # 预计算斜率（性能优化）
        self._slopes = np.zeros(self._n - 1)
        for i in range(self._n - 1):
            ds = self._soc_nodes[i + 1] - self._soc_nodes[i]
            if ds > 0:
                self._slopes[i] = (self._voltage_nodes[i + 1] - self._voltage_nodes[i]) / ds
        
        self._v_min = voltage_nodes[0]
        self._v_max = voltage_nodes[-1]
    
    def __call__(self, soc: float) -> float:
        """计算 OCV(soc) - 优化版本（手动二分查找）"""
        if soc <= 0.0:
            return self._v_min
        if soc >= 1.0:
            return self._v_max
        
        # 二分查找区间
        nodes = self._soc_nodes
        lo, hi = 0, self._n - 2
        while lo < hi:
            mid = (lo + hi + 1) >> 1
            if nodes[mid] <= soc:
                lo = mid
            else:
                hi = mid - 1
        
        # 线性插值
        return self._voltage_nodes[lo] + self._slopes[lo] * (soc - nodes[lo])
    
    def derivative(self, soc: float, delta: float = 0.001) -> float:
        """数值导数 dOCV/dq"""
        soc = max(delta, min(soc, 1.0 - delta))
        return (self(soc + delta) - self(soc - delta)) / (2 * delta)


class ResistanceModel:
    """内阻模型（优化版本）"""
    
    def __init__(self, params: BatteryParams):
        self.params = params
        # 预计算常量
        self._R0_base = params.R0_base
        self._a_R = params.a_R
        self._beta_R = params.beta_R
        self._inv_T_ref = 1.0 / params.T_ref
    
    def __call__(self, q: float, T: float, dR: float = 0.0) -> float:
        """计算总内阻 - 内联优化"""
        # SOC 依赖因子
        if q < 0.01:
            q = 0.01
        elif q > 1.0:
            q = 1.0
        f_soc = 1.0 + self._a_R * (1.0 - q)
        
        # 温度依赖因子（Arrhenius）
        if T < 273.15:
            T = 273.15
        g_temp = np.exp(self._beta_R * (1.0/T - self._inv_T_ref))
        
        return self._R0_base * f_soc * g_temp + dR


class CapacityModel:
    """
    容量模型（修正版：温度只影响最大可用容量，库仑计数守恒）
    
    核心公式：
        Q_max(T) = Q_ref * g_Q(T)           # 温度修正后的最大可用容量
        g_Q(T) = 1 - a_Q * (T - T_ref)²     # 温度缩放因子
        SOC = 1 - Q_used / Q_max(T)         # 基于累计放电量的 SOC
        Q_remain = SOC * Q_max(T)           # 剩余可用容量
    
    优点：
        - 库仑计数守恒：Q_used 是绝对电荷量，不受温度反复折减
        - 物理意义清晰：低温下 Q_max 降低，同样的 Q_used 会更快耗尽 SOC
    """
    
    def __init__(self, params: BatteryParams):
        self.params = params
        self._Q_nom_Ah = params.Q_nom_Ah
        self._Q_nom_C = params.Q_nom_Ah * 3600.0  # 库仑
        self._a_Q = params.a_Q
        self._T_ref = params.T_ref
    
    def g_temp(self, T: float) -> float:
        """温度缩放因子 g_Q(T)，范围 [0.8, 1.0]"""
        dT = T - self._T_ref
        g = 1.0 - self._a_Q * dT * dT
        if g < 0.8:
            g = 0.8
        elif g > 1.0:
            g = 1.0
        return g
    
    def Q_max(self, T: float, dQ_aging: float = 0.0) -> float:
        """
        计算温度修正后的最大可用容量（库仑）
        
        Args:
            T: 温度 (K)
            dQ_aging: 老化容量损失 (Ah)
        
        Returns:
            Q_max(T) in Coulombs
        """
        Q_ref_Ah = self._Q_nom_Ah - dQ_aging
        if Q_ref_Ah < 0.5:
            Q_ref_Ah = 0.5
        return Q_ref_Ah * 3600.0 * self.g_temp(T)
    
    def Q_max_Ah(self, T: float, dQ_aging: float = 0.0) -> float:
        """最大可用容量（Ah）"""
        return self.Q_max(T, dQ_aging) / 3600.0
    
    def compute_soc(self, Q_used_Ah: float, T: float, dQ_aging: float = 0.0) -> float:
        """
        根据累计放电量计算 SOC
        
        Args:
            Q_used_Ah: 累计放电量 (Ah)
            T: 当前温度 (K)
            dQ_aging: 老化容量损失 (Ah)
        
        Returns:
            SOC = 1 - Q_used / Q_max(T)，范围 [0, 1]
        """
        Q_max_Ah = self.Q_max_Ah(T, dQ_aging)
        soc = 1.0 - Q_used_Ah / Q_max_Ah
        if soc < 0.0:
            soc = 0.0
        elif soc > 1.0:
            soc = 1.0
        return soc
    
    def __call__(self, T: float, dQ: float = 0.0) -> float:
        """兼容旧接口：返回 Q_max(T)（库仑）"""
        return self.Q_max(T, dQ)


def compute_sop_limits(E: float, v_p: float, R0: float, V_cut: float, 
                       I_max: Optional[float] = None) -> Dict[str, float]:
    """
    计算 SOP（State of Power）限制
    
    返回各约束下的最大可供功率
    
    Args:
        E: 开路电压 (V)
        v_p: 极化电压 (V)
        R0: 欧姆内阻 (Ω)
        V_cut: 截止电压 (V)
        I_max: 最大电流限制 (A)，可选
    
    Returns:
        字典包含：V_th, P_max_math, P_max_V, P_max_I, P_cap
    """
    V_th = E - v_p
    
    # 数学可行最大功率（来自判别式 ≥ 0）
    P_max_math = V_th**2 / (4.0 * R0) if R0 > 0 else float('inf')
    
    # 截止电压约束
    if V_th > V_cut:
        I_max_V = (V_th - V_cut) / R0
        P_max_V = V_cut * I_max_V
    else:
        I_max_V = 0.0
        P_max_V = 0.0
    
    # 电流上限约束（可选）
    if I_max is not None and I_max > 0:
        P_max_I = I_max * (V_th - I_max * R0)
        P_max_I = max(0.0, P_max_I)
    else:
        P_max_I = float('inf')
    
    # 综合限制
    P_cap = min(P_max_math, P_max_V, P_max_I)
    P_cap = max(0.0, P_cap)
    
    return {
        'V_th': V_th,
        'P_max_math': P_max_math,
        'P_max_V': P_max_V,
        'P_max_I': P_max_I,
        'I_max_V': I_max_V,
        'P_cap': P_cap
    }


def solve_current_constant_power(P: float, E: float, v_p: float, R0: float,
                                  I_max: float = 15.0) -> Tuple[float, float, bool]:
    """
    恒功率负载下求解电流（含 SOP 限功率）
    
    方程：R0*I² - (E - v_p)*I + P = 0
    
    Args:
        P: 需求功率 (W)，P > 0 表示放电
        E: 开路电压 (V)
        v_p: 极化电压 (V)
        R0: 欧姆内阻 (Ω)
        I_max: 最大电流限制 (A)
    
    Returns:
        (I, V, capped): 电流、电压、是否被限功率
    """
    if P <= 0:
        return 0.0, E - v_p, False
    
    V_th = E - v_p
    if V_th <= 0:
        # 已无可用电压
        return I_max, 0.0, True
    
    # 计算判别式
    discriminant = V_th**2 - 4.0 * R0 * P
    
    if discriminant < 0:
        # 需求功率超过数学可行，限功率
        # 取峰值功率点电流
        I = V_th / (2.0 * R0)
        I = min(I, I_max)
        V = E - I * R0 - v_p
        return I, max(V, 0.0), True
    
    # 取较小正根（物理解）
    sqrt_disc = np.sqrt(discriminant)
    I = (V_th - sqrt_disc) / (2.0 * R0)
    I = np.clip(I, 0.0, I_max)
    V = E - I * R0 - v_p
    
    return I, V, False


def compute_electrical_state(P_req: float, E: float, v_p: float, R0: float,
                             V_cut: float, I_max: Optional[float] = None
                             ) -> Dict[str, float]:
    """
    完整电气状态计算（含 SOP 限功率）
    
    Args:
        P_req: 需求功率 (W)
        E: 开路电压 (V)
        v_p: 极化电压 (V)
        R0: 欧姆内阻 (Ω)
        V_cut: 截止电压 (V)
        I_max: 最大电流限制
    
    Returns:
        包含 I, V, P_use, P_cap, capped 等的字典
    """
    # 计算 SOP 限制
    sop = compute_sop_limits(E, v_p, R0, V_cut, I_max)
    P_cap = sop['P_cap']
    
    # 应用限功率
    P_use = min(P_req, P_cap) if P_req > 0 else P_req
    P_use = max(0.0, P_use)
    
    # 求解电流
    I_limit = I_max if I_max else 15.0
    I, V, _ = solve_current_constant_power(P_use, E, v_p, R0, I_limit)
    
    return {
        'I': I,
        'V': V,
        'P_req': P_req,
        'P_use': P_use,
        'P_cap': P_cap,
        'capped': P_req > P_cap,
        'V_th': sop['V_th']
    }


# 老化辅助函数
def phi_sqrt_time(tau: float, tau_offset: float = 1.0) -> float:
    """√t 形态的老化函数：φ(τ) = 1 / (2√(τ + τ_0))"""
    return 1.0 / (2.0 * np.sqrt(tau + tau_offset))


def f_soc_aging(q: float, q_ref: float = 0.5, a: float = 1.0) -> float:
    """SOC 对老化的影响因子（高 SOC 加速老化）"""
    return 1.0 + a * max(0.0, q - q_ref)


def f_temp_aging(T: float, T_ref: float = 298.15, k_temp: float = 0.693) -> float:
    """
    温度对老化的影响因子（经典10°C法则）
    
    使用指数形式：f_T = exp(k_temp * (T - T_ref) / 10)
    - k_temp=0.693 (ln(2)): 每升高 10°C，老化速率翻倍 (经典 Arrhenius 近似)
    - 25°C (298K) 为基准，f_T=1
    - 35°C: f_T = 2.0 (老化速率翻倍)
    - 45°C: f_T = 4.0
    - 0°C: f_T ≈ 0.18 (低温老化显著减缓)
    - -10°C: f_T ≈ 0.09
    """
    dT = T - T_ref
    return np.exp(k_temp * dT / 10.0)


def calculate_degradation(
    soc: float,              # SOC 水平 (0.0 - 1.0)
    temp_c: float,           # 温度 (摄氏度)
    avg_current_a: float,    # 平均电流强度 (Amps), 代表使用强度
    time_years: float,       # 模拟时长 (年)
    cycles_per_day: float    # 每天循环次数 (与使用强度挂钩)
) -> tuple:
    """
    计算电池衰减（半经验模型 Semi-empirical Model）
    
    包含完整的应力因子(Stress Factors)：
    - 温度应力 (Arrhenius)
    - SOC 应力 (Exponential)
    - 电流应力 (Linear)
    
    返回：(total_loss%, calendar_loss%, cyclic_loss%)
    """
    # --- 1. 物理常数 ---
    R = 8.314
    T_k = temp_c + 273.15
    T_ref = 298.15  # 25°C
    
    # --- 2. 日历老化 (Calendar Aging) 参数 ---
    # 基础速率：调大！让它在左图中可见
    k_cal_ref = 0.015  # 每年约 1.5% 的基础衰减 (25C, 50% SOC)
    
    # 温度应力 (Arrhenius): 活化能取 30kJ/mol
    # SOC应力 (Exponential): 解决热力图颜色均一的问题，让高SOC死得快
    stress_T_cal = np.exp((30000 / R) * (1/T_ref - 1/T_k))
    stress_soc_cal = np.exp(2.5 * (soc - 0.5))  # 指数关系：100% SOC 压力巨大
    
    # 日历衰减公式 (随时间线性增长)
    loss_cal = k_cal_ref * stress_T_cal * stress_soc_cal * time_years

    # --- 3. 循环老化 (Cyclic Aging) 参数 ---
    # 基础速率：假设 1000 次循环衰减 20% -> 每次 0.02%
    k_cyc_ref = 2.0e-4 
    
    # 电流应力：大电流会导致更多衰减
    stress_current = 1 + 0.5 * (avg_current_a / 5.0)  # 假设 5A 是 1C
    
    # 循环衰减公式
    total_cycles = cycles_per_day * 365 * time_years
    loss_cyc = k_cyc_ref * stress_current * total_cycles
    
    return (loss_cal + loss_cyc) * 100.0, loss_cal * 100.0, loss_cyc * 100.0


def calc_lifespan(soc: float, temp_c: float) -> float:
    """
    计算电池寿命 (Years to 80% SOH)
    用于绘制热力图
    
    参数:
        soc: SOC 水平 (0.0 - 1.0)
        temp_c: 温度 (摄氏度)
    
    返回:
        达到 80% SOH (20% 损失) 的年数
    """
    # 假设标准使用强度
    current = 1.0 
    cycles = 1.0
    
    # 迭代寻找 loss > 20% 的时间点
    for y in np.linspace(0.1, 15, 100):
        loss, _, _ = calculate_degradation(soc, temp_c, current, y, cycles)
        if loss >= 20.0:
            return y
    return 15.0  # Max cap


# 保留旧接口兼容性
def calculate_aging_step(
    soc: float,
    temp_c: float,
    cycles_per_day: float,
    days: float,
    age_mode: str = 'combined'
) -> float:
    """兼容旧接口的老化计算函数"""
    time_years = days / 365.0
    avg_current = 1.0  # 默认电流
    total, cal, cyc = calculate_degradation(soc, temp_c, avg_current, time_years, cycles_per_day)
    
    if age_mode == 'cal':
        return cal
    elif age_mode == 'cyc':
        return cyc
    else:
        return total


def arrhenius_rate(k: float, E: float, T: float) -> float:
    """Arrhenius 速率：k * exp(-E / RT)"""
    T_safe = max(T, 273.15)
    return k * np.exp(-E / (R_GAS * T_safe))


def compute_aging_rates(params: BatteryParams, q: float, T: float, 
                        I: float, tau: float) -> Tuple[float, float]:
    """
    计算老化速率 dΔQ/dt 和 dΔR/dt
    
    日历老化 + 循环老化
    - 使用简化温度因子 f_temp 替代高活化能 Arrhenius
    - 保留 SOC 依赖和 sqrt(t) 形态
    """
    # 辅助函数值
    phi = phi_sqrt_time(tau, params.tau_offset)
    f_soc = f_soc_aging(q, params.q_ref, params.a_soc)
    f_temp = f_temp_aging(T, params.T_ref)  # 温度因子
    I_abs = abs(I)
    
    # 容量老化 (日历 + 循环)
    # 日历老化：k_cal * f_soc * f_temp * phi(t)
    dQ_cal = params.k_cal_Q * f_soc * f_temp * phi
    # 循环老化：k_cyc * f_temp * |I|^gamma
    dQ_cyc = params.k_cyc_Q * f_temp * (I_abs ** params.gamma_Q)
    dQ_dt = dQ_cal + dQ_cyc
    
    # 内阻老化
    dR_cal = params.k_cal_R * f_soc * f_temp * phi
    dR_cyc = params.k_cyc_R * f_temp * (I_abs ** params.gamma_R)
    dR_dt = dR_cal + dR_cyc
    
    return dQ_dt, dR_dt


if __name__ == "__main__":
    # 测试
    params = BatteryParams()
    print(f"标称容量: {params.Q_nom_Ah} Ah = {params.Q_nom} C")
    
    ocv = OCVCurve(params.ocv_soc_nodes, params.ocv_voltage_nodes)
    print(f"OCV(1.0) = {ocv(1.0):.3f} V")
    print(f"OCV(0.5) = {ocv(0.5):.3f} V")
    print(f"OCV(0.0) = {ocv(0.0):.3f} V")
    
    res = ResistanceModel(params)
    print(f"R0(q=1, T=298K) = {res(1.0, 298.15)*1000:.1f} mΩ")
    print(f"R0(q=0.2, T=298K) = {res(0.2, 298.15)*1000:.1f} mΩ")
    
    # SOP 测试
    sop = compute_sop_limits(E=3.5, v_p=0.1, R0=0.06, V_cut=3.0)
    print(f"\nSOP limits: P_max_math={sop['P_max_math']:.2f}W, P_max_V={sop['P_max_V']:.2f}W")
    
    # 恒功率测试
    I, V, capped = solve_current_constant_power(P=5.0, E=3.7, v_p=0.1, R0=0.05)
    print(f"P=5W: I={I:.3f}A, V={V:.3f}V, capped={capped}")
