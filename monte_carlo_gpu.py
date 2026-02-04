"""
GPU 加速蒙特卡洛模拟 v2.1

使用 Numba CUDA 进行 GPU 并行计算
- 向量化欧拉法 ODE 求解器
- 批量并行仿真（1000+ 样本同时计算）
- 比 CPU 版本快 10-100 倍

依赖: numba, cupy (可选)
安装: pip install numba cupy-cuda12x  # 根据CUDA版本选择
"""

import numpy as np
import time
import os
from dataclasses import dataclass
from typing import Optional, Tuple
import warnings

# 尝试导入GPU库
try:
    from numba import cuda, float32, float64, int32
    import numba
    HAS_CUDA = cuda.is_available()
except ImportError:
    HAS_CUDA = False
    warnings.warn("Numba CUDA not available. Install with: pip install numba")

# =============================================================================
# 物理常量（编译时常量，避免GPU传参开销）
# =============================================================================
# 电池参数 (Pixel 9 Pro XL)
Q_NOM = 5.06          # Ah
V_NOM = 3.85          # V
V_CUT = 3.00          # V (与 simulate.py 一致)
R_INT_25C = 0.060     # Ohm @ 25°C
C_CELL = 45.0         # J/K
H_CONV = 0.012        # W/K

# 温度参数
T_REF = 298.15        # K (25°C)
A_R = 0.015           # 内阻温度系数
A_Q = 2.4e-4          # 容量温度系数

# 负载参数
P_BASE = 0.12         # W
K_SCR = 0.0038        # W/nit
# 5G 网络参数
P_5G_IDLE = 0.35      # W
P_5G_TX = 1.4         # W
# WiFi 网络参数 (场景B使用)
P_WIFI_IDLE = 0.05    # W
P_WIFI_TX = 0.9       # W
# 计算功率 (占空比模型: P = P_lo + d * (P_hi - P_lo))
P_COMP_LO = 0.05      # W 计算功率下限（与 load_model.py 一致）
P_COMP_VIDEO = 2.0    # W (VIDEO mode P_hi)
P_COMP_DEFAULT = 4.5  # W (DEFAULT/GAME mode P_hi)
P_GPS = 0.28          # W
P_SPK = 0.06          # W
# 后台功率 (占空比模型: P = P_lo + d * (P_hi - P_lo))
P_BG_LO = 0.08        # W 后台功率下限（与 load_model.py 一致）
P_BG_HI = 0.30        # W 后台功率上限（与 load_model.py 一致）

# OCV 多项式系数 (5阶)
OCV_COEFFS = np.array([3.30, 0.55, -0.25, 0.10, -0.02, 0.005], dtype=np.float64)


# =============================================================================
# GPU 内核函数
# =============================================================================
if HAS_CUDA:
    @cuda.jit(device=True)
    def ocv_poly(soc: float64) -> float64:
        """OCV 多项式计算 (设备函数)"""
        # V_oc(SOC) = sum(c_i * SOC^i)
        result = 3.30
        result += 0.55 * soc
        result += -0.25 * soc * soc
        result += 0.10 * soc * soc * soc
        result += -0.02 * soc * soc * soc * soc
        result += 0.005 * soc * soc * soc * soc * soc
        return result

    @cuda.jit(device=True)
    def compute_power(t: float64, brightness: float64, d_comp: float64,
                      u_tx: float64, d_bg: float64, u_gps: float64,
                      u_spk: float64, p_comp_hi: float64) -> float64:
        """计算瞬时功率 (设备函数) - 与 load_model.py 一致的占空比模型"""
        # 屏幕功率
        p_screen = K_SCR * brightness * 1000.0  # nits
        
        # 网络功率 (5G) - 注意: GPU内核暂不支持WiFi，需要扩展参数
        p_net = P_5G_IDLE + u_tx * (P_5G_TX - P_5G_IDLE)
        
        # 计算功率 (占空比模型: P = P_lo + d * (P_hi - P_lo))
        p_comp = P_COMP_LO + d_comp * (p_comp_hi - P_COMP_LO)
        
        # 背景功率 (占空比模型: P = P_lo + d * (P_hi - P_lo))
        p_bg = P_BG_LO + d_bg * (P_BG_HI - P_BG_LO)
        
        # GPS功率
        p_gps = u_gps * P_GPS
        
        # 扬声器功率
        p_spk = u_spk * P_SPK
        
        # 总功率
        return P_BASE + p_screen + p_net + p_comp + p_bg + p_gps + p_spk

    @cuda.jit(device=True)
    def g_R(T: float64) -> float64:
        """内阻温度修正因子"""
        dT = T - T_REF
        return 1.0 + A_R * dT + 0.0005 * dT * dT

    @cuda.jit(device=True)
    def g_Q(T: float64) -> float64:
        """容量温度修正因子"""
        dT = T - T_REF
        return 1.0 - A_Q * dT * dT

    @cuda.jit
    def simulate_battery_kernel(
        # 输入参数数组 (N_samples,)
        brightness_arr,      # 平均亮度 [0, 1]
        d_comp_arr,          # 计算占空比 [0, 1]
        u_tx_arr,            # 发射占空比 [0, 1]
        d_bg_arr,            # 后台占空比 [0, 1]
        session_rate_arr,    # 会话到达率 [1/s]
        session_duration_arr,# 平均会话时长 [s]
        T_amb_arr,           # 环境温度 [K]
        p_comp_hi_arr,       # 计算功率上限 [W]
        # 输出数组 (N_samples,)
        tte_out,             # 输出: TTE [hours]
        energy_out,          # 输出: 总能量消耗 [Wh]
        # 仿真参数
        dt,                  # 时间步长 [s]
        t_max                # 最大仿真时间 [s]
    ):
        """
        GPU 并行电池仿真内核
        
        每个线程独立运行一个完整的 ODE 仿真
        """
        # 获取线程索引
        idx = cuda.grid(1)
        
        if idx >= brightness_arr.shape[0]:
            return
        
        # 读取该样本的参数
        brightness = brightness_arr[idx]
        d_comp = d_comp_arr[idx]
        u_tx = u_tx_arr[idx]
        d_bg = d_bg_arr[idx]
        T_amb = T_amb_arr[idx]
        p_comp_hi = p_comp_hi_arr[idx]
        
        # 初始状态
        soc = 1.0
        T_cell = T_amb
        t = 0.0
        total_energy = 0.0
        
        # 计算最大容量
        Q_max = Q_NOM * g_Q(T_cell)
        
        # 欧拉法时间步进
        n_steps = int(t_max / dt)
        
        for step in range(n_steps):
            # 检查截止条件
            V_oc = ocv_poly(soc)
            R_int = R_INT_25C * g_R(T_cell)
            
            # 计算功率
            P_load = compute_power(t, brightness, d_comp, u_tx, d_bg, 
                                   0.0, 0.0, p_comp_hi)
            
            # 计算电流 (P = V * I, 考虑内阻损耗)
            # P_load = V_oc * I - I^2 * R_int
            # 解二次方程: R*I^2 - V_oc*I + P = 0
            discriminant = V_oc * V_oc - 4.0 * R_int * P_load
            if discriminant < 0:
                discriminant = 0.0
            
            I = (V_oc - (discriminant ** 0.5)) / (2.0 * R_int)
            if I < 0:
                I = 0.0
            
            # 端电压
            V_term = V_oc - I * R_int
            
            # 检查截止电压
            if V_term < V_CUT:
                break
            
            # SOC 微分方程: dSOC/dt = -I / Q_max
            dSOC_dt = -I / (Q_max * 3600.0)  # 转换为 Ah
            soc = soc + dSOC_dt * dt
            
            # 温度微分方程: C * dT/dt = I^2 * R - h * (T - T_amb)
            Q_gen = I * I * R_int
            Q_conv = H_CONV * (T_cell - T_amb)
            dT_dt = (Q_gen - Q_conv) / C_CELL
            T_cell = T_cell + dT_dt * dt
            
            # 更新容量（温度依赖）
            Q_max = Q_NOM * g_Q(T_cell)
            
            # 累积能量
            total_energy += P_load * dt / 3600.0  # Wh
            
            # 时间步进
            t += dt
            
            # SOC 边界检查
            if soc <= 0.0:
                break
        
        # 输出结果
        tte_out[idx] = t / 3600.0  # 转换为小时
        energy_out[idx] = total_energy


# =============================================================================
# 随机参数生成（CPU端）
# =============================================================================
@dataclass
class UserBehaviorDistributions:
    """用户行为概率分布参数"""
    # 场景名称
    scenario_name: str = "generic"
    
    # 会话时长: 对数正态分布 (Log-Normal)
    session_mu: float = np.log(270)      # ln(4.5 min * 60s)
    session_sigma: float = 0.8           # 长尾分布
    
    # 到达间隔: 指数分布 (Exponential) - 泊松过程
    arrival_rate: float = 1/600          # 平均每10分钟一次会话
    
    # 亮度(nits): Beta分布 (场景B使用nits口径)
    brightness_alpha: float = 2.0        # Beta分布α
    brightness_beta: float = 2.0         # Beta分布β
    brightness_min: float = 0.2          # 最小亮度比例或nits
    brightness_max: float = 1.0          # 最大亮度比例或nits
    use_nits: bool = False               # 是否使用nits单位
    
    # 计算占空比: Beta分布
    d_comp_alpha: float = 2.0
    d_comp_beta: float = 3.0             # 偏向较低值
    d_comp_min: float = 0.1
    d_comp_max: float = 0.8
    
    # 网络发射占空比
    u_tx_mean: float = 0.15
    u_tx_std: float = 0.05
    
    # 后台活动占空比
    d_bg_mean: float = 0.3
    d_bg_std: float = 0.1
    
    # 环境温度: 正态分布
    T_amb_mean: float = 298.15           # 25°C
    T_amb_std: float = 5.0               # ±5K
    
    # 计算模式功率
    p_comp_hi: float = P_COMP_VIDEO      # 默认VIDEO模式2.0W
    
    # 网络模式: "wifi" 或 "5g"
    network_mode: str = "5g"             # 默认5G


def get_scenario_b_distributions() -> UserBehaviorDistributions:
    """
    场景B: 日常循环使用 (社交30min→待机30min→视频30min)
    
    基于校准参数添加用户行为不确定性，与 scenarios.py SCENARIO_B 完全对齐：
    - 社交: screen_nits=200, d_comp=0.30, u_tx=0.20, d_bg=0.12
    - 待机: screen_nits=0,   d_comp=0.03, u_tx=0.02, d_bg=0.05
    - 视频: screen_nits=200, d_comp=0.70, u_tx=0.40, d_bg=0.15
    
    时间加权平均 (1:1:1):
    - 平均亮度: (200+0+200)/3 ≈ 133 nits → brightness ≈ 0.133 (1000 nits ref)
    - 平均d_comp: (0.30+0.03+0.70)/3 ≈ 0.343
    - 平均u_tx: (0.20+0.02+0.40)/3 ≈ 0.207
    - 平均d_bg: (0.12+0.05+0.15)/3 ≈ 0.107
    
    随机化: 对各阶段参数加入 ±10-20% 的正态抖动
    """
    return UserBehaviorDistributions(
        scenario_name="Scenario B: Daily Cycle",
        
        # 会话时长 (不使用，场景B是固定三段循环)
        session_mu=np.log(270),
        session_sigma=0.5,
        
        # 到达间隔 (不使用)
        arrival_rate=1/480,
        
        # 亮度: 三段加权 (200+0+200)/3 ≈ 133 nits → brightness = 0.133
        # 范围 [80, 200] nits → [0.08, 0.20]
        # 使用 Beta(5,5) 窄分布，映射到 [0.08, 0.20]
        brightness_alpha=5.0,
        brightness_beta=5.0,
        brightness_min=0.08,    # 80 nits / 1000 (加权最小)
        brightness_max=0.20,    # 200 nits / 1000 (加权最大)
        use_nits=False,         # 直接用 brightness 比例
        
        # 计算占空比: 三段加权平均 0.343 ± 0.05
        # Beta(6,6) 窄分布，中心0.5，映射到 [0.25, 0.45]
        d_comp_alpha=6.0,
        d_comp_beta=6.0,
        d_comp_min=0.25,
        d_comp_max=0.45,
        
        # 网络发射占空比: 均值0.207 ± 0.05
        u_tx_mean=0.207,
        u_tx_std=0.05,
        
        # 后台占空比: 均值0.107 ± 0.03
        d_bg_mean=0.107,
        d_bg_std=0.03,
        
        # 环境温度: 室内，25°C ± 2K (场景B室内WiFi)
        T_amb_mean=298.15,
        T_amb_std=2.0,
        
        # VIDEO模式 (P_comp_hi=2.0W) - 与 SCENARIO_B 一致
        p_comp_hi=P_COMP_VIDEO,
        
        # WiFi网络模式 - 场景B使用WiFi
        network_mode="wifi"
    )


def generate_random_samples(n_samples: int, 
                           dist: UserBehaviorDistributions,
                           seed: int = 42) -> dict:
    """
    生成蒙特卡洛样本（CPU端）
    
    Returns:
        dict: 各参数的 numpy 数组
    """
    rng = np.random.default_rng(seed)
    
    # 亮度: Beta分布 -> [brightness_min, brightness_max]
    brightness_raw = rng.beta(dist.brightness_alpha, dist.brightness_beta, n_samples)
    brightness = dist.brightness_min + brightness_raw * (dist.brightness_max - dist.brightness_min)
    
    # 如果使用nits口径，转换为相对亮度 [0,1]
    # K_SCR = 0.0038 W/nit，最大1000nits对应brightness=1.0
    if dist.use_nits:
        # brightness 此时是 nits 值，需要转换为功率计算用的相对值
        # P_screen = K_SCR * nits * 1000? 不对，P_screen = k_scr * b * 1000 where b in [0,1]
        # 实际上 GPU 内核中: p_screen = K_SCR * brightness * 1000.0
        # 如果 brightness 是 nits，则 p_screen = K_SCR * nits（但内核乘了1000）
        # 修正：将 nits 转换为 [0,1] 范围，最大 1000 nits
        brightness = brightness / 1000.0  # nits -> [0, 1] 相对亮度
    
    # 计算占空比: Beta分布
    d_comp_raw = rng.beta(dist.d_comp_alpha, dist.d_comp_beta, n_samples)
    d_comp = dist.d_comp_min + d_comp_raw * (dist.d_comp_max - dist.d_comp_min)
    
    # 网络发射占空比: 截断正态
    u_tx = rng.normal(dist.u_tx_mean, dist.u_tx_std, n_samples)
    u_tx = np.clip(u_tx, 0.02, 0.6)
    
    # 后台占空比: 截断正态
    d_bg = rng.normal(dist.d_bg_mean, dist.d_bg_std, n_samples)
    d_bg = np.clip(d_bg, 0.02, 0.4)
    
    # 会话参数（用于后续分析，GPU内核暂不使用）
    session_duration = rng.lognormal(dist.session_mu, dist.session_sigma, n_samples)
    session_duration = np.clip(session_duration, 10, 7200)  # 10s - 2h
    
    arrival_interval = rng.exponential(1/dist.arrival_rate, n_samples)
    
    # 环境温度
    T_amb = rng.normal(dist.T_amb_mean, dist.T_amb_std, n_samples)
    T_amb = np.clip(T_amb, 273.15, 318.15)  # 0°C - 45°C
    
    # 计算模式功率: 使用分布中指定的值（场景B固定为VIDEO=2.0W）
    p_comp_hi = np.full(n_samples, dist.p_comp_hi, dtype=np.float64)
    
    # 网络功率参数: WiFi vs 5G
    if dist.network_mode == "wifi":
        p_net_idle = np.full(n_samples, P_WIFI_IDLE, dtype=np.float64)
        p_net_hi = np.full(n_samples, P_WIFI_TX, dtype=np.float64)
    else:
        p_net_idle = np.full(n_samples, P_5G_IDLE, dtype=np.float64)
        p_net_hi = np.full(n_samples, P_5G_TX, dtype=np.float64)
    
    return {
        'brightness': brightness.astype(np.float64),
        'd_comp': d_comp.astype(np.float64),
        'u_tx': u_tx.astype(np.float64),
        'd_bg': d_bg.astype(np.float64),
        'session_duration': session_duration.astype(np.float64),
        'arrival_interval': arrival_interval.astype(np.float64),
        'T_amb': T_amb.astype(np.float64),
        'p_comp_hi': p_comp_hi.astype(np.float64),
        'p_net_idle': p_net_idle.astype(np.float64),
        'p_net_hi': p_net_hi.astype(np.float64),
    }


# =============================================================================
# GPU 仿真运行器
# =============================================================================
def run_monte_carlo_gpu(n_samples: int = 1000,
                        dt: float = 1.0,
                        t_max: float = 24 * 3600,
                        dist: Optional[UserBehaviorDistributions] = None,
                        seed: int = 42,
                        threads_per_block: int = 256) -> dict:
    """
    GPU 加速蒙特卡洛仿真
    
    Args:
        n_samples: 蒙特卡洛样本数
        dt: 时间步长 [s]
        t_max: 最大仿真时间 [s]
        dist: 用户行为分布参数
        seed: 随机种子
        threads_per_block: CUDA 线程块大小
        
    Returns:
        dict: 仿真结果
    """
    if not HAS_CUDA:
        raise RuntimeError("CUDA not available. Use run_monte_carlo_cpu() instead.")
    
    if dist is None:
        dist = UserBehaviorDistributions()
    
    print(f"[GPU] Generating {n_samples} random samples...")
    t0 = time.perf_counter()
    samples = generate_random_samples(n_samples, dist, seed)
    t_gen = time.perf_counter() - t0
    print(f"[GPU] Sample generation: {t_gen:.3f}s")
    
    # 分配设备内存并传输数据
    print("[GPU] Transferring data to GPU...")
    t0 = time.perf_counter()
    
    d_brightness = cuda.to_device(samples['brightness'])
    d_d_comp = cuda.to_device(samples['d_comp'])
    d_u_tx = cuda.to_device(samples['u_tx'])
    d_d_bg = cuda.to_device(samples['d_bg'])
    d_T_amb = cuda.to_device(samples['T_amb'])
    d_p_comp_hi = cuda.to_device(samples['p_comp_hi'])
    
    # 输出数组
    d_tte = cuda.device_array(n_samples, dtype=np.float64)
    d_energy = cuda.device_array(n_samples, dtype=np.float64)
    
    t_transfer = time.perf_counter() - t0
    print(f"[GPU] Data transfer: {t_transfer:.3f}s")
    
    # 计算网格维度
    blocks_per_grid = (n_samples + threads_per_block - 1) // threads_per_block
    
    print(f"[GPU] Launching kernel: {blocks_per_grid} blocks × {threads_per_block} threads")
    print(f"[GPU] Simulating {n_samples} samples with dt={dt}s, t_max={t_max/3600:.1f}h...")
    
    # 同步并计时
    cuda.synchronize()
    t0 = time.perf_counter()
    
    # 启动内核
    simulate_battery_kernel[blocks_per_grid, threads_per_block](
        d_brightness, d_d_comp, d_u_tx, d_d_bg,
        cuda.to_device(np.zeros(n_samples)),  # session_rate (placeholder)
        cuda.to_device(np.zeros(n_samples)),  # session_duration (placeholder)
        d_T_amb, d_p_comp_hi,
        d_tte, d_energy,
        dt, t_max
    )
    
    cuda.synchronize()
    t_compute = time.perf_counter() - t0
    
    print(f"[GPU] Kernel execution: {t_compute:.3f}s")
    print(f"[GPU] Throughput: {n_samples/t_compute:.0f} simulations/second")
    
    # 复制结果回 CPU
    t0 = time.perf_counter()
    tte_hours = d_tte.copy_to_host()
    energy_wh = d_energy.copy_to_host()
    t_copy = time.perf_counter() - t0
    print(f"[GPU] Result copy: {t_copy:.3f}s")
    
    total_time = t_gen + t_transfer + t_compute + t_copy
    print(f"[GPU] Total time: {total_time:.3f}s")
    
    return {
        'tte_hours': tte_hours,
        'energy_wh': energy_wh,
        'samples': samples,
        'timing': {
            'generation': t_gen,
            'transfer': t_transfer,
            'compute': t_compute,
            'copy': t_copy,
            'total': total_time
        }
    }


# =============================================================================
# CPU 后备实现（无 CUDA 时使用）
# =============================================================================
def run_monte_carlo_cpu(n_samples: int = 1000,
                        dt: float = 1.0,
                        t_max: float = 24 * 3600,
                        dist: Optional[UserBehaviorDistributions] = None,
                        seed: int = 42,
                        use_numba: bool = True) -> dict:
    """
    CPU 版本蒙特卡洛仿真（使用 Numba JIT 加速）
    """
    from numba import jit, prange
    
    if dist is None:
        dist = UserBehaviorDistributions()
    
    print(f"[CPU] Generating {n_samples} random samples...")
    t0 = time.perf_counter()
    samples = generate_random_samples(n_samples, dist, seed)
    t_gen = time.perf_counter() - t0
    
    # Numba JIT 编译的单次仿真函数
    @jit(nopython=True, cache=True)
    def simulate_single(brightness, d_comp, u_tx, d_bg, T_amb, p_comp_hi, 
                        p_net_idle, p_net_hi, dt, t_max):
        soc = 1.0
        T_cell = T_amb
        t = 0.0
        total_energy = 0.0
        
        Q_max = Q_NOM * (1.0 - A_Q * (T_cell - T_REF)**2)
        n_steps = int(t_max / dt)
        
        for step in range(n_steps):
            # OCV
            V_oc = 3.30 + 0.55*soc - 0.25*soc**2 + 0.10*soc**3 - 0.02*soc**4 + 0.005*soc**5
            
            # 内阻
            dT = T_cell - T_REF
            R_int = R_INT_25C * (1.0 + A_R * dT + 0.0005 * dT**2)
            
            # 功率 (使用可变的网络功率参数，占空比模型与 load_model.py 一致)
            # P_comp = P_comp_lo + d_comp * (P_comp_hi - P_comp_lo)
            # P_bg = P_bg_lo + d_bg * (P_bg_hi - P_bg_lo)
            P_comp = P_COMP_LO + d_comp * (p_comp_hi - P_COMP_LO)
            P_bg = P_BG_LO + d_bg * (P_BG_HI - P_BG_LO)
            P_load = (P_BASE + K_SCR * brightness * 1000 + 
                     p_net_idle + u_tx * (p_net_hi - p_net_idle) +
                     P_comp + P_bg)
            
            # 电流
            disc = V_oc**2 - 4*R_int*P_load
            if disc < 0:
                disc = 0
            I = (V_oc - disc**0.5) / (2*R_int)
            if I < 0:
                I = 0
            
            # 端电压检查
            V_term = V_oc - I * R_int
            if V_term < V_CUT:
                break
            
            # 状态更新
            soc -= I / (Q_max * 3600) * dt
            
            Q_gen = I**2 * R_int
            Q_conv = H_CONV * (T_cell - T_amb)
            T_cell += (Q_gen - Q_conv) / C_CELL * dt
            
            Q_max = Q_NOM * (1.0 - A_Q * (T_cell - T_REF)**2)
            total_energy += P_load * dt / 3600
            t += dt
            
            if soc <= 0:
                break
        
        return t / 3600, total_energy
    
    # 并行批量仿真
    @jit(nopython=True, parallel=True, cache=True)
    def simulate_batch(brightness_arr, d_comp_arr, u_tx_arr, d_bg_arr, 
                       T_amb_arr, p_comp_hi_arr, p_net_idle_arr, p_net_hi_arr,
                       dt, t_max):
        n = len(brightness_arr)
        tte_out = np.zeros(n)
        energy_out = np.zeros(n)
        
        for i in prange(n):
            tte_out[i], energy_out[i] = simulate_single(
                brightness_arr[i], d_comp_arr[i], u_tx_arr[i], d_bg_arr[i],
                T_amb_arr[i], p_comp_hi_arr[i], p_net_idle_arr[i], p_net_hi_arr[i],
                dt, t_max
            )
        
        return tte_out, energy_out
    
    print(f"[CPU] Running {n_samples} simulations (Numba parallel)...")
    t0 = time.perf_counter()
    
    tte_hours, energy_wh = simulate_batch(
        samples['brightness'], samples['d_comp'], samples['u_tx'], samples['d_bg'],
        samples['T_amb'], samples['p_comp_hi'], samples['p_net_idle'], samples['p_net_hi'],
        dt, t_max
    )
    
    t_compute = time.perf_counter() - t0
    print(f"[CPU] Computation: {t_compute:.3f}s")
    print(f"[CPU] Throughput: {n_samples/t_compute:.0f} simulations/second")
    
    return {
        'tte_hours': tte_hours,
        'energy_wh': energy_wh,
        'samples': samples,
        'timing': {
            'generation': t_gen,
            'compute': t_compute,
            'total': t_gen + t_compute
        }
    }


# =============================================================================
# 统一接口
# =============================================================================
def run_monte_carlo(n_samples: int = 1000,
                    dt: float = 1.0,
                    t_max: float = 24 * 3600,
                    dist: Optional[UserBehaviorDistributions] = None,
                    seed: int = 42,
                    force_cpu: bool = False) -> dict:
    """
    自动选择 GPU/CPU 运行蒙特卡洛仿真
    """
    if HAS_CUDA and not force_cpu:
        print("=" * 60)
        print("GPU Monte Carlo Simulation (CUDA)")
        print("=" * 60)
        return run_monte_carlo_gpu(n_samples, dt, t_max, dist, seed)
    else:
        print("=" * 60)
        print("CPU Monte Carlo Simulation (Numba Parallel)")
        print("=" * 60)
        return run_monte_carlo_cpu(n_samples, dt, t_max, dist, seed)


# =============================================================================
# 可视化
# =============================================================================
def plot_results(results: dict, output_dir: str = "plots", show: bool = True, 
                 scenario_name: str = "Generic"):
    """
    绘制蒙特卡洛结果图
    """
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    
    os.makedirs(output_dir, exist_ok=True)
    
    tte = results['tte_hours']
    
    # 统计量
    mean_tte = np.mean(tte)
    std_tte = np.std(tte)
    median_tte = np.median(tte)
    q05, q95 = np.percentile(tte, [5, 95])
    
    # 创建组合图
    fig = plt.figure(figsize=(14, 6))
    gs = GridSpec(1, 2, width_ratios=[3, 1], wspace=0.05)
    
    # 左侧: 直方图
    ax1 = fig.add_subplot(gs[0])
    
    # 直方图
    n, bins, patches = ax1.hist(tte, bins=50, density=True, alpha=0.7, 
                                 color='steelblue', edgecolor='white', linewidth=0.5)
    
    # 拟合正态分布曲线
    from scipy import stats
    x = np.linspace(tte.min(), tte.max(), 200)
    pdf = stats.norm.pdf(x, mean_tte, std_tte)
    ax1.plot(x, pdf, 'r-', linewidth=2, label=f'Normal fit: μ={mean_tte:.2f}h, σ={std_tte:.2f}h')
    
    # 标注统计量
    ax1.axvline(mean_tte, color='red', linestyle='--', linewidth=1.5, label=f'Mean: {mean_tte:.2f}h')
    ax1.axvline(median_tte, color='green', linestyle='-.', linewidth=1.5, label=f'Median: {median_tte:.2f}h')
    ax1.axvspan(q05, q95, alpha=0.2, color='orange', label=f'90% CI: [{q05:.2f}, {q95:.2f}]h')
    
    ax1.set_xlabel('Time-to-Empty (hours)', fontsize=12)
    ax1.set_ylabel('Probability Density', fontsize=12)
    ax1.set_title(f'Monte Carlo TTE Distribution - {scenario_name} (N={len(tte):,})', fontsize=14)
    ax1.legend(loc='upper right', fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # 右侧: 箱线图
    ax2 = fig.add_subplot(gs[1], sharey=ax1)
    
    bp = ax2.boxplot(tte, vert=True, widths=0.6, patch_artist=True,
                     boxprops=dict(facecolor='steelblue', alpha=0.7),
                     medianprops=dict(color='red', linewidth=2),
                     whiskerprops=dict(color='black', linewidth=1),
                     capprops=dict(color='black', linewidth=1),
                     flierprops=dict(marker='o', markerfacecolor='red', 
                                    markersize=4, alpha=0.5))
    
    # 旋转90度，与直方图y轴对齐
    ax2.set_ylabel('')
    ax2.set_xticklabels(['TTE'])
    ax2.yaxis.tick_right()
    ax2.grid(True, alpha=0.3, axis='y')
    
    # 添加统计信息
    stats_text = f"N = {len(tte)}\n"
    stats_text += f"Mean = {mean_tte:.2f}h\n"
    stats_text += f"Std = {std_tte:.2f}h\n"
    stats_text += f"CV = {std_tte/mean_tte*100:.1f}%\n"
    stats_text += f"Min = {tte.min():.2f}h\n"
    stats_text += f"Max = {tte.max():.2f}h"
    
    ax2.text(1.5, np.mean([tte.min(), tte.max()]), stats_text,
             fontsize=9, verticalalignment='center',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    # 保存 - 根据场景名称命名文件
    if "Scenario B" in scenario_name or "scenario_b" in scenario_name.lower():
        filename = 'monte_carlo_scenario_b'
    else:
        filename = 'monte_carlo_gpu_results'
    
    filepath = os.path.join(output_dir, filename)
    plt.savefig(filepath + '.png', dpi=150, bbox_inches='tight')
    plt.savefig(filepath + '.pdf', bbox_inches='tight')
    print(f"Saved: {filepath}.png/pdf")
    
    if show:
        plt.show()
    else:
        plt.close()
    
    return fig


def print_statistics(results: dict):
    """打印统计摘要"""
    tte = results['tte_hours']
    
    print("\n" + "=" * 60)
    print("Monte Carlo Simulation Statistics")
    print("=" * 60)
    print(f"  Samples:     {len(tte)}")
    print(f"  Mean TTE:    {np.mean(tte):.2f} hours")
    print(f"  Std TTE:     {np.std(tte):.2f} hours")
    print(f"  Median TTE:  {np.median(tte):.2f} hours")
    print(f"  CV:          {np.std(tte)/np.mean(tte)*100:.1f}%")
    print(f"  Min TTE:     {np.min(tte):.2f} hours")
    print(f"  Max TTE:     {np.max(tte):.2f} hours")
    print(f"  5th %ile:    {np.percentile(tte, 5):.2f} hours")
    print(f"  95th %ile:   {np.percentile(tte, 95):.2f} hours")
    print("=" * 60)
    
    if 'timing' in results:
        t = results['timing']
        print(f"\nTiming:")
        for k, v in t.items():
            print(f"  {k}: {v:.3f}s")


# =============================================================================
# 主程序
# =============================================================================
if __name__ == "__main__":
    import argparse
    import time as time_module
    
    parser = argparse.ArgumentParser(description='GPU-accelerated Monte Carlo battery simulation')
    parser.add_argument('-n', '--samples', type=int, default=1000, help='Number of samples')
    parser.add_argument('--dt', type=float, default=1.0, help='Time step (seconds)')
    parser.add_argument('--tmax', type=float, default=24, help='Max simulation time (hours)')
    parser.add_argument('--cpu', action='store_true', help='Force CPU execution')
    parser.add_argument('--seed', type=int, default=None, help='Random seed (default: use current time)')
    parser.add_argument('--no-plot', action='store_true', help='Skip plotting')
    parser.add_argument('--scenario', type=str, default='generic', 
                        choices=['generic', 'b', 'B', 'scenario_b'],
                        help='Scenario to simulate: generic or b (Scenario B: Daily Cycle)')
    
    args = parser.parse_args()
    
    # 随机种子：如果未指定则使用当前时间戳
    if args.seed is None:
        seed = int(time_module.time() * 1000) % (2**31)
        print(f"\n*** Using time-based random seed: {seed} ***")
    else:
        seed = args.seed
        print(f"\n*** Using fixed random seed: {seed} ***")
    
    # 选择场景分布
    if args.scenario.lower() in ['b', 'scenario_b']:
        dist = get_scenario_b_distributions()
        scenario_name = "Scenario B: Daily Cycle"
        print(f"*** Using Scenario B: Daily Cycle (社交→待机→视频) ***\n")
    else:
        dist = UserBehaviorDistributions()
        scenario_name = "Generic Mixed Usage"
        print(f"*** Using Generic Mixed Usage Scenario ***\n")
    
    # 运行仿真
    results = run_monte_carlo(
        n_samples=args.samples,
        dt=args.dt,
        t_max=args.tmax * 3600,
        dist=dist,
        seed=seed,
        force_cpu=args.cpu
    )
    
    # 打印统计
    print_statistics(results)
    
    # 绘图
    if not args.no_plot:
        plot_results(results, show=True, scenario_name=scenario_name)
