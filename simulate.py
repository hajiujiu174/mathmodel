"""
仿真器模块 v2.1

主入口，实现三层架构的 ODE 仿真：
- 底层参数 → 上层负载 → 中层电气 → 底层状态更新
- 峰值 Vcut 事件检查
- SOP 限功率
- 可选老化模块
"""

import argparse
import numpy as np
from scipy.integrate import solve_ivp
from typing import Tuple, Optional, Dict, List, Any, Callable
from dataclasses import dataclass, field
import pandas as pd
import json
import os

from battery_model import (
    BatteryParams, OCVCurve, ResistanceModel, CapacityModel,
    compute_electrical_state, compute_aging_rates
)
from load_model import LoadParams, LoadInputs, LoadModel, PowerBreakdown


@dataclass
class SimConfig:
    """仿真配置"""
    t_max: float = 24 * 3600  # 最大仿真时间 (s)
    dt_output: float = 10.0   # 输出步长 (s)
    SOC_0: float = 1.0        # 初始 SOC
    T_0: float = 298.15       # 初始温度 (K)
    T_amb: float = 298.15     # 环境温度 (K) - 常数或默认值
    T_amb_func: Optional[Callable[[float], float]] = None  # 环境温度函数 T_amb(t)，若提供则覆盖 T_amb
    V_cut: float = 3.0        # 截止电压 (V)
    q_min: float = 0.01       # 最小 SOC
    
    # 求解器参数
    rtol: float = 1e-5
    atol: float = 1e-7
    method: str = "LSODA"  # 比 RK45 更快
    max_step: float = 30.0
    
    # 老化开关
    enable_aging: bool = False


@dataclass
class SimResult:
    """仿真结果"""
    t: np.ndarray
    q: np.ndarray          # SOC
    V_avg: np.ndarray      # 平均电压
    V_peak: np.ndarray     # 峰值电压
    I_avg: np.ndarray      # 平均电流
    I_peak: np.ndarray     # 峰值电流
    T: np.ndarray          # 温度
    x: np.ndarray          # 网络 tail 状态
    w: np.ndarray          # GPS acquisition 状态
    
    P_req_avg: np.ndarray  # 需求平均功率
    P_use_avg: np.ndarray  # 实际平均功率
    P_req_peak: np.ndarray # 需求峰值功率
    P_use_peak: np.ndarray # 实际峰值功率（Vcut 检查用）
    
    # 功率分解
    P0: np.ndarray
    P_scr: np.ndarray
    P_comp: np.ndarray
    P_net: np.ndarray
    P_gps: np.ndarray
    P_bg: np.ndarray
    
    TTE: float             # 放电时间 (s)
    terminate_reason: str  # 终止原因
    
    # 可选老化状态
    dQ: Optional[np.ndarray] = None
    dR: Optional[np.ndarray] = None
    tau: Optional[np.ndarray] = None
    
    def to_dataframe(self) -> pd.DataFrame:
        """转换为 DataFrame"""
        data = {
            't': self.t,
            't_hours': self.t / 3600,
            'q': self.q,
            'V_avg': self.V_avg,
            'V_peak': self.V_peak,
            'I_avg': self.I_avg,
            'I_peak': self.I_peak,
            'T': self.T,
            'T_celsius': self.T - 273.15,
            'x': self.x,
            'w': self.w,
            'P_req_avg': self.P_req_avg,
            'P_use_avg': self.P_use_avg,
            'P_req_peak': self.P_req_peak,
            'P_use_peak': self.P_use_peak,
            'P0': self.P0,
            'P_scr': self.P_scr,
            'P_comp': self.P_comp,
            'P_net': self.P_net,
            'P_gps': self.P_gps,
            'P_bg': self.P_bg
        }
        if self.dQ is not None:
            data['dQ'] = self.dQ
            data['dR'] = self.dR
            data['tau'] = self.tau
        return pd.DataFrame(data)
    
    def save_csv(self, filepath: str) -> None:
        """保存为 CSV"""
        df = self.to_dataframe()
        df.to_csv(filepath, index=False, encoding='utf-8-sig')
    
    def summary(self) -> Dict[str, Any]:
        """结果摘要"""
        return {
            'TTE_hours': self.TTE / 3600,
            'terminate_reason': self.terminate_reason,
            'final_SOC': self.q[-1],
            'final_V': self.V_avg[-1],
            'final_T_celsius': self.T[-1] - 273.15,
            'avg_power': np.mean(self.P_use_avg),
            'peak_power': np.max(self.P_req_peak),
            'avg_current': np.mean(self.I_avg)
        }


class BatterySimulator:
    """
    电池仿真器 v2.1（修正版：库仑计数守恒）
    
    状态向量（修正后）：
    基础: y = [Q_used, v_p, T, x, w]
        - Q_used: 累计放电量 (Ah)，库仑守恒
        - SOC = 1 - Q_used / Q_max(T)，温度只影响 Q_max
    老化: y = [Q_used, v_p, T, x, w, dQ, dR, tau]
    """
    
    def __init__(self,
                 battery_params: BatteryParams,
                 load_params: LoadParams,
                 load_inputs: LoadInputs,
                 config: SimConfig):
        
        self.bp = battery_params
        self.lp = load_params
        self.config = config
        
        # 初始化模型
        self.ocv = OCVCurve(battery_params.ocv_soc_nodes, 
                            battery_params.ocv_voltage_nodes)
        self.R_model = ResistanceModel(battery_params)
        self.C_model = CapacityModel(battery_params)
        self.load_model = LoadModel(load_params, load_inputs)
        
        # 状态维度
        self.n_base = 5
        self.n_aging = 3
        self.n_states = self.n_base + (self.n_aging if config.enable_aging else 0)
        
        # 缓存当前功率分解（用于后处理）
        self._last_breakdown: Optional[PowerBreakdown] = None
        self._last_elec: Optional[Dict] = None
        
        # ODE 过程中缓存电气状态（避免事件函数重复计算）
        self._cache_t: float = -1.0
        self._cache_V_peak: float = 4.0
        
        # 预计算常量
        self._R1C1 = self.bp.R1 * self.bp.C1
        self._inv_C1 = 1.0 / self.bp.C1
        self._inv_tau_tail = 1.0 / self.lp.tau_tail
        self._inv_tau_fix = 1.0 / self.lp.tau_fix
        
        # 预分配 ODE 输出数组（避免重复创建）
        self._dydt = np.zeros(self.n_states)
        
        # 预计算更多常量
        self._inv_C_th = 1.0 / self.bp.C_th
        self._eta = self.bp.eta
        self._h = self.bp.h
        self._I_limit = self.bp.I_max if self.bp.enable_I_limit else 15.0
        self._V_cut = self.config.V_cut
        # 环境温度：支持函数或常数
        if self.config.T_amb_func is not None:
            self._T_amb_func = self.config.T_amb_func
            self._T_amb_is_func = True
        else:
            self._T_amb_const = self.config.T_amb
            self._T_amb_is_func = False
    
    def _ode_rhs(self, t: float, y: np.ndarray) -> np.ndarray:
        """ODE 右端函数 - 高度优化版（库仑守恒）"""
        # 内联状态提取（避免字典创建）
        # y[0] 现在是 Q_used (Ah)，不是 SOC
        Q_used = y[0]
        if Q_used < 0.0:
            Q_used = 0.0
        v_p = y[1]
        T = y[2]
        if T < 273.15:
            T = 273.15
        x = y[3]
        if x < 0.0:
            x = 0.0
        elif x > 1.0:
            x = 1.0
        w = y[4]
        if w < 0.0:
            w = 0.0
        elif w > 1.0:
            w = 1.0
        
        dQ_aging = 0.0
        dR = 0.0
        if self.config.enable_aging:
            dQ_aging = max(0.0, y[5])
            dR = max(0.0, y[6])
        
        # === 底层：获取参数 ===
        # 温度只影响 Q_max，库仑计数守恒
        Q_max_C = self.C_model.Q_max(T, dQ_aging)  # 库仑
        q = self.C_model.compute_soc(Q_used, T, dQ_aging)  # SOC = 1 - Q_used/Q_max(T)
        if q < 0.001:
            q = 0.001
        elif q > 0.999:
            q = 0.999
        R0 = self.R_model(q, T, dR)
        E = self.ocv(q)
        
        # === 上层：负载模型（使用快速路径）===
        P_avg, P_peak, u_tx_eff, lambda_start = self.load_model.compute_power_fast(t, x, w)
        
        # === 中层：内联电气计算 ===
        V_th = E - v_p
        if V_th <= 0 or P_avg <= 0:
            I_avg = 0.0
            P_use = 0.0
        else:
            discriminant = V_th * V_th - 4.0 * R0 * P_avg
            if discriminant < 0:
                I_avg = V_th / (2.0 * R0)
            else:
                I_avg = (V_th - np.sqrt(discriminant)) / (2.0 * R0)
            if I_avg < 0:
                I_avg = 0.0
            elif I_avg > self._I_limit:
                I_avg = self._I_limit
            V_actual = E - I_avg * R0 - v_p
            P_use = V_actual * I_avg
        
        # === 底层：状态更新 ===
        # 使用预分配数组
        dydt = self._dydt
        
        # Q_used (Ah)：库仑守恒，dQ_used/dt = I_avg / 3600
        # 不再依赖温度，电荷守恒
        dydt[0] = I_avg / 3600.0  # A → Ah/s
        
        # RC 极化
        dydt[1] = -v_p / self._R1C1 + I_avg * self._inv_C1
        
        # 热模型（内联）
        T_amb = self._T_amb_func(t) if self._T_amb_is_func else self._T_amb_const
        Q_gen = I_avg * I_avg * R0 + self._eta * P_use
        dydt[2] = (Q_gen - self._h * (T - T_amb)) * self._inv_C_th
        
        # 网络 tail 状态
        dydt[3] = (u_tx_eff - x) * self._inv_tau_tail
        
        # GPS acquisition 状态
        dydt[4] = lambda_start * (1.0 - w) - w * self._inv_tau_fix
        
        # 老化动力学
        if self.config.enable_aging:
            dQ_dt, dR_dt = compute_aging_rates(
                self.bp, q, T, I_avg, y[7]
            )
            dydt[5] = dQ_dt
            dydt[6] = dR_dt
            dydt[7] = 1.0
        
        # 缓存峰值电压
        if abs(t - self._cache_t) > 0.5:
            self._cache_V_peak = self._compute_V_peak_inline(q, v_p, T, x, w, t, R0, E)
            self._cache_t = t
        
        return dydt
    
    def _compute_V_peak_inline(self, q: float, v_p: float, T: float, 
                                x: float, w: float, t: float,
                                R0: float, E: float) -> float:
        """内联峰值电压计算"""
        _, P_peak, _ = self.load_model(t, x, w)
        V_th = E - v_p
        if V_th <= 0:
            return 0.0
        discriminant = V_th * V_th - 4.0 * R0 * P_peak
        if discriminant < 0:
            I = V_th / (2.0 * R0)
        else:
            I = (V_th - np.sqrt(discriminant)) / (2.0 * R0)
        return E - I * R0 - v_p
    
    def _compute_V_peak(self, t: float, y: np.ndarray) -> float:
        """计算峰值电压（用于 Vcut 事件检查）- 使用缓存"""
        # 优先使用缓存
        if abs(t - self._cache_t) < 0.5:
            return self._cache_V_peak
        
        # y[0] 是 Q_used (Ah)，需要转换为 SOC
        Q_used = max(y[0], 0.0)
        v_p = y[1]
        T = max(y[2], 273.15)
        x = np.clip(y[3], 0.0, 1.0)
        w = np.clip(y[4], 0.0, 1.0)
        dQ_aging = max(0.0, y[5]) if self.config.enable_aging else 0.0
        dR = max(0.0, y[6]) if self.config.enable_aging else 0.0
        
        # 从 Q_used 计算 SOC
        q = self.C_model.compute_soc(Q_used, T, dQ_aging)
        q = np.clip(q, 0.001, 0.999)
        
        R0 = self.R_model(q, T, dR)
        E = self.ocv(q)
        return self._compute_V_peak_inline(q, v_p, T, x, w, t, R0, E)
    
    def run(self) -> SimResult:
        """运行仿真"""
        # 初始状态
        y0 = np.zeros(self.n_states)
        # y[0] 现在是 Q_used (Ah)，初始 SOC_0 对应 Q_used_0 = (1 - SOC_0) * Q_max(T_0)
        Q_max_init_Ah = self.C_model.Q_max_Ah(self.config.T_0, 0.0)
        y0[0] = (1.0 - self.config.SOC_0) * Q_max_init_Ah  # Q_used (Ah)
        y0[1] = 0.0                # v_p
        y0[2] = self.config.T_0    # T
        y0[3] = 0.0                # x
        y0[4] = 0.0                # w
        
        if self.config.enable_aging:
            y0[5] = self.bp.dQ_init
            y0[6] = self.bp.dR_init
            y0[7] = self.bp.tau_init
        
        # 事件函数：真正检查电压是否低于 V_cut
        def event_Vcut(t: float, y: np.ndarray) -> float:
            # y[0] 是 Q_used (Ah)
            Q_used = max(y[0], 0.0)
            v_p = y[1]
            T = max(y[2], 273.15)
            dQ_aging = y[5] if self.config.enable_aging else 0.0
            dR = y[6] if self.config.enable_aging else 0.0
            
            # 根据 Q_used 计算 SOC
            q = self.C_model.compute_soc(Q_used, T, dQ_aging)
            if q < 0.001:
                q = 0.001
            
            # OCV
            E = self.ocv(q)
            # 内阻
            R0 = self.R_model(q, T, dR)
            
            # 计算功率和电流
            _, _, breakdown = self.load_model(t, y[3], y[4])
            P_req = breakdown.P_avg
            V_th = E - v_p
            
            if V_th <= 0 or R0 <= 0:
                return -1.0  # 触发终止
            
            disc = V_th**2 - 4 * R0 * P_req
            if disc < 0:
                return -1.0  # 功率不可供给，触发终止
            
            I = (V_th - np.sqrt(disc)) / (2 * R0)
            V = E - I * R0 - v_p
            
            # 返回 V - V_cut，当 V < V_cut 时触发
            return V - self.config.V_cut
        
        def event_SOC(t: float, y: np.ndarray) -> float:
            # y[0] 是 Q_used (Ah)
            Q_used = max(y[0], 0.0)
            T = max(y[2], 273.15)
            dQ_aging = y[5] if self.config.enable_aging else 0.0
            q = self.C_model.compute_soc(Q_used, T, dQ_aging)
            return q - self.config.q_min
        
        event_Vcut.terminal = True
        event_Vcut.direction = -1
        event_SOC.terminal = True
        event_SOC.direction = -1
        
        # 求解（用 try-except 处理事件检测可能的数值问题）
        t_span = (0, self.config.t_max)
        t_eval = np.arange(0, self.config.t_max, self.config.dt_output)
        
        try:
            sol = solve_ivp(
                self._ode_rhs,
                t_span,
                y0,
                method=self.config.method,
                t_eval=t_eval,
                events=[event_Vcut, event_SOC],
                rtol=self.config.rtol,
                atol=self.config.atol,
                max_step=self.config.max_step
            )
        except ValueError:
            # 如果事件检测失败，尝试不用事件运行
            sol = solve_ivp(
                self._ode_rhs,
                t_span,
                y0,
                method=self.config.method,
                t_eval=t_eval,
                events=None,  # 禁用事件
                rtol=self.config.rtol,
                atol=self.config.atol,
                max_step=self.config.max_step
            )
            # 手动查找终止点
            sol.t_events = [np.array([]), np.array([])]
        
        # 处理结果
        t = sol.t
        y = sol.y
        n = len(t)
        
        # 预分配输出数组
        V_avg = np.zeros(n)
        V_peak = np.zeros(n)
        I_avg = np.zeros(n)
        I_peak = np.zeros(n)
        P_req_avg = np.zeros(n)
        P_use_avg = np.zeros(n)
        P_req_peak = np.zeros(n)
        P_use_peak = np.zeros(n)
        P0 = np.zeros(n)
        P_scr = np.zeros(n)
        P_comp = np.zeros(n)
        P_net = np.zeros(n)
        P_gps = np.zeros(n)
        P_bg = np.zeros(n)
        
        # 批量后处理（优化版本）
        I_limit = self.bp.I_max if self.bp.enable_I_limit else 15.0
        V_cut = self.config.V_cut
        
        # 预分配 SOC 数组（从 Q_used 计算）
        q_arr = np.zeros(n)
        
        for i in range(n):
            # 快速状态提取
            # y[0] 是 Q_used (Ah)，需要转换为 SOC
            Q_used_i = max(y[0, i], 0.0)
            v_p_i = y[1, i]
            T_i = max(y[2, i], 273.15)
            x_i = np.clip(y[3, i], 0.0, 1.0)
            w_i = np.clip(y[4, i], 0.0, 1.0)
            dQ_i = max(0.0, y[5, i]) if self.config.enable_aging else 0.0
            dR_i = max(0.0, y[6, i]) if self.config.enable_aging else 0.0
            
            # 从 Q_used 计算 SOC（温度只影响 Q_max）
            q_i = self.C_model.compute_soc(Q_used_i, T_i, dQ_i)
            q_i = np.clip(q_i, 0.001, 0.999)
            q_arr[i] = q_i
            
            # 电池参数
            R0 = self.R_model(q_i, T_i, dR_i)
            E = self.ocv(q_i)
            
            # 负载功率
            P_a, P_p, breakdown = self.load_model(t[i], x_i, w_i)
            
            # 快速电气计算（内联避免函数调用开销）
            V_th = E - v_p_i
            
            # 平均功率
            disc_avg = V_th * V_th - 4.0 * R0 * P_a
            if disc_avg < 0:
                I_a = V_th / (2.0 * R0)
            else:
                I_a = (V_th - np.sqrt(disc_avg)) / (2.0 * R0)
            I_a = np.clip(I_a, 0.0, I_limit)
            V_a = E - I_a * R0 - v_p_i
            P_use_a = V_a * I_a
            
            # 峰值功率
            disc_peak = V_th * V_th - 4.0 * R0 * P_p
            if disc_peak < 0:
                I_p = V_th / (2.0 * R0)
            else:
                I_p = (V_th - np.sqrt(disc_peak)) / (2.0 * R0)
            I_p = np.clip(I_p, 0.0, I_limit)
            V_p = E - I_p * R0 - v_p_i
            P_use_p = V_p * I_p
            
            # 存储结果
            V_avg[i] = V_a
            I_avg[i] = I_a
            P_req_avg[i] = P_a
            P_use_avg[i] = P_use_a
            
            V_peak[i] = V_p
            I_peak[i] = I_p
            P_req_peak[i] = P_p
            P_use_peak[i] = P_use_p
            
            P0[i] = breakdown.P0
            P_scr[i] = breakdown.P_scr
            P_comp[i] = breakdown.P_comp
            P_net[i] = breakdown.P_net
            P_gps[i] = breakdown.P_gps
            P_bg[i] = breakdown.P_bg
        
        # 确定终止原因（包括后处理检查）
        terminate_reason = "t_max"
        TTE = self.config.t_max
        
        if sol.t_events is not None and len(sol.t_events) >= 2:
            if sol.t_events[0].size > 0:
                terminate_reason = "V_peak <= V_cut"
                TTE = sol.t_events[0][0]
            elif sol.t_events[1].size > 0:
                terminate_reason = "SOC <= q_min"
                TTE = sol.t_events[1][0]
        
        # 后处理检查：查找第一个触发条件的时间点
        if terminate_reason == "t_max" and n > 0:
            for i in range(n):
                if V_peak[i] <= self.config.V_cut:
                    terminate_reason = "V_peak <= V_cut (post)"
                    TTE = t[i]
                    # 截断结果
                    n = i + 1
                    t = t[:n]
                    y = y[:, :n]
                    V_avg = V_avg[:n]
                    V_peak = V_peak[:n]
                    I_avg = I_avg[:n]
                    I_peak = I_peak[:n]
                    P_req_avg = P_req_avg[:n]
                    P_use_avg = P_use_avg[:n]
                    P_req_peak = P_req_peak[:n]
                    P_use_peak = P_use_peak[:n]
                    P0 = P0[:n]
                    P_scr = P_scr[:n]
                    P_comp = P_comp[:n]
                    P_net = P_net[:n]
                    P_gps = P_gps[:n]
                    P_bg = P_bg[:n]
                    break
                # 检查 SOC（从 q_arr 而不是 y[0]，因为 y[0] 现在是 Q_used）
                if q_arr[i] <= self.config.q_min:
                    terminate_reason = "SOC <= q_min (post)"
                    TTE = t[i]
                    n = i + 1
                    t = t[:n]
                    y = y[:, :n]
                    q_arr = q_arr[:n]  # 也要截断
                    V_avg = V_avg[:n]
                    V_peak = V_peak[:n]
                    I_avg = I_avg[:n]
                    I_peak = I_peak[:n]
                    P_req_avg = P_req_avg[:n]
                    P_use_avg = P_use_avg[:n]
                    P_req_peak = P_req_peak[:n]
                    P_use_peak = P_use_peak[:n]
                    P0 = P0[:n]
                    P_scr = P_scr[:n]
                    P_comp = P_comp[:n]
                    P_net = P_net[:n]
                    P_gps = P_gps[:n]
                    P_bg = P_bg[:n]
                    break
        
        # 构建结果
        result = SimResult(
            t=t,
            q=q_arr,  # 使用计算得到的 SOC，不是 y[0]（Q_used）
            V_avg=V_avg,
            V_peak=V_peak,
            I_avg=I_avg,
            I_peak=I_peak,
            T=y[2],
            x=y[3],
            w=y[4],
            P_req_avg=P_req_avg,
            P_use_avg=P_use_avg,
            P_req_peak=P_req_peak,
            P_use_peak=P_use_peak,
            P0=P0,
            P_scr=P_scr,
            P_comp=P_comp,
            P_net=P_net,
            P_gps=P_gps,
            P_bg=P_bg,
            TTE=TTE,
            terminate_reason=terminate_reason
        )
        
        if self.config.enable_aging:
            result.dQ = y[5]
            result.dR = y[6]
            result.tau = y[7]
        
        return result


def run_simulation(scenario_name: str,
                   network_mode: str = "WiFi",
                   enable_aging: bool = False,
                   t_max_hours: float = 12.0,
                   output_dir: str = "results") -> SimResult:
    """
    便捷仿真接口
    """
    from scenarios import get_scenario
    from load_model import NetworkMode
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 获取场景
    scenario = get_scenario(scenario_name)
    
    # 设置网络模式
    mode_map = {
        "wifi": NetworkMode.WIFI,
        "4g": NetworkMode.LTE_4G,
        "5g": NetworkMode.NR_5G
    }
    scenario.network_mode = mode_map.get(network_mode.lower(), NetworkMode.WIFI)
    
    # 参数
    bp = BatteryParams(enable_aging=enable_aging)
    lp = LoadParams()
    load_inputs = scenario.to_load_inputs()
    
    config = SimConfig(
        t_max=t_max_hours * 3600,
        dt_output=10.0,
        enable_aging=enable_aging
    )
    
    # 运行
    sim = BatterySimulator(bp, lp, load_inputs, config)
    result = sim.run()
    
    # 保存
    csv_path = os.path.join(output_dir, f"{scenario_name.lower()}_results.csv")
    result.save_csv(csv_path)
    print(f"结果已保存: {csv_path}")
    
    return result


def main():
    parser = argparse.ArgumentParser(description="智能手机电池仿真 v2.1")
    
    parser.add_argument("--scenario", "-s", type=str, default="gaming",
                       help="场景: standby, video, navigation, gaming（默认gaming）")
    parser.add_argument("--mode", "-m", type=str, default="4G",
                       help="网络模式: WiFi, 4G, 5G（默认4G）")
    parser.add_argument("--enable-aging", action="store_true",
                       help="启用老化模块")
    parser.add_argument("--t-max", type=float, default=12.0,
                       help="最大仿真时间 (小时)")
    parser.add_argument("--output-dir", "-o", type=str, default="results",
                       help="输出目录")
    parser.add_argument("--all", action="store_true",
                       help="运行所有场景")
    parser.add_argument("--plot", action="store_true",
                       help="生成图表")
    
    args = parser.parse_args()
    
    from scenarios import list_scenarios
    
    if args.all:
        scenarios = list_scenarios()
    else:
        scenarios = [args.scenario]
    
    results = {}
    
    for scenario_name in scenarios:
        print(f"\n{'='*50}")
        print(f"场景: {scenario_name.upper()}")
        print(f"{'='*50}")
        
        result = run_simulation(
            scenario_name=scenario_name,
            network_mode=args.mode,
            enable_aging=args.enable_aging,
            t_max_hours=args.t_max,
            output_dir=args.output_dir
        )
        
        results[scenario_name] = result
        
        summary = result.summary()
        print(f"TTE: {summary['TTE_hours']:.2f} h")
        print(f"终止原因: {summary['terminate_reason']}")
        print(f"最终 SOC: {summary['final_SOC']:.4f}")
        print(f"平均功率: {summary['avg_power']:.2f} W")
    
    if args.plot:
        try:
            from plots import generate_all_plots
            os.makedirs("plots", exist_ok=True)
            generate_all_plots(results, output_dir="plots")
        except ImportError:
            print("警告: 无法导入 plots 模块")
    
    return results


if __name__ == "__main__":
    main()
