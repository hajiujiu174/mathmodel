"""
蒙特卡洛模块 v2.1

对关键参数进行不确定性量化：
- R00 (内阻基准)
- tau_tail (网络尾能量衰减)
- P_hi / P_lo (功率区间)
- T_amb (环境温度)
- sky (天空可见度)
- 老化系数 (若启用)

输出 TTE 分布统计：mean, std, percentiles
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Callable
from dataclasses import dataclass, field
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import multiprocessing

from battery_model import BatteryParams
from load_model import LoadParams, LoadInputs, NetworkMode
from scenarios import get_scenario
from simulate import BatterySimulator, SimConfig


@dataclass
class MCConfig:
    """蒙特卡洛配置"""
    n_samples: int = 500
    seed: int = 42
    
    # 参数不确定性 (相对标准差 CV = std/mean)
    R00_cv: float = 0.10          # 10% uncertainty
    tau_tail_cv: float = 0.20     # 20% uncertainty
    P_screen_hi_cv: float = 0.05  # 5% uncertainty
    P_screen_lo_cv: float = 0.05  # 5% uncertainty
    T_amb_std_K: float = 3.0      # 3K absolute std
    sky_std: float = 0.10         # 0.1 absolute std
    
    # 老化参数不确定性 (若启用)
    k_Q_cv: float = 0.30
    k_R_cv: float = 0.30
    
    # 仿真配置
    t_max: float = 12 * 3600
    dt_output: float = 60.0


@dataclass
class MCSample:
    """单次蒙特卡洛采样参数"""
    R00: float
    tau_tail: float
    P_screen_hi: float
    P_screen_lo: float
    T_amb: float
    sky: float
    k_Q: Optional[float] = None
    k_R: Optional[float] = None


@dataclass
class MCResult:
    """蒙特卡洛结果"""
    scenario: str
    n_samples: int
    TTE_samples: np.ndarray
    
    # 统计量
    TTE_mean: float = field(init=False)
    TTE_std: float = field(init=False)
    TTE_p5: float = field(init=False)
    TTE_p25: float = field(init=False)
    TTE_p50: float = field(init=False)
    TTE_p75: float = field(init=False)
    TTE_p95: float = field(init=False)
    
    def __post_init__(self):
        arr = self.TTE_samples
        self.TTE_mean = np.mean(arr)
        self.TTE_std = np.std(arr)
        self.TTE_p5 = np.percentile(arr, 5)
        self.TTE_p25 = np.percentile(arr, 25)
        self.TTE_p50 = np.percentile(arr, 50)
        self.TTE_p75 = np.percentile(arr, 75)
        self.TTE_p95 = np.percentile(arr, 95)
    
    def to_summary_dict(self) -> Dict:
        return {
            'scenario': self.scenario,
            'n_samples': self.n_samples,
            'TTE_mean_h': self.TTE_mean / 3600,
            'TTE_std_h': self.TTE_std / 3600,
            'TTE_p5_h': self.TTE_p5 / 3600,
            'TTE_p25_h': self.TTE_p25 / 3600,
            'TTE_p50_h': self.TTE_p50 / 3600,
            'TTE_p75_h': self.TTE_p75 / 3600,
            'TTE_p95_h': self.TTE_p95 / 3600,
        }


def _generate_samples(mc_config: MCConfig,
                      base_bp: BatteryParams,
                      base_lp: LoadParams,
                      include_aging: bool = False) -> List[MCSample]:
    """生成蒙特卡洛采样"""
    rng = np.random.default_rng(mc_config.seed)
    n = mc_config.n_samples
    
    # 基准值（修正属性名）
    R00_base = base_bp.R0_base
    tau_tail_base = base_lp.tau_tail
    P_hi_base = base_lp.P_comp_hi
    P_lo_base = base_lp.P_comp_lo
    T_amb_base = 298.15
    sky_base = 0.8
    
    samples = []
    for i in range(n):
        # 正态采样，裁剪到合理范围
        R00 = max(0.05, rng.normal(R00_base, R00_base * mc_config.R00_cv))
        tau_tail = max(1.0, rng.normal(tau_tail_base, tau_tail_base * mc_config.tau_tail_cv))
        P_hi = max(0.5, rng.normal(P_hi_base, P_hi_base * mc_config.P_screen_hi_cv))
        P_lo = max(0.1, rng.normal(P_lo_base, P_lo_base * mc_config.P_screen_lo_cv))
        T_amb = rng.normal(T_amb_base, mc_config.T_amb_std_K)
        T_amb = np.clip(T_amb, 268.15, 328.15)  # -5°C to 55°C
        sky = np.clip(rng.normal(sky_base, mc_config.sky_std), 0.1, 1.0)
        
        # 老化参数（修正属性名）
        k_Q, k_R = None, None
        if include_aging:
            k_Q_base = base_bp.k_cyc_Q
            k_R_base = base_bp.k_cyc_R
            k_Q = max(1e-8, rng.normal(k_Q_base, k_Q_base * mc_config.k_Q_cv))
            k_R = max(1e-8, rng.normal(k_R_base, k_R_base * mc_config.k_R_cv))
        
        samples.append(MCSample(
            R00=R00,
            tau_tail=tau_tail,
            P_screen_hi=P_hi,
            P_screen_lo=P_lo,
            T_amb=T_amb,
            sky=sky,
            k_Q=k_Q,
            k_R=k_R
        ))
    
    return samples


def _run_single_sample(args: Tuple) -> float:
    """
    运行单次蒙特卡洛采样（用于多进程）
    返回 TTE (seconds)
    """
    sample, scenario_name, mc_config, include_aging = args
    
    # 构建参数（使用正确的属性名）
    bp = BatteryParams(
        R0_base=sample.R00
    )
    
    lp = LoadParams(
        tau_tail=sample.tau_tail,
        P_comp_hi=sample.P_screen_hi,
        P_comp_lo=sample.P_screen_lo
    )
    
    scenario = get_scenario(scenario_name)
    
    # 修改 sky
    inputs = LoadInputs(
        brightness=scenario.brightness,
        d_comp=scenario.d_comp,
        u_tx=scenario.u_tx,
        gps_on=scenario.gps_on,
        f_loc=scenario.f_loc,
        sky=sample.sky,
        d_bg=scenario.d_bg,
        network_mode=scenario.network_mode
    )
    
    config = SimConfig(
        t_max=mc_config.t_max,
        dt_output=mc_config.dt_output,
        T_amb=sample.T_amb,
        T_0=sample.T_amb,
        enable_aging=include_aging
    )
    
    try:
        sim = BatterySimulator(bp, lp, inputs, config)
        result = sim.run()
        return result.TTE
    except Exception as e:
        print(f"仿真失败: {e}")
        return np.nan


def run_monte_carlo(scenario_name: str = "gaming",
                    mc_config: MCConfig = None,
                    include_aging: bool = False,
                    n_workers: int = None,
                    output_dir: str = "results") -> MCResult:
    """
    运行蒙特卡洛仿真
    """
    if mc_config is None:
        mc_config = MCConfig()
    
    if n_workers is None:
        n_workers = max(1, multiprocessing.cpu_count() - 1)
    
    print(f"\n蒙特卡洛分析: {scenario_name}")
    print(f"  样本数: {mc_config.n_samples}")
    print(f"  并行进程数: {n_workers}")
    print(f"  老化模块: {'启用' if include_aging else '禁用'}")
    
    # 生成采样
    base_bp = BatteryParams()
    base_lp = LoadParams()
    samples = _generate_samples(mc_config, base_bp, base_lp, include_aging)
    
    # 准备参数
    args_list = [(s, scenario_name, mc_config, include_aging) for s in samples]
    
    # 使用线程池并行运行（避免多进程序列化问题）
    from concurrent.futures import ThreadPoolExecutor
    
    TTE_list = []
    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        futures = [executor.submit(_run_single_sample, args) for args in args_list]
        for i, future in enumerate(futures):
            if (i + 1) % 50 == 0 or i == 0:
                print(f"  进度: {i+1}/{mc_config.n_samples}")
            try:
                tte = future.result(timeout=300)  # 5分钟超时
                TTE_list.append(tte)
            except Exception as e:
                print(f"  样本 {i} 失败: {e}")
                TTE_list.append(np.nan)
    
    TTE_array = np.array(TTE_list)
    
    # 移除 NaN
    valid_mask = ~np.isnan(TTE_array)
    TTE_valid = TTE_array[valid_mask]
    
    print(f"  有效样本: {len(TTE_valid)}/{mc_config.n_samples}")
    
    result = MCResult(
        scenario=scenario_name,
        n_samples=len(TTE_valid),
        TTE_samples=TTE_valid
    )
    
    # 保存详细结果
    os.makedirs(output_dir, exist_ok=True)
    
    detail_df = pd.DataFrame({
        'sample_id': np.arange(len(samples)),
        'R00': [s.R00 for s in samples],
        'tau_tail': [s.tau_tail for s in samples],
        'P_screen_hi': [s.P_screen_hi for s in samples],
        'P_screen_lo': [s.P_screen_lo for s in samples],
        'T_amb_K': [s.T_amb for s in samples],
        'sky': [s.sky for s in samples],
        'TTE_s': TTE_array,
        'TTE_h': TTE_array / 3600
    })
    detail_df.to_csv(os.path.join(output_dir, f"monte_carlo_{scenario_name}.csv"),
                     index=False, encoding='utf-8-sig')
    
    return result


def run_monte_carlo_all_scenarios(mc_config: MCConfig = None,
                                   include_aging: bool = False,
                                   output_dir: str = "results") -> Dict[str, MCResult]:
    """
    对所有场景运行蒙特卡洛
    """
    scenarios = ["standby", "video", "navigation", "gaming"]
    results = {}
    
    for scenario_name in scenarios:
        result = run_monte_carlo(
            scenario_name=scenario_name,
            mc_config=mc_config,
            include_aging=include_aging,
            output_dir=output_dir
        )
        results[scenario_name] = result
    
    # 保存汇总
    summary_rows = [r.to_summary_dict() for r in results.values()]
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(output_dir, "monte_carlo_summary.csv"),
                      index=False, encoding='utf-8-sig')
    
    print(f"\n汇总已保存到 {output_dir}/monte_carlo_summary.csv")
    
    return results


if __name__ == "__main__":
    # 默认配置（200 样本）
    mc_config = MCConfig(n_samples=200, seed=42)
    
    results = run_monte_carlo_all_scenarios(mc_config, include_aging=False)
    
    print("\n" + "="*60)
    print("蒙特卡洛结果摘要")
    print("="*60)
    
    for name, res in results.items():
        print(f"\n{name}:")
        print(f"  TTE mean: {res.TTE_mean/3600:.2f} h")
        print(f"  TTE std:  {res.TTE_std/3600:.2f} h")
        print(f"  TTE 5%-95%: [{res.TTE_p5/3600:.2f}, {res.TTE_p95/3600:.2f}] h")
