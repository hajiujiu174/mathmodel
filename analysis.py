"""
敏感性分析模块 v2.1

分析关键参数对 TTE 的影响：
- 亮度缩放
- 网络模式
- tau_tail
- T_amb
- sky
- 老化参数（若启用）
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import os
from copy import deepcopy

from battery_model import BatteryParams
from load_model import LoadParams, LoadInputs, NetworkMode
from scenarios import get_scenario, list_scenarios, ScenarioConfig
from simulate import BatterySimulator, SimConfig, SimResult


@dataclass
class SensitivityResult:
    """敏感性分析结果"""
    parameter: str
    values: List[float]
    TTE_hours: List[float]
    scenario: str
    
    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame({
            'parameter': self.parameter,
            'value': self.values,
            'TTE_hours': self.TTE_hours,
            'scenario': self.scenario
        })


def run_brightness_sensitivity(scenario_name: str = "gaming",
                                brightness_factors: List[float] = None,
                                output_dir: str = "results") -> SensitivityResult:
    """
    亮度缩放敏感性分析
    """
    if brightness_factors is None:
        brightness_factors = [0.2, 0.4, 0.6, 0.8, 1.0]
    
    scenario_base = get_scenario(scenario_name)
    bp = BatteryParams()
    lp = LoadParams()
    config = SimConfig(t_max=12 * 3600, dt_output=30.0)
    
    TTE_list = []
    
    for factor in brightness_factors:
        print(f"  亮度因子: {factor:.1f}")
        
        # 创建缩放后的亮度函数
        original_brightness = scenario_base.brightness
        scaled_brightness = lambda t, f=factor, orig=original_brightness: f * orig(t)
        
        # 创建修改后的 LoadInputs
        inputs = LoadInputs(
            brightness=scaled_brightness,
            d_comp=scenario_base.d_comp,
            u_tx=scenario_base.u_tx,
            gps_on=scenario_base.gps_on,
            f_loc=scenario_base.f_loc,
            sky=scenario_base.sky,
            d_bg=scenario_base.d_bg,
            network_mode=scenario_base.network_mode
        )
        
        sim = BatterySimulator(bp, lp, inputs, config)
        result = sim.run()
        TTE_list.append(result.TTE / 3600)
    
    return SensitivityResult(
        parameter="brightness_factor",
        values=brightness_factors,
        TTE_hours=TTE_list,
        scenario=scenario_name
    )


def run_network_mode_sensitivity(scenario_name: str = "gaming",
                                  output_dir: str = "results") -> SensitivityResult:
    """
    网络模式敏感性分析
    """
    modes = [NetworkMode.WIFI, NetworkMode.LTE_4G, NetworkMode.NR_5G]
    mode_names = ["WiFi", "4G", "5G"]
    
    scenario_base = get_scenario(scenario_name)
    bp = BatteryParams()
    lp = LoadParams()
    config = SimConfig(t_max=12 * 3600, dt_output=30.0)
    
    TTE_list = []
    
    for mode, name in zip(modes, mode_names):
        print(f"  网络模式: {name}")
        
        inputs = scenario_base.to_load_inputs()
        inputs.network_mode = mode
        
        sim = BatterySimulator(bp, lp, inputs, config)
        result = sim.run()
        TTE_list.append(result.TTE / 3600)
    
    return SensitivityResult(
        parameter="network_mode",
        values=[0, 1, 2],  # 编码
        TTE_hours=TTE_list,
        scenario=scenario_name
    )


def run_tau_tail_sensitivity(scenario_name: str = "gaming",
                              tau_values: List[float] = None,
                              output_dir: str = "results") -> SensitivityResult:
    """
    tau_tail 敏感性分析
    """
    if tau_values is None:
        tau_values = [2.0, 5.0, 10.0, 15.0, 20.0]
    
    scenario_base = get_scenario(scenario_name)
    bp = BatteryParams()
    config = SimConfig(t_max=12 * 3600, dt_output=30.0)
    
    TTE_list = []
    
    for tau in tau_values:
        print(f"  tau_tail: {tau:.1f}s")
        
        lp = LoadParams(tau_tail=tau)
        inputs = scenario_base.to_load_inputs()
        
        sim = BatterySimulator(bp, lp, inputs, config)
        result = sim.run()
        TTE_list.append(result.TTE / 3600)
    
    return SensitivityResult(
        parameter="tau_tail",
        values=tau_values,
        TTE_hours=TTE_list,
        scenario=scenario_name
    )


def run_T_amb_sensitivity(scenario_name: str = "gaming",
                           T_values: List[float] = None,
                           output_dir: str = "results") -> SensitivityResult:
    """
    环境温度敏感性分析
    """
    if T_values is None:
        T_values = [273.15, 283.15, 298.15, 308.15, 318.15]  # 0, 10, 25, 35, 45°C
    
    scenario_base = get_scenario(scenario_name)
    bp = BatteryParams()
    lp = LoadParams()
    
    TTE_list = []
    
    for T_amb in T_values:
        T_celsius = T_amb - 273.15
        print(f"  T_amb: {T_celsius:.0f}°C")
        
        config = SimConfig(t_max=12 * 3600, dt_output=30.0, T_amb=T_amb, T_0=T_amb)
        inputs = scenario_base.to_load_inputs()
        
        sim = BatterySimulator(bp, lp, inputs, config)
        result = sim.run()
        TTE_list.append(result.TTE / 3600)
    
    return SensitivityResult(
        parameter="T_amb_celsius",
        values=[T - 273.15 for T in T_values],
        TTE_hours=TTE_list,
        scenario=scenario_name
    )


def run_sky_sensitivity(scenario_name: str = "navigation",
                         sky_values: List[float] = None,
                         output_dir: str = "results") -> SensitivityResult:
    """
    天空可见度敏感性分析（仅对导航场景有意义）
    """
    if sky_values is None:
        sky_values = [0.2, 0.4, 0.6, 0.8, 1.0]
    
    scenario_base = get_scenario(scenario_name)
    bp = BatteryParams()
    lp = LoadParams()
    config = SimConfig(t_max=8 * 3600, dt_output=30.0)
    
    TTE_list = []
    
    for sky in sky_values:
        print(f"  sky: {sky:.1f}")
        
        inputs = LoadInputs(
            brightness=scenario_base.brightness,
            d_comp=scenario_base.d_comp,
            u_tx=scenario_base.u_tx,
            gps_on=scenario_base.gps_on,
            f_loc=scenario_base.f_loc,
            sky=sky,
            d_bg=scenario_base.d_bg,
            network_mode=scenario_base.network_mode
        )
        
        sim = BatterySimulator(bp, lp, inputs, config)
        result = sim.run()
        TTE_list.append(result.TTE / 3600)
    
    return SensitivityResult(
        parameter="sky",
        values=sky_values,
        TTE_hours=TTE_list,
        scenario=scenario_name
    )


def run_all_sensitivity_analyses(output_dir: str = "results") -> Dict[str, SensitivityResult]:
    """
    运行所有敏感性分析
    """
    os.makedirs(output_dir, exist_ok=True)
    
    results = {}
    
    print("\n" + "="*50)
    print("亮度敏感性分析 (Gaming)")
    print("="*50)
    results['brightness'] = run_brightness_sensitivity("gaming", output_dir=output_dir)
    
    print("\n" + "="*50)
    print("网络模式敏感性分析 (Gaming)")
    print("="*50)
    results['network_mode'] = run_network_mode_sensitivity("gaming", output_dir=output_dir)
    
    print("\n" + "="*50)
    print("tau_tail 敏感性分析 (Gaming)")
    print("="*50)
    results['tau_tail'] = run_tau_tail_sensitivity("gaming", output_dir=output_dir)
    
    print("\n" + "="*50)
    print("环境温度敏感性分析 (Gaming)")
    print("="*50)
    results['T_amb'] = run_T_amb_sensitivity("gaming", output_dir=output_dir)
    
    print("\n" + "="*50)
    print("天空可见度敏感性分析 (Navigation)")
    print("="*50)
    results['sky'] = run_sky_sensitivity("navigation", output_dir=output_dir)
    
    # 保存汇总
    all_dfs = []
    for name, res in results.items():
        df = res.to_dataframe()
        all_dfs.append(df)
    
    combined_df = pd.concat(all_dfs, ignore_index=True)
    combined_df.to_csv(os.path.join(output_dir, "sensitivity_analysis.csv"),
                       index=False, encoding='utf-8-sig')
    
    print(f"\n结果已保存到 {output_dir}/sensitivity_analysis.csv")
    
    return results


if __name__ == "__main__":
    results = run_all_sensitivity_analyses()
    
    print("\n" + "="*50)
    print("敏感性分析摘要")
    print("="*50)
    
    for name, res in results.items():
        print(f"\n{res.parameter} ({res.scenario}):")
        for v, tte in zip(res.values, res.TTE_hours):
            print(f"  {v} -> TTE = {tte:.2f} h")
