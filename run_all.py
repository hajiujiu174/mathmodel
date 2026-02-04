"""
运行所有模块 v2.1

一键运行完整分析流程：
1. 数据审计（可选）
2. 模型校准（可选）
3. 仿真所有场景
4. 敏感性分析
5. 蒙特卡洛分析
6. 生成图表
"""

import os
import sys
from datetime import datetime
from pathlib import Path

# 确保模块可导入
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from battery_model import BatteryParams
from load_model import LoadParams
from scenarios import get_scenario, list_scenarios
from simulate import BatterySimulator, SimConfig


def run_all_scenarios(output_dir: str = "results") -> dict:
    """运行所有场景仿真"""
    os.makedirs(output_dir, exist_ok=True)
    
    bp = BatteryParams()
    lp = LoadParams()
    config = SimConfig(t_max=12 * 3600, dt_output=30.0)
    
    results = {}
    
    print("\n" + "="*60)
    print("场景仿真")
    print("="*60)
    
    for name in list_scenarios():
        print(f"\n运行场景: {name}")
        scenario = get_scenario(name)
        inputs = scenario.to_load_inputs()
        
        sim = BatterySimulator(bp, lp, inputs, config)
        result = sim.run()
        
        # 保存结果
        df = result.to_dataframe()
        csv_path = os.path.join(output_dir, f"{name}_results.csv")
        df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        
        results[name] = result.TTE / 3600
        print(f"  TTE: {result.TTE/3600:.2f} 小时")
        print(f"  结果已保存: {csv_path}")
    
    return results


def run_data_audit(output_dir: str = "reports") -> bool:
    """运行数据审计"""
    print("\n" + "="*60)
    print("数据审计")
    print("="*60)
    
    try:
        from data_audit import main as audit_main
        audit_main()
        print(f"  数据审计报告已保存到 {output_dir}/")
        return True
    except ImportError:
        print("  [跳过] data_audit.py 未找到")
        return False
    except Exception as e:
        print(f"  [警告] 数据审计失败: {e}")
        return False


def run_calibration(output_dir: str = "calibrated") -> bool:
    """运行模型校准"""
    print("\n" + "="*60)
    print("模型校准")
    print("="*60)
    
    try:
        from calibrate import main as calibrate_main
        battery_params, load_params, validation = calibrate_main()
        print(f"  校准参数已保存到 {output_dir}/")
        return True
    except ImportError:
        print("  [跳过] calibrate.py 未找到")
        return False
    except FileNotFoundError as e:
        print(f"  [跳过] 数据集未找到: {e}")
        return False
    except Exception as e:
        print(f"  [警告] 校准失败: {e}")
        return False


def run_sensitivity_analysis(output_dir: str = "results"):
    """运行敏感性分析"""
    print("\n" + "="*60)
    print("敏感性分析")
    print("="*60)
    from analysis import run_all_sensitivity_analyses
    return run_all_sensitivity_analyses(output_dir)


def run_monte_carlo_analysis(output_dir: str = "results", n_samples: int = 100,
                              include_aging: bool = False):
    """运行蒙特卡洛分析"""
    print("\n" + "="*60)
    print("蒙特卡洛分析")
    print("="*60)
    from monte_carlo import run_monte_carlo_all_scenarios, MCConfig
    mc_config = MCConfig(n_samples=n_samples)
    return run_monte_carlo_all_scenarios(mc_config, include_aging=include_aging,
                                          output_dir=output_dir)


def generate_plots(results_dir: str = "results", plots_dir: str = "plots"):
    """生成所有图表"""
    print("\n" + "="*60)
    print("生成图表")
    print("="*60)
    from plots import generate_all_plots
    generate_all_plots(results_dir, plots_dir)


def run_tests():
    """运行单元测试"""
    import subprocess
    print("\n" + "="*60)
    print("单元测试")
    print("="*60)
    
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/", "-v", "--tb=short"],
        cwd=os.path.dirname(os.path.abspath(__file__))
    )
    return result.returncode == 0


def main(include_audit: bool = False, include_calibration: bool = False,
         include_aging: bool = False, mc_samples: int = 200):
    """主入口
    
    Args:
        include_audit: 是否运行数据审计
        include_calibration: 是否运行模型校准
        include_aging: 是否启用老化模块
        mc_samples: 蓬特卡洛样本数（默认200）
    """
    print("="*60)
    print("智能手机电池放电模型 v2.1")
    print(f"运行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)
    
    output_dir = "results"
    plots_dir = "plots"
    
    # 0. 数据审计（可选）
    if include_audit:
        run_data_audit()
    
    # 1. 模型校准（可选）
    if include_calibration:
        run_calibration()
    
    # 2. 运行所有场景
    tte_results = run_all_scenarios(output_dir)
    
    print("\n" + "="*60)
    print("TTE 汇总")
    print("="*60)
    for name, tte in tte_results.items():
        print(f"  {name}: {tte:.2f} 小时")
    
    # 3. 敏感性分析
    print("\n开始敏感性分析...")
    run_sensitivity_analysis(output_dir)
    
    # 4. 蒙特卡洛分析
    print("\n开始蒙特卡洛分析...")
    run_monte_carlo_analysis(output_dir, n_samples=mc_samples, include_aging=include_aging)
    
    # 5. 生成图表
    print("\n生成图表...")
    generate_plots(output_dir, plots_dir)
    
    print("\n" + "="*60)
    print("全部完成！")
    print(f"结果目录: {os.path.abspath(output_dir)}")
    print(f"图表目录: {os.path.abspath(plots_dir)}")
    print("="*60)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="智能手机电池放电模型 v2.1")
    parser.add_argument("--test", action="store_true", help="仅运行测试")
    parser.add_argument("--quick", action="store_true", help="快速模式（跳过敏感性和蒙特卡洛）")
    parser.add_argument("--full", action="store_true", help="完整模式（包含数据审计和校准）")
    parser.add_argument("--audit", action="store_true", help="运行数据审计")
    parser.add_argument("--calibrate", action="store_true", help="运行模型校准")
    parser.add_argument("--aging", action="store_true", help="启用老化模块")
    parser.add_argument("--mc-samples", type=int, default=200, help="蓬特卡洛样本数（默认200）")
    args = parser.parse_args()
    
    if args.test:
        success = run_tests()
        sys.exit(0 if success else 1)
    elif args.quick:
        tte_results = run_all_scenarios()
        print("\n快速模式完成，跳过敏感性和蒙特卡洛分析")
    elif args.full:
        main(include_audit=True, include_calibration=True, 
             include_aging=args.aging, mc_samples=args.mc_samples)
    else:
        main(include_audit=args.audit, include_calibration=args.calibrate,
             include_aging=args.aging, mc_samples=args.mc_samples)
