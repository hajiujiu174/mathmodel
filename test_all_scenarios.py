"""测试所有场景"""
from scenarios import SCENARIO_A, SCENARIO_B, SCENARIO_C, SCENARIO_D, SCENARIO_E
from simulate import BatterySimulator, SimConfig
from battery_model import BatteryParams
from load_model import LoadParams

def main():
    bp = BatteryParams()
    lp = LoadParams()

    print('='*80)
    print('全场景仿真测试（库仑守恒容量模型）')
    print('='*80)

    scenarios = [
        ('A', SCENARIO_A, 298.15, '纯待机'),
        ('B', SCENARIO_B, 298.15, '日常循环'),
        ('C', SCENARIO_C, 298.15, '极限高负载'),
        ('D', SCENARIO_D, 298.15, '导航（纯户外）'),
        ('E', SCENARIO_E, 273.15, '低温使用（0°C）'),
    ]

    print(f"\n场景    描述                  T_amb     TTE(h)     P_avg(W)   终止原因")
    print('-'*80)

    results = {}
    for name, scene, T_amb, desc in scenarios:
        inputs = scene.to_load_inputs()
        config = SimConfig(t_max=48*3600, dt_output=60.0, T_amb=T_amb, T_0=T_amb)
        sim = BatterySimulator(bp, lp, inputs, config)
        result = sim.run()
        
        tte_h = result.TTE / 3600
        P_avg = result.P_use_avg.mean()
        T_C = T_amb - 273.15
        
        print(f"{name:<7} {desc:<20} {T_C:>5.0f}C    {tte_h:<10.2f} {P_avg:<10.3f} {result.terminate_reason}")
        
        results[name] = {
            'TTE_h': tte_h,
            'P_avg': P_avg,
            'P_scr': result.P_scr.mean(),
            'P_comp': result.P_comp.mean(),
            'P_net': result.P_net.mean(),
            'P_gps': result.P_gps.mean(),
            'P_bg': result.P_bg.mean(),
        }
        
        # 保存结果
        result.save_csv(f'results/scenario_{name.lower()}_results.csv')

    print('-'*80)

    # 功率分解
    print(f"\n【功率分解详情】")
    print(f"场景    P_scr      P_comp     P_net      P_gps      P_bg")
    print('-'*70)
    for name in ['A', 'B', 'C', 'D', 'E']:
        r = results[name]
        print(f"{name:<7} {r['P_scr']:<10.3f} {r['P_comp']:<10.3f} {r['P_net']:<10.3f} {r['P_gps']:<10.3f} {r['P_bg']:<10.3f}")

    print('\n' + '='*80)
    print('所有结果已保存到 results/ 目录')
    print('='*80)

if __name__ == '__main__':
    main()
