"""
示例脚本1: 基础微电网仿真
演示如何加载数据、设置微电网并运行基本仿真
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data_fusion.data_loader import DataLoader
from src.microgrid_sim.microgrid_scheduler import MicrogridScheduler, MicrogridConfig
from src.optimization.objective_functions import ObjectiveFunction


def basic_simulation_demo():
    """
    基础微电网仿真演示
    """
    print("=" * 60)
    print("南极秦岭站'风-光-氢'微电网系统 - 基础仿真演示")
    print("=" * 60)
    
    print("\n1. 加载多源数据...")
    data_loader = DataLoader()
    
    meteorological_data = data_loader.load_meteorological_data(
        start_date='2025-01-01',
        end_date='2025-01-07'
    )
    print(f"   气象数据: {len(meteorological_data)} 条记录")
    print(f"   时间范围: {meteorological_data.index[0]} 到 {meteorological_data.index[-1]}")
    
    consumption_data = data_loader.load_energy_consumption_data(
        start_date='2025-01-01',
        end_date='2025-01-07'
    )
    print(f"   能耗数据: {len(consumption_data)} 条记录")
    
    print("\n2. 配置微电网系统...")
    microgrid_config = MicrogridConfig(
        wind_power_capacity=100.0,
        solar_power_capacity=80.0,
        battery_capacity=200.0,
        hydrogen_storage_capacity=50.0,
        electrolyzer_power=50.0,
        fuel_cell_power=40.0
    )
    print(f"   风电装机: {microgrid_config.wind_power_capacity} kW")
    print(f"   光伏装机: {microgrid_config.solar_power_capacity} kW")
    print(f"   储能容量: {microgrid_config.battery_capacity} kWh")
    print(f"   储氢容量: {microgrid_config.hydrogen_storage_capacity} kg")
    
    print("\n3. 初始化微电网调度器...")
    scheduler = MicrogridScheduler(microgrid_config)
    
    print("\n4. 运行仿真...")
    results = scheduler.run_simulation(
        meteorological_df=meteorological_data,
        demand_df=consumption_data,
        time_step=1.0
    )
    print(f"   仿真完成，共 {len(results)} 个时间步")
    
    print("\n5. 分析仿真结果...")
    objective_func = ObjectiveFunction()
    evaluation = objective_func.evaluate_simulation_results(results)
    
    print("\n" + "-" * 60)
    print("仿真结果摘要:")
    print("-" * 60)
    
    summary = evaluation['summary']
    print(f"\n能源平衡:")
    print(f"  总可再生能源产出: {summary['total_renewable_kwh']:.2f} kWh")
    print(f"  总能源需求: {summary['total_demand_kwh']:.2f} kWh")
    print(f"  未满足需求: {summary['unmet_demand_kwh']:.2f} kWh")
    print(f"  停电次数: {summary['number_of_outages']} 次")
    
    print(f"\n性能指标:")
    print(f"  能源效率: {evaluation['energy_efficiency']:.4f} ({evaluation['energy_efficiency']*100:.2f}%)")
    print(f"  运营成本: ${evaluation['operational_cost']:.2f}")
    print(f"  可靠性得分: {evaluation['reliability']['reliability_score']:.4f}")
    print(f"  多目标综合得分: {evaluation['multi_objective_score']:.4f}")
    
    print(f"\n碳排放分析:")
    emissions = evaluation['emissions']
    print(f"  总碳排放: {emissions['total_emissions_kg_co2']:.2f} kg CO2")
    print(f"  排放强度: {emissions['emission_intensity_kg_co2_per_kwh']:.4f} kg CO2/kWh")
    print(f"  可再生能源比例: {emissions['renewable_energy_fraction']*100:.2f}%")
    
    print(f"\n可靠性指标:")
    reliability = evaluation['reliability']
    print(f"  供电可靠性: {reliability['availability']*100:.2f}%")
    print(f"  缺电概率: {reliability['loss_of_supply_probability']*100:.4f}%")
    
    print("\n" + "=" * 60)
    print("基础仿真演示完成!")
    print("=" * 60)
    
    return results, evaluation


if __name__ == "__main__":
    results, evaluation = basic_simulation_demo()
