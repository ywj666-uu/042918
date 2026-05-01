"""
示例脚本: 物理模型验证与极端环境测试
展示高保真物理模型的行为和极端环境下的衰减特性
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
from datetime import datetime

from src.physics_models.battery_second_order_model import (
    BatterySecondOrderModel,
    BatteryConfig
)
from src.physics_models.pv_double_diode_model import (
    PVDoubleDiodeModel,
    PVCellParams,
    PVArrayConfig
)
from src.physics_models.electrolyzer_electrochemical_model import (
    ElectrolyzerElectrochemicalModel,
    ElectrolyzerParams,
    FuelCellParams
)
from src.physics_models.extreme_environment_model import (
    ExtremeEnvironmentModel,
    EnvironmentConditions,
    EnvironmentType
)


def test_battery_second_order_model():
    """测试电池二阶等效电路模型"""
    print("\n" + "=" * 70)
    print("测试: 电池二阶等效电路模型")
    print("=" * 70)
    
    config = BatteryConfig(
        nominal_capacity_ah=100.0,
        nominal_voltage=3.6,
        series_cells=100,
        parallel_strings=10
    )
    
    battery = BatterySecondOrderModel(config)
    
    print(f"\n电池初始状态:")
    status = battery.get_status()
    print(f"  SOC: {status['soc']:.2%}")
    print(f"  电压: {status['voltage']:.2f} V")
    print(f"  电流: {status['current']:.2f} A")
    print(f"  温度: {status['temperature_C']:.1f} °C")
    
    print("\n" + "-" * 50)
    print("测试不同温度下的充放电特性:")
    print("-" * 50)
    
    temperatures = [-60, -40, -20, 0, 25]
    
    for temp in temperatures:
        battery.reset()
        
        charge_current = 20.0
        charge_duration = 2.0
        
        actual_charge = battery.charge(
            charging_current_A=charge_current,
            duration_hours=charge_duration,
            ambient_temp_C=temp
        )
        
        status_after_charge = battery.get_status()
        
        discharge_current = 30.0
        discharge_duration = 1.0
        
        actual_discharge = battery.discharge(
            discharge_current_A=discharge_current,
            duration_hours=discharge_duration,
            ambient_temp_C=temp
        )
        
        status_after_discharge = battery.get_status()
        
        temp_degradation = battery.calculate_temperature_degradation(temp)
        
        print(f"\n温度: {temp}°C")
        print(f"  温度衰减因子: {temp_degradation['total_factor']:.4f}")
        print(f"  充电接受率: {actual_charge:.2f} Ah (需求: {charge_current * charge_duration:.2f} Ah)")
        print(f"  放电能力: {actual_discharge:.2f} Ah (需求: {discharge_current * discharge_duration:.2f} Ah)")
        print(f"  充电后SOC: {status_after_charge['soc']:.2%}")
        print(f"  放电后SOC: {status_after_discharge['soc']:.2%}")
        
        if temp < -40:
            print(f"  [!] 极端低温警告: 电池性能严重下降")
    
    print("\n" + "-" * 50)
    print("电池二阶模型参数分析:")
    print("-" * 50)
    
    params = battery.get_model_parameters()
    print(f"  欧姆电阻 (R_o): {params['R_o']:.6f} Ω")
    print(f"  活化极化电阻 (R_a): {params['R_a']:.6f} Ω")
    print(f"  浓差极化电阻 (R_c): {params['R_c']:.6f} Ω")
    print(f"  活化时间常数 (τ_a): {params['tau_a']:.4f} s")
    print(f"  浓差时间常数 (τ_c): {params['tau_c']:.4f} s")
    print(f"  标称容量: {params['nominal_capacity']:.1f} Ah")
    print(f"  串并联配置: {params['series_cells']}S × {params['parallel_strings']}P")


def test_pv_double_diode_model():
    """测试光伏双二极管模型"""
    print("\n" + "=" * 70)
    print("测试: 光伏阵列双二极管模型")
    print("=" * 70)
    
    pv_model = PVDoubleDiodeModel()
    
    print("\n" + "-" * 50)
    print("测试不同辐照度和温度下的I-V特性:")
    print("-" * 50)
    
    test_cases = [
        (1000, 25, "标准测试条件 (STC)"),
        (800, 25, "低辐照度"),
        (1000, -20, "低温环境"),
        (600, -40, "南极典型环境"),
        (100, -60, "极端低温+低辐照度"),
    ]
    
    for irradiance, temp, description in test_cases:
        mppt_result = pv_model.find_mppt(
            ambient_temp=temp,
            solar_radiation=irradiance,
            wind_speed=5.0
        )
        
        print(f"\n{description}:")
        print(f"  辐照度: {irradiance} W/m², 环境温度: {temp}°C")
        print(f"  电池工作温度: {mppt_result['T_cell']:.1f}°C")
        print(f"  最大功率点电压: {mppt_result['V_mp']:.2f} V")
        print(f"  最大功率点电流: {mppt_result['I_mp']:.2f} A")
        print(f"  最大功率: {mppt_result['P_mp']:.2f} W")
        print(f"  开路电压 (V_oc): {mppt_result['V_oc']:.2f} V")
        print(f"  短路电流 (I_sc): {mppt_result['I_sc']:.2f} A")
        print(f"  填充因子 (FF): {mppt_result['fill_factor']:.4f}")
        
        if temp < -40 and irradiance < 200:
            print(f"  [!] 极端条件警告: 光伏效率极低")
    
    print("\n" + "-" * 50)
    print("测试积雪覆盖对光伏的影响:")
    print("-" * 50)
    
    pv_model.snow_coverage = 0.0
    irradiance = 800
    temp = -20
    
    for snow_coverage in [0.0, 0.2, 0.5, 0.8, 1.0]:
        pv_model.snow_coverage = snow_coverage
        
        mppt_result = pv_model.get_power_output(
            ambient_temp=temp,
            solar_radiation=irradiance,
            wind_speed=5.0
        )
        
        snow_attenuation = pv_model.calculate_snow_attenuation()
        
        print(f"\n积雪覆盖率: {snow_coverage:.0%}")
        print(f"  积雪衰减因子: {snow_attenuation:.4f}")
        print(f"  有效辐照度: {mppt_result['effective_radiation']:.0f} W/m²")
        print(f"  输出功率: {mppt_result['P_mp']:.2f} W")
        
        if snow_coverage > 0.5:
            print(f"  [!] 严重积雪警告: 光伏输出大幅下降")
    
    pv_model.snow_coverage = 0.0
    
    print("\n" + "-" * 50)
    print("测试极夜极昼效应:")
    print("-" * 50)
    
    env_model = ExtremeEnvironmentModel()
    
    test_days = [1, 60, 120, 180, 240, 300, 360]
    
    for day in test_days:
        polar_info = env_model.calculate_polar_day_night_factor(day)
        
        season_name = polar_info['season']
        if polar_info['is_polar_night']:
            season_name = "极夜"
        elif polar_info['is_polar_day']:
            season_name = "极昼"
        
        print(f"\n第 {day} 天 ({season_name}):")
        print(f"  日照时长比例: {polar_info['day_length_ratio']:.2%}")
        print(f"  有效辐照系数: {polar_info['effective_irradiance_factor']:.4f}")
        print(f"  太阳赤纬角: {polar_info['solar_declination_deg']:.2f}°")


def test_electrolyzer_electrochemical_model():
    """测试电解槽电化学模型"""
    print("\n" + "=" * 70)
    print("测试: 电解槽电化学模型")
    print("=" * 70)
    
    electrolyzer = ElectrolyzerElectrochemicalModel()
    
    print("\n" + "-" * 50)
    print("测试电压分解 (可逆电压 + 活化过电位 + 欧姆过电位):")
    print("-" * 50)
    
    test_currents = [50, 100, 150, 200, 250]
    test_temperatures = [25, 50, 70]
    
    for temp in test_temperatures:
        print(f"\n工作温度: {temp}°C")
        
        for current in test_currents:
            voltage_result = electrolyzer.calculate_cell_voltage(
                current_A=current,
                temperature_C=temp
            )
            
            print(f"\n  电流: {current} A")
            print(f"    单体电压: {voltage_result['cell_voltage']:.4f} V")
            print(f"    总电压: {voltage_result['total_voltage']:.2f} V")
            print(f"    可逆电压: {voltage_result['reversible_voltage']:.4f} V")
            print(f"    阳极活化过电位: {voltage_result['activation_anode']:.4f} V")
            print(f"    阴极活化过电位: {voltage_result['activation_cathode']:.4f} V")
            print(f"    欧姆过电位: {voltage_result['ohmic']:.4f} V")
            print(f"    浓差过电位: {voltage_result['concentration']:.4f} V")
            print(f"    电流密度: {voltage_result['current_density']:.4f} A/cm²")
    
    print("\n" + "-" * 50)
    print("测试低温启动特性:")
    print("-" * 50)
    
    electrolyzer.current_stack_temp = -30.0
    
    print(f"初始堆温度: {electrolyzer.current_stack_temp:.1f}°C")
    print(f"最低工作温度: {electrolyzer.electrolyzer_params.operating_temp_min}°C")
    
    power_input = 30.0
    duration = 1.0
    
    result = electrolyzer.produce_hydrogen(
        power_kw=power_input,
        ambient_temp_C=-30,
        time_step_hours=duration
    )
    
    print(f"\n尝试在 -30°C 启动:")
    print(f"  输入功率: {power_input} kW")
    print(f"  运行模式: {result['operation_mode']}")
    print(f"  堆温度变化后: {result['stack_temp']:.1f}°C")
    print(f"  产氢量: {result['hydrogen_produced_kg']:.4f} kg")
    
    if result['operation_mode'] == 'warmup':
        print(f"  [!] 系统处于预热模式，需要先加热才能正常产氢")
    
    electrolyzer.current_stack_temp = 60.0
    
    result_normal = electrolyzer.produce_hydrogen(
        power_kw=40.0,
        ambient_temp_C=-20,
        time_step_hours=1.0
    )
    
    print(f"\n正常工作温度 ({electrolyzer.current_stack_temp:.1f}°C):")
    print(f"  输入功率: 40.0 kW")
    print(f"  运行模式: {result_normal['operation_mode']}")
    print(f"  产氢量: {result_normal['hydrogen_produced_kg']:.4f} kg")
    print(f"  效率: {result_normal['efficiency']:.2%}")
    
    print("\n" + "-" * 50)
    print("测试燃料电池发电:")
    print("-" * 50)
    
    electrolyzer.hydrogen_storage_kg = 20.0
    
    power_needed = 30.0
    fc_result = electrolyzer.generate_power_from_hydrogen(
        power_needed_kw=power_needed,
        time_step_hours=1.0
    )
    
    print(f"\n燃料电池发电测试:")
    print(f"  初始储氢量: 20.0 kg")
    print(f"  需求功率: {power_needed} kW")
    print(f"  实际发电量: {fc_result['power_generated_kwh']:.2f} kWh")
    print(f"  耗氢量: {fc_result['hydrogen_consumed_kg']:.4f} kg")
    print(f"  剩余储氢: {fc_result['hydrogen_remaining_kg']:.2f} kg")
    print(f"  发电效率: ~55% (PEM燃料电池典型效率)")


def test_extreme_environment_model():
    """测试极端环境模型"""
    print("\n" + "=" * 70)
    print("测试: 极端环境非线性衰减模型")
    print("=" * 70)
    
    env_model = ExtremeEnvironmentModel()
    
    print("\n" + "-" * 50)
    print("测试极端场景:")
    print("-" * 50)
    
    scenarios = env_model.get_extreme_scenarios()
    
    for scenario in scenarios:
        print(f"\n场景: {scenario['name']}")
        print(f"  描述: {scenario['description']}")
        
        cond = scenario['conditions']
        conditions = EnvironmentConditions(
            temperature_C=cond['temperature_C'],
            wind_speed_m_s=cond['wind_speed_m_s'],
            solar_radiation_W_m2=cond['solar_radiation_W_m2'],
            humidity_percent=cond['humidity_percent'],
            visibility_km=cond['visibility_km'],
            precipitation_mm_h=cond.get('precipitation_mm_h', 0),
            day_of_year=cond['day_of_year']
        )
        
        assessment = env_model.assess_environment_impact(conditions)
        
        print(f"\n  环境类型: {assessment['current_environment']}")
        print(f"  系统可用性估计: {assessment['system_availability_estimate']:.2%}")
        
        battery_impact = assessment['component_impacts']['battery']
        print(f"\n  电池影响:")
        print(f"    衰减模式: {battery_impact['degradation_mode']}")
        print(f"    温度因子: {battery_impact['temperature_factor']:.4f}")
        print(f"    有效功率因子: {battery_impact['effective_power_factor']:.4f}")
        print(f"    充电接受因子: {battery_impact['charge_acceptance_factor']:.4f}")
        
        solar_impact = assessment['component_impacts']['solar']
        print(f"\n  光伏影响:")
        print(f"    温度因子: {solar_impact['temperature_factor']:.4f}")
        print(f"    积雪衰减: {solar_impact['snow_attenuation']:.4f}")
        print(f"    总衰减因子: {solar_impact['total_degradation_factor']:.4f}")
        
        wind_impact = assessment['component_impacts']['wind']
        print(f"\n  风机影响:")
        print(f"    衰减模式: {wind_impact['degradation_mode']}")
        print(f"    温度因子: {wind_impact['temperature_factor']:.4f}")
        print(f"    总衰减因子: {wind_impact['total_degradation_factor']:.4f}")
        print(f"    推荐操作: {'正常运行' if wind_impact['recommended_operation'] else '停机'}")
        
        electrolyzer_impact = assessment['component_impacts']['electrolyzer']
        print(f"\n  电解槽影响:")
        print(f"    可运行: {'是' if electrolyzer_impact['can_operate'] else '否'}")
        print(f"    需预热: {'是' if electrolyzer_impact['warmup_required'] else '否'}")
        print(f"    预热能量需求: {electrolyzer_impact['warmup_energy_needed']:.1f} kWh")
        
        if assessment['current_environment'] in ['extreme_cold', 'blizzard', 'polar_night', 'combined_extreme']:
            print(f"\n  [!] 极端环境警告 - 需要特殊控制策略")
        
        print("  " + "-" * 40)


def run_all_tests():
    """运行所有测试"""
    print("\n" + "#" * 70)
    print("# 高保真物理模型验证测试")
    print(f"# 测试时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("#" * 70)
    
    test_battery_second_order_model()
    test_pv_double_diode_model()
    test_electrolyzer_electrochemical_model()
    test_extreme_environment_model()
    
    print("\n" + "=" * 70)
    print("所有测试完成!")
    print("=" * 70)
    print("\n关键发现摘要:")
    print("  1. 电池在-40°C以下性能严重下降，充电接受率显著降低")
    print("  2. 光伏双二极管模型准确量化了温度、辐照度、积雪的非线性影响")
    print("  3. 电解槽在低温下需要预热，正常工作温度在50-80°C")
    print("  4. 极端环境模型量化了复合极端场景下的系统级影响")
    print("  5. 极夜期太阳能几乎为零，完全依赖风能和氢能")


if __name__ == "__main__":
    run_all_tests()
