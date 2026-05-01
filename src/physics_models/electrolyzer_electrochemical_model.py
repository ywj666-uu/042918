"""
电解槽电化学模型
基于热力学和电化学原理的高精度模型，考虑温度、压力、电流密度等因素
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, Optional, Tuple


@dataclass
class ElectrolyzerParams:
    """电解槽参数（典型PEM电解槽）"""
    rated_power_kw: float = 50.0
    rated_current_A: float = 250.0
    rated_voltage_V: float = 200.0
    operating_temp_min: float = 50.0
    operating_temp_max: float = 80.0
    operating_pressure_bar: float = 30.0
    
    cell_count: int = 100
    electrode_area_cm2: float = 1000.0
    
    faraday_constant: float = 96485.3321
    gas_constant: float = 8.314
    
    anode_exchange_current_density: float = 1e-7
    cathode_exchange_current_density: float = 1e-3
    anode_transfer_coeff: float = 0.5
    cathode_transfer_coeff: float = 0.5
    
    membrane_conductivity: float = 0.1
    membrane_thickness_cm: float = 0.018
    
    ohmic_resistance_ohm: float = 0.0002
    num_cells: int = 100


@dataclass
class FuelCellParams:
    """燃料电池参数（典型PEM燃料电池）"""
    rated_power_kw: float = 40.0
    rated_current_A: float = 200.0
    rated_voltage_V: float = 200.0
    operating_temp_min: float = 60.0
    operating_temp_max: float = 90.0
    
    cell_count: int = 100
    electrode_area_cm2: float = 800.0
    
    faraday_constant: float = 96485.3321
    gas_constant: float = 8.314
    
    exchange_current_density: float = 1e-4
    transfer_coeff: float = 0.5
    ohmic_resistance_ohm: float = 0.00025


class ElectrolyzerElectrochemicalModel:
    """
    电解槽电化学模型
    
    电解水反应: 2H₂O → 2H₂ + O₂
    
    模型考虑：
    1. 可逆电压（能斯特方程）
    2. 活化过电位（巴特勒-沃尔默方程）
    3. 欧姆过电位
    4. 浓度过电位
    5. 温度依赖性
    6. 压力依赖性
    7. 南极低温启动特性
    """
    
    HHV_25C = 285.84
    LHV_25C = 241.83
    
    def __init__(self,
                 electrolyzer_params: Optional[ElectrolyzerParams] = None,
                 fuel_cell_params: Optional[FuelCellParams] = None):
        self.electrolyzer_params = electrolyzer_params or ElectrolyzerParams()
        self.fuel_cell_params = fuel_cell_params or FuelCellParams()
        
        self.current_stack_temp = 25.0
        self.is_operating = False
        self.operation_mode = 'idle'
        
        self.hydrogen_storage_kg = 0.0
        self.hydrogen_storage_max_kg = 50.0
        
        self.efficiency_history = []
        self.energy_consumed_total = 0.0
        self.hydrogen_produced_total = 0.0

    def calculate_reversible_voltage(self,
                                       temperature_C: float,
                                       pressure_bar: float = 30.0) -> float:
        """
        计算可逆电压（能斯特方程）
        
        参数:
            temperature_C: 温度 (°C)
            pressure_bar: 压力 (bar)
            
        返回:
            可逆电压 (V)
        """
        T = temperature_C + 273.15
        p = pressure_bar
        
        delta_H = self.HHV_25C * 1000
        delta_S = -163.2
        
        if T > 298.15:
            delta_H += 50.0 * (T - 298.15)
            delta_S += 0.1 * (T - 298.15)
        
        E_0 = (-delta_H + T * delta_S) / (2 * self.electrolyzer_params.faraday_constant)
        
        R = self.electrolyzer_params.gas_constant
        F = self.electrolyzer_params.faraday_constant
        
        nernst_correction = (R * T) / (2 * F) * np.log(p / 1.0)
        
        E_rev = E_0 + nernst_correction
        
        return max(1.2, E_rev)

    def calculate_activation_overpotential(self,
                                             current_density: float,
                                             temperature_C: float,
                                             is_anode: bool = True) -> float:
        """
        计算活化过电位（巴特勒-沃尔默方程简化形式，塔菲尔方程）
        
        参数:
            current_density: 电流密度 (A/cm²)
            temperature_C: 温度 (°C)
            is_anode: 是否为阳极
            
        返回:
            活化过电位 (V)
        """
        p = self.electrolyzer_params
        T = temperature_C + 273.15
        
        if is_anode:
            i0 = p.anode_exchange_current_density
            alpha = p.anode_transfer_coeff
        else:
            i0 = p.cathode_exchange_current_density
            alpha = p.cathode_transfer_coeff
        
        i0_T = i0 * np.exp(
            -60000 / p.gas_constant * (1/T - 1/298.15)
        )
        
        if current_density <= 0:
            return 0.0
        
        R = p.gas_constant
        F = p.faraday_constant
        
        eta_act = (R * T) / (alpha * F) * np.log(max(current_density / i0_T, 1e-10))
        
        return max(0, eta_act)

    def calculate_ohmic_overpotential(self,
                                        current_A: float,
                                        temperature_C: float) -> float:
        """
        计算欧姆过电位
        
        参数:
            current_A: 电流 (A)
            temperature_C: 温度 (°C)
            
        返回:
            欧姆过电位 (V)
        """
        p = self.electrolyzer_params
        T = temperature_C + 273.15
        
        temp_factor = 1 + 0.02 * (temperature_C - 25) / 25
        
        membrane_resistance = p.membrane_thickness_cm / (
            p.membrane_conductivity * temp_factor
        ) / p.electrode_area_cm2
        
        total_resistance = p.ohmic_resistance_ohm + membrane_resistance
        
        eta_ohmic = current_A * total_resistance * p.num_cells
        
        return eta_ohmic

    def calculate_concentration_overpotential(self,
                                                current_density: float,
                                                current_density_limit: float = 2.0) -> float:
        """
        计算浓度过电位
        
        参数:
            current_density: 电流密度 (A/cm²)
            current_density_limit: 极限电流密度 (A/cm²)
            
        返回:
            浓度过电位 (V)
        """
        if current_density <= 0:
            return 0.0
        
        if current_density >= current_density_limit * 0.95:
            return float('inf')
        
        eta_conc = 0.05 * np.log(1 / (1 - current_density / current_density_limit))
        
        return max(0, eta_conc)

    def calculate_cell_voltage(self,
                                 current_A: float,
                                 temperature_C: float,
                                 pressure_bar: float = 30.0) -> Dict:
        """
        计算电解槽单体电压和总电压
        
        参数:
            current_A: 电流 (A)
            temperature_C: 温度 (°C)
            pressure_bar: 压力 (bar)
            
        返回:
            包含电压分解的字典
        """
        p = self.electrolyzer_params
        
        if current_A <= 0:
            return {
                'total_voltage': 0.0,
                'reversible_voltage': 0.0,
                'activation_anode': 0.0,
                'activation_cathode': 0.0,
                'ohmic': 0.0,
                'concentration': 0.0,
                'current_density': 0.0
            }
        
        current_density = current_A / p.electrode_area_cm2
        
        E_rev = self.calculate_reversible_voltage(temperature_C, pressure_bar)
        
        eta_act_anode = self.calculate_activation_overpotential(
            current_density, temperature_C, is_anode=True
        )
        
        eta_act_cathode = self.calculate_activation_overpotential(
            current_density, temperature_C, is_anode=False
        )
        
        eta_ohmic = self.calculate_ohmic_overpotential(current_A, temperature_C)
        
        eta_conc = self.calculate_concentration_overpotential(current_density)
        
        cell_voltage = E_rev + eta_act_anode + eta_act_cathode + eta_ohmic + eta_conc
        
        total_voltage = cell_voltage * p.cell_count
        
        return {
            'total_voltage': total_voltage,
            'cell_voltage': cell_voltage,
            'reversible_voltage': E_rev,
            'activation_anode': eta_act_anode,
            'activation_cathode': eta_act_cathode,
            'ohmic': eta_ohmic,
            'concentration': eta_conc,
            'current_density': current_density,
            'current_A': current_A
        }

    def calculate_hydrogen_production_rate(self,
                                             current_A: float,
                                             faraday_efficiency: float = 0.95) -> float:
        """
        计算产氢速率
        
        参数:
            current_A: 电流 (A)
            faraday_efficiency: 法拉第效率
            
        返回:
            产氢速率 (kg/h)
        """
        p = self.electrolyzer_params
        
        mol_per_second = (current_A * p.cell_count * faraday_efficiency) / (
            2 * p.faraday_constant
        )
        
        kg_per_second = mol_per_second * 2.016e-3
        
        kg_per_hour = kg_per_second * 3600
        
        return kg_per_hour

    def calculate_efficiency(self,
                               power_input_kw: float,
                               hydrogen_produced_kg: float,
                               use_hhv: bool = True) -> float:
        """
        计算电解槽效率
        
        参数:
            power_input_kw: 输入功率 (kW)
            hydrogen_produced_kg: 产氢量 (kg)
            use_hhv: 使用高热值还是低热值
            
        返回:
            效率 (0-1)
        """
        if power_input_kw <= 0:
            return 0.0
        
        heating_value = self.HHV_25C if use_hhv else self.LHV_25C
        
        energy_output_kwh = (hydrogen_produced_kg * heating_value) / 3.6
        
        efficiency = energy_output_kwh / power_input_kw
        
        return max(0.0, min(1.0, efficiency))

    def produce_hydrogen(self,
                          power_kw: float,
                          ambient_temp_C: float,
                          time_step_hours: float = 1.0) -> Dict:
        """
        执行制氢操作
        
        参数:
            power_kw: 输入功率 (kW)
            ambient_temp_C: 环境温度 (°C)
            time_step_hours: 时间步长 (小时)
            
        返回:
            包含制氢结果的字典
        """
        p = self.electrolyzer_params
        
        if power_kw <= 0:
            self.is_operating = False
            self.operation_mode = 'idle'
            return {
                'hydrogen_produced_kg': 0.0,
                'power_consumed_kwh': 0.0,
                'efficiency': 0.0,
                'stack_temp': self.current_stack_temp,
                'is_operating': False
            }
        
        if ambient_temp_C < 0 and not self.is_operating:
            warmup_energy = 5.0 * time_step_hours
            actual_power = power_kw - warmup_energy
            temp_rise = min(30, power_kw * 0.5 * time_step_hours)
            self.current_stack_temp = min(p.operating_temp_min, 
                                          self.current_stack_temp + temp_rise)
            
            if self.current_stack_temp < p.operating_temp_min:
                self.is_operating = False
                self.operation_mode = 'warmup'
                return {
                    'hydrogen_produced_kg': 0.0,
                    'power_consumed_kwh': power_kw * time_step_hours,
                    'efficiency': 0.0,
                    'stack_temp': self.current_stack_temp,
                    'is_operating': False,
                    'operation_mode': 'warmup'
                }
        
        self.is_operating = True
        self.operation_mode = 'producing'
        
        operating_temp = max(p.operating_temp_min, 
                            min(p.operating_temp_max,
                               self.current_stack_temp + (p.operating_temp_min - self.current_stack_temp) * 0.1))
        self.current_stack_temp = operating_temp
        
        voltage_result = self.calculate_cell_voltage(
            current_A=0,
            temperature_C=operating_temp
        )
        
        rated_voltage = p.rated_voltage_V
        current_A = (power_kw * 1000) / rated_voltage if rated_voltage > 0 else 0
        current_A = min(current_A, p.rated_current_A)
        
        voltage_result = self.calculate_cell_voltage(current_A, operating_temp)
        actual_voltage = voltage_result['total_voltage']
        
        actual_power_kw = (actual_voltage * current_A) / 1000
        
        h2_rate = self.calculate_hydrogen_production_rate(current_A)
        h2_produced_kg = h2_rate * time_step_hours
        
        storage_space = self.hydrogen_storage_max_kg - self.hydrogen_storage_kg
        actual_h2_produced = min(h2_produced_kg, storage_space)
        
        if actual_h2_produced < h2_produced_kg:
            efficiency_factor = actual_h2_produced / h2_produced_kg if h2_produced_kg > 0 else 0
            actual_power_kw *= efficiency_factor
        
        self.hydrogen_storage_kg += actual_h2_produced
        self.energy_consumed_total += actual_power_kw * time_step_hours
        self.hydrogen_produced_total += actual_h2_produced
        
        efficiency = self.calculate_efficiency(
            power_input_kw=actual_power_kw * time_step_hours,
            hydrogen_produced_kg=actual_h2_produced
        )
        
        self.efficiency_history.append({
            'power': actual_power_kw,
            'efficiency': efficiency,
            'temp': operating_temp
        })
        
        return {
            'hydrogen_produced_kg': actual_h2_produced,
            'power_consumed_kwh': actual_power_kw * time_step_hours,
            'efficiency': efficiency,
            'stack_temp': self.current_stack_temp,
            'is_operating': True,
            'operation_mode': 'producing',
            'voltage_breakdown': voltage_result,
            'hydrogen_storage_kg': self.hydrogen_storage_kg
        }

    def generate_power_from_hydrogen(self,
                                        power_needed_kw: float,
                                        time_step_hours: float = 1.0) -> Dict:
        """
        使用燃料电池从氢气发电
        
        参数:
            power_needed_kw: 需要的功率 (kW)
            time_step_hours: 时间步长 (小时)
            
        返回:
            包含发电结果的字典
        """
        if self.hydrogen_storage_kg <= 0:
            return {
                'power_generated_kwh': 0.0,
                'hydrogen_consumed_kg': 0.0,
                'efficiency': 0.0,
                'hydrogen_remaining_kg': self.hydrogen_storage_kg
            }
        
        p = self.fuel_cell_params
        
        h2_energy_density_kwh_kg = 33.3
        efficiency = 0.55
        
        h2_needed_kg = (power_needed_kw * time_step_hours) / (h2_energy_density_kwh_kg * efficiency)
        
        actual_h2_used = min(h2_needed_kg, self.hydrogen_storage_kg)
        
        actual_power_kwh = actual_h2_used * h2_energy_density_kwh_kg * efficiency
        
        self.hydrogen_storage_kg -= actual_h2_used
        
        return {
            'power_generated_kwh': actual_power_kwh,
            'power_generated_kw': actual_power_kwh / time_step_hours if time_step_hours > 0 else 0,
            'hydrogen_consumed_kg': actual_h2_used,
            'efficiency': efficiency,
            'hydrogen_remaining_kg': self.hydrogen_storage_kg
        }

    def get_status(self) -> Dict:
        """获取当前状态"""
        return {
            'hydrogen_storage_kg': self.hydrogen_storage_kg,
            'hydrogen_storage_max_kg': self.hydrogen_storage_max_kg,
            'stack_temperature': self.current_stack_temp,
            'is_operating': self.is_operating,
            'operation_mode': self.operation_mode,
            'total_energy_consumed_kwh': self.energy_consumed_total,
            'total_hydrogen_produced_kg': self.hydrogen_produced_total,
            'electrolyzer_params': {
                'rated_power_kw': self.electrolyzer_params.rated_power_kw,
                'rated_current_A': self.electrolyzer_params.rated_current_A,
                'cell_count': self.electrolyzer_params.cell_count
            },
            'fuel_cell_params': {
                'rated_power_kw': self.fuel_cell_params.rated_power_kw
            }
        }
