"""
能效优化算法模块 - 定义优化目标函数
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from enum import Enum


class OptimizationObjective(Enum):
    """优化目标枚举"""
    MAX_ENERGY_EFFICIENCY = "max_energy_efficiency"
    MIN_COST = "min_cost"
    MAX_RELIABILITY = "max_reliability"
    MIN_EMISSIONS = "min_emissions"
    MULTI_OBJECTIVE = "multi_objective"


@dataclass
class OptimizationWeights:
    """多目标优化权重配置"""
    energy_efficiency: float = 0.4
    cost: float = 0.2
    reliability: float = 0.25
    emissions: float = 0.15


class ObjectiveFunction:
    """
    优化目标函数类
    计算微电网系统的各种性能指标
    """

    def __init__(self, weights: Optional[OptimizationWeights] = None):
        self.weights = weights or OptimizationWeights()
        
        self._cost_parameters = {
            'wind_cost_per_kwh': 0.02,
            'solar_cost_per_kwh': 0.03,
            'hydrogen_cost_per_kg': 3.0,
            'battery_degradation_cost': 0.0001,
            'grid_import_cost': 0.15,
            'unmet_demand_penalty': 1.0
        }

    def calculate_energy_efficiency(self,
                                   total_renewable_energy: float,
                                   total_consumed_energy: float,
                                   unmet_energy: float = 0.0) -> float:
        """
        计算能源效率
        
        参数:
            total_renewable_energy: 总可再生能源产出 (kWh)
            total_consumed_energy: 总消耗能源 (kWh)
            unmet_energy: 未满足的能源需求 (kWh)
            
        返回:
            能源效率值 (0-1)
        """
        if total_renewable_energy <= 0:
            return 0.0
            
        effective_utilization = total_consumed_energy - unmet_energy
        efficiency = effective_utilization / total_renewable_energy
        
        return max(0.0, min(1.0, efficiency))

    def calculate_operational_cost(self,
                                 wind_energy: float,
                                 solar_energy: float,
                                 hydrogen_produced: float,
                                 hydrogen_consumed: float,
                                 battery_cycles: float,
                                 grid_import_energy: float = 0.0,
                                 unmet_energy: float = 0.0) -> float:
        """
        计算运营成本
        
        参数:
            wind_energy: 风能产出 (kWh)
            solar_energy: 太阳能产出 (kWh)
            hydrogen_produced: 产氢量 (kg)
            hydrogen_consumed: 耗氢量 (kg)
            battery_cycles: 电池循环次数
            grid_import_energy: 电网进口能源 (kWh)
            unmet_energy: 未满足的能源需求 (kWh)
            
        返回:
            总运营成本
        """
        cost = 0.0
        
        cost += wind_energy * self._cost_parameters['wind_cost_per_kwh']
        cost += solar_energy * self._cost_parameters['solar_cost_per_kwh']
        
        net_hydrogen = hydrogen_produced - hydrogen_consumed
        if net_hydrogen_cost = max(0, net_hydrogen) * self._cost_parameters['hydrogen_cost_per_kg']
        cost += net_hydrogen_cost
        
        cost += battery_cycles * self._cost_parameters['battery_degradation_cost']
        cost += grid_import_energy * self._cost_parameters['grid_import_cost']
        cost += unmet_energy * self._cost_parameters['unmet_demand_penalty']
        
        return cost

    def calculate_reliability_index(self,
                                      total_demand: float,
                                      unmet_demand: float,
                                      num_outages: int = 0,
                                      total_time_hours: float = 1.0) -> Dict[str, float]:
        """
        计算可靠性指标
        
        参数:
            total_demand: 总能源需求 (kWh)
            unmet_demand: 未满足的能源需求 (kWh)
            num_outages: 停电次数
            total_time_hours: 总时间 (小时)
            
        返回:
            包含各种可靠性指标的字典
        """
        losp = unmet_demand / total_demand if total_demand > 0 else 0.0
        
        eui = unmet_demand / total_time_hours if total_time_hours > 0 else 0.0
        
        saidi = (num_outages / total_time_hours) * 60 if total_time_hours > 0 else 0.0
        
        availability = 1.0 - losp
        
        reliability_score = (
            0.5 * availability +
            0.3 * (1.0 - min(losp, 1.0)) +
            0.2 * (1.0 - min(eui / 100.0, 1.0)
        )
        
        return {
            'loss_of_supply_probability': losp,
            'energy_unserved_index': eui,
            'system_average_interruption_duration_index': saidi,
            'availability': availability,
            'reliability_score': max(0.0, min(1.0, reliability_score))
        }

    def calculate_emissions(self,
                             wind_energy: float,
                             solar_energy: float,
                             hydrogen_energy: float,
                             grid_import_energy: float = 0.0) -> Dict[str, float]:
        """
        计算碳排放
        
        参数:
            wind_energy: 风能产出 (kWh)
            solar_energy: 太阳能产出 (kWh)
            hydrogen_energy: 氢能产出 (kWh)
            grid_import_energy: 电网进口能源 (kWh)
            
        返回:
            包含排放指标的字典
        """
        emission_factors = {
            'wind': 0.011,
            'solar': 0.041,
            'hydrogen': 0.0,
            'grid': 0.5
        }
        
        wind_emissions = wind_energy * emission_factors['wind']
        solar_emissions = solar_energy * emission_factors['solar']
        hydrogen_emissions = hydrogen_energy * emission_factors['hydrogen']
        grid_emissions = grid_import_energy * emission_factors['grid']
        
        total_emissions = wind_emissions + solar_emissions + hydrogen_emissions + grid_emissions
        
        total_energy = wind_energy + solar_energy + hydrogen_energy + grid_import_energy
        
        emission_intensity = total_emissions / total_energy if total_energy > 0 else 0.0
        
        renewable_fraction = (wind_energy + solar_energy + hydrogen_energy) / total_energy if total_energy > 0 else 0.0
        
        return {
            'total_emissions_kg_co2': total_emissions,
            'emission_intensity_kg_co2_per_kwh': emission_intensity,
            'renewable_energy_fraction': renewable_fraction,
            'wind_emissions': wind_emissions,
            'solar_emissions': solar_emissions,
            'hydrogen_emissions': hydrogen_emissions,
            'grid_emissions': grid_emissions
        }

    def calculate_multi_objective_score(self,
                                          efficiency: float,
                                          cost: float,
                                          reliability_score: float,
                                          emission_intensity: float,
                                          max_possible_cost: float = 1000.0,
                                          max_possible_emission: float = 1.0) -> float:
        """
        计算多目标优化综合得分
        
        参数:
            efficiency: 能源效率 (0-1)
            cost: 运营成本
            reliability_score: 可靠性得分 (0-1)
            emission_intensity: 排放强度
            max_possible_cost: 最大可能成本（用于归一化）
            max_possible_emission: 最大可能排放强度（用于归一化）
            
        返回:
            综合优化得分 (0-1，越高越好)
        """
        normalized_cost = 1.0 - min(cost / max_possible_cost, 1.0)
        
        normalized_emission = 1.0 - min(emission_intensity / max_possible_emission, 1.0)
        
        total_score = (
            self.weights.energy_efficiency * efficiency +
            self.weights.cost * normalized_cost +
            self.weights.reliability * reliability_score +
            self.weights.emissions * normalized_emission
        )
        
        return max(0.0, min(1.0, total_score))

    def evaluate_simulation_results(self, results_df: pd.DataFrame) -> Dict:
        """
        评估仿真结果的全面性能指标
        
        参数:
            results_df: 仿真结果DataFrame
            
        返回:
            包含所有性能指标的字典
        """
        total_renewable = results_df['total_renewable_power'].sum()
        total_demand = results_df['energy_demand'].sum()
        unmet_demand = results_df.get('unmet_demand', pd.Series([0])).sum()
        
        efficiency = self.calculate_energy_efficiency(
            total_renewable_energy=total_renewable,
            total_consumed_energy=total_demand,
            unmet_energy=unmet_demand
        )
        
        wind_energy = results_df['wind'].apply(lambda x: x.get('power_output', 0) 
                                                 if isinstance(x, dict) else 0).sum()
        solar_energy = results_df['solar'].apply(lambda x: x.get('power_output', 0)
                                                  if isinstance(x, dict) else 0).sum()
        
        hydrogen_produced = results_df.get('hydrogen_produced', pd.Series([0])).sum()
        hydrogen_consumed = results_df.get('hydrogen_power_generated', pd.Series([0])).sum() / 33.3
        
        battery_charges = (results_df['battery_action'] == 'charging').sum()
        
        cost = self.calculate_operational_cost(
            wind_energy=wind_energy,
            solar_energy=solar_energy,
            hydrogen_produced=hydrogen_produced,
            hydrogen_consumed=hydrogen_consumed,
            battery_cycles=battery_charges,
            unmet_energy=unmet_demand
        )
        
        num_outages = (results_df.get('unmet_demand', pd.Series([0])) > 0).sum()
        total_hours = len(results_df)
        
        reliability_metrics = self.calculate_reliability_index(
            total_demand=total_demand,
            unmet_demand=unmet_demand,
            num_outages=num_outages,
            total_time_hours=total_hours
        )
        
        hydrogen_energy = results_df.get('hydrogen_power_generated', pd.Series([0])).sum()
        
        emissions_metrics = self.calculate_emissions(
            wind_energy=wind_energy,
            solar_energy=solar_energy,
            hydrogen_energy=hydrogen_energy,
            grid_import_energy=0.0
        )
        
        multi_objective_score = self.calculate_multi_objective_score(
            efficiency=efficiency,
            cost=cost,
            reliability_score=reliability_metrics['reliability_score'],
            emission_intensity=emissions_metrics['emission_intensity_kg_co2_per_kwh'],
            max_possible_cost=total_demand * 0.5,
            max_possible_emission=0.5
        )
        
        return {
            'energy_efficiency': efficiency,
            'operational_cost': cost,
            'reliability': reliability_metrics,
            'emissions': emissions_metrics,
            'multi_objective_score': multi_objective_score,
            'summary': {
                'total_renewable_kwh': total_renewable,
                'total_demand_kwh': total_demand,
                'unmet_demand_kwh': unmet_demand,
                'number_of_outages': num_outages
            }
        }

    def get_objective_functions(self) -> Dict:
        """获取所有目标函数配置"""
        return {
            'max_energy_efficiency: '最大化能源效率',
            min_cost: '最小化运营成本',
            max_reliability: '最大化系统可靠性',
            min_emissions: '最小化碳排放',
            multi_objective: '多目标综合优化'
        }
