"""
微电网调度器 - 协调"风-光-氢"混合能源系统的运行
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Optional, Dict, List, Tuple
from datetime import datetime, timedelta

from .wind_system import WindEnergySystem, WindTurbineParams
from .solar_system import SolarEnergySystem, SolarPanelParams
from .hydrogen_system import HydrogenSystem, HydrogenSystemParams
from .battery_system import BatterySystem, BatteryParams


@dataclass
class MicrogridConfig:
    """微电网配置参数"""
    wind_power_capacity: float = 100.0
    solar_power_capacity: float = 80.0
    battery_capacity: float = 200.0
    hydrogen_storage_capacity: float = 50.0
    electrolyzer_power: float = 50.0
    fuel_cell_power: float = 40.0


class MicrogridScheduler:
    """
    微电网智能调度器
    负责协调风能、太阳能、储能和氢能系统的运行
    """

    def __init__(self, config: Optional[MicrogridConfig] = None):
        self.config = config or MicrogridConfig()
        
        self.wind_system = WindEnergySystem(
            WindTurbineParams(rated_power=self.config.wind_power_capacity)
        )
        self.solar_system = SolarEnergySystem(
            SolarPanelParams(rated_power=self.config.solar_power_capacity)
        )
        self.battery_system = BatterySystem(
            BatteryParams(capacity_kwh=self.config.battery_capacity)
        )
        self.hydrogen_system = HydrogenSystem(
            HydrogenSystemParams(
                electrolyzer_power=self.config.electrolyzer_power,
                fuel_cell_power=self.config.fuel_cell_power,
                storage_capacity_kg=self.config.hydrogen_storage_capacity
            )
        )
        
        self.operation_history = []
        self.current_time = None
        self.total_operating_hours = 0

    def step(self,
             meteorological_data: Dict,
             energy_demand: float,
             time_step: float = 1.0) -> Dict:
        """
        执行一个时间步长的仿真
        
        参数:
            meteorological_data: 气象数据字典
            energy_demand: 当前能源需求 (kW)
            time_step: 时间步长 (小时)
            
        返回:
            仿真结果字典
        """
        if self.current_time is None:
            self.current_time = datetime.now()
        else:
            self.current_time += timedelta(hours=time_step)
            
        self.total_operating_hours += time_step
        
        result = {
            'timestamp': self.current_time,
            'energy_demand': energy_demand,
            'time_step': time_step
        }
        
        wind_power, wind_info = self.wind_system.calculate_power_output(
            wind_speed=meteorological_data.get('wind_speed', 0),
            temperature=meteorological_data.get('temperature', -30),
            time_step=time_step
        )
        result['wind'] = wind_info
        
        solar_power, solar_info = self.solar_system.calculate_power_output(
            solar_radiation=meteorological_data.get('solar_radiation', 0),
            temperature=meteorological_data.get('temperature', -30),
            time_step=time_step
        )
        result['solar'] = solar_info
        
        total_renewable_power = wind_power + solar_power
        result['total_renewable_power'] = total_renewable_power
        
        power_balance = total_renewable_power - energy_demand
        result['initial_power_balance'] = power_balance
        
        battery_action = 'idle'
        hydrogen_action = 'idle'
        
        if power_balance > 0:
            excess_power = power_balance
            
            battery_charge_accepted = self.battery_system.charge(
                power_kw=excess_power,
                duration_hours=time_step
            )
            remaining_excess = excess_power - battery_charge_accepted
            
            if battery_charge_accepted > 0:
                battery_action = 'charging'
                result['battery_charge_power'] = battery_charge_accepted
            
            if remaining_excess > 0.1:
                hydrogen_produced = self.hydrogen_system.produce_hydrogen(
                    power_kw=remaining_excess,
                    duration_hours=time_step
                )
                if hydrogen_produced > 0:
                    hydrogen_action = 'producing'
                    result['hydrogen_produced'] = hydrogen_produced
                    
        elif power_balance < 0:
            deficit_power = abs(power_balance)
            
            battery_discharge_provided = self.battery_system.discharge(
                power_kw=deficit_power,
                duration_hours=time_step
            )
            remaining_deficit = deficit_power - battery_discharge_provided
            
            if battery_discharge_provided > 0:
                battery_action = 'discharging'
                result['battery_discharge_power'] = battery_discharge_provided
            
            if remaining_deficit > 0.1:
                hydrogen_power = self.hydrogen_system.generate_power(
                    power_kw=remaining_deficit,
                    duration_hours=time_step
                )
                if hydrogen_power > 0:
                    hydrogen_action = 'generating'
                    result['hydrogen_power_generated'] = hydrogen_power
                    remaining_deficit -= hydrogen_power
                    
            if remaining_deficit > 0.1:
                result['load_shedding'] = remaining_deficit
                result['unmet_demand'] = remaining_deficit
        
        result['battery_soc'] = self.battery_system.current_soc
        result['battery_action'] = battery_action
        result['hydrogen_storage'] = self.hydrogen_system.current_storage
        result['hydrogen_action'] = hydrogen_action
        
        result['final_balance'] = (
            total_renewable_power + 
            result.get('battery_discharge_power', 0) + 
            result.get('hydrogen_power_generated', 0) -
            result.get('battery_charge_power', 0) -
            result.get('hydrogen_produced', 0) * 33.3 / 0.65 -
            energy_demand -
            result.get('unmet_demand', 0)
        )
        
        result['energy_efficiency'] = self._calculate_efficiency(result)
        
        self.operation_history.append(result)
        
        return result

    def _calculate_efficiency(self, step_result: Dict) -> float:
        """
        计算当前步的能源效率
        """
        total_input = step_result['total_renewable_power']
        total_output = step_result['energy_demand'] - step_result.get('unmet_demand', 0)
        
        if total_input > 0:
            return total_output / total_input
        return 0.0

    def get_system_status(self) -> Dict:
        """
        获取所有子系统的当前状态
        """
        return {
            'wind': self.wind_system.get_status(),
            'solar': self.solar_system.get_status(),
            'battery': self.battery_system.get_status(),
            'hydrogen': self.hydrogen_system.get_status(),
            'total_operating_hours': self.total_operating_hours,
            'current_time': self.current_time
        }

    def run_simulation(self,
                        meteorological_df: pd.DataFrame,
                        demand_df: pd.DataFrame,
                        time_step: float = 1.0) -> pd.DataFrame:
        """
        运行完整的仿真
        
        参数:
            meteorological_df: 气象数据DataFrame
            demand_df: 能源需求DataFrame
            time_step: 时间步长 (小时)
            
        返回:
            仿真结果DataFrame
        """
        results = []
        
        for idx in range(min(len(meteorological_df), len(demand_df))):
            meteo_row = meteorological_df.iloc[idx]
            demand_row = demand_df.iloc[idx]
            
            meteo_data = {
                'wind_speed': meteo_row.get('wind_speed', 0),
                'temperature': meteo_row.get('temperature', -30),
                'solar_radiation': meteo_row.get('solar_radiation', 0),
                'humidity': meteo_row.get('humidity', 70),
                'pressure': meteo_row.get('pressure', 1013)
            }
            
            energy_demand = demand_row.get('total_consumption', 50)
            
            result = self.step(meteo_data, energy_demand, time_step)
            results.append(result)
        
        return pd.DataFrame(results)

    def get_statistics(self) -> Dict:
        """
        获取仿真统计信息
        """
        if not self.operation_history:
            return {}
            
        df = pd.DataFrame(self.operation_history)
        
        stats = {
            'total_steps': len(df),
            'total_hours': df['time_step'].sum(),
            'avg_renewable_power': df['total_renewable_power'].mean(),
            'avg_demand': df['energy_demand'].mean(),
            'avg_efficiency': df['energy_efficiency'].mean(),
            'max_efficiency': df['energy_efficiency'].max(),
            'min_efficiency': df['energy_efficiency'].min(),
            'load_shedding_events': len(df[df['unmet_demand'] > 0]),
            'total_unmet_energy': df.get('unmet_demand', pd.Series([0])).sum()
        }
        
        if 'battery_soc' in df.columns:
            stats['avg_battery_soc'] = df['battery_soc'].mean()
            stats['min_battery_soc'] = df['battery_soc'].min()
            stats['max_battery_soc'] = df['battery_soc'].max()
            
        if 'hydrogen_storage' in df.columns:
            stats['avg_hydrogen_storage'] = df['hydrogen_storage'].mean()
            stats['min_hydrogen_storage'] = df['hydrogen_storage'].min()
            stats['max_hydrogen_storage'] = df['hydrogen_storage'].max()
        
        return stats

    def reset(self):
        """
        重置微电网到初始状态
        """
        self.wind_system = WindEnergySystem(
            WindTurbineParams(rated_power=self.config.wind_power_capacity)
        )
        self.solar_system = SolarEnergySystem(
            SolarPanelParams(rated_power=self.config.solar_power_capacity)
        )
        self.battery_system = BatterySystem(
            BatteryParams(capacity_kwh=self.config.battery_capacity)
        )
        self.hydrogen_system = HydrogenSystem(
            HydrogenSystemParams(
                electrolyzer_power=self.config.electrolyzer_power,
                fuel_cell_power=self.config.fuel_cell_power,
                storage_capacity_kg=self.config.hydrogen_storage_capacity
            )
        )
        
        self.operation_history = []
        self.current_time = None
        self.total_operating_hours = 0
