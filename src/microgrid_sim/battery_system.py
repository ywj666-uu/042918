"""
风能系统模型 - 模拟南极环境下的风力发电系统
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Optional, Dict, Tuple
from datetime import datetime


@dataclass
class WindTurbineParams:
    """风力涡轮机参数"""
    rated_power: float = 100.0
    cut_in_speed: float = 3.0
    rated_speed: float = 12.0
    cut_out_speed: float = 25.0
    efficiency: float = 0.85
    extreme_temp_min: float = -55.0
    extreme_temp_max: float = 40.0
    maintenance_interval_hours: float = 720.0
    failure_rate: float = 0.001


class WindEnergySystem:
    """
    风能系统模型
    考虑南极极端环境下的风能发电特性
    """

    def __init__(self, params: Optional[WindTurbineParams] = None):
        self.params = params or WindTurbineParams()
        self.operating_hours = 0.0
        self.total_energy_produced = 0.0
        self.current_power_output = 0.0
        self.is_operational = True
        self.fault_history = []

    def calculate_power_output(self,
                                 wind_speed: float,
                                 temperature: float,
                                 time_step: float = 1.0) -> Tuple[float, Dict]:
        """
        计算风力发电输出功率
        
        参数:
            wind_speed: 风速 (m/s)
            temperature: 环境温度 (°C)
            time_step: 时间步长 (小时)
            
        返回:
            输出功率 (kW) 和详细信息字典
        """
        info = {
            'wind_speed': wind_speed,
            'temperature': temperature,
            'is_operational': self.is_operational,
            'degradation_factor': 1.0
        }

        if not self.is_operational:
            info['reason'] = 'System not operational'
            self.current_power_output = 0.0
            return 0.0, info

        temp_effect = self._calculate_temperature_effect(temperature)
        info['temp_effect'] = temp_effect

        if wind_speed < self.params.cut_in_speed:
            power = 0.0
            info['reason'] = 'Below cut-in speed'
        elif wind_speed >= self.params.cut_out_speed:
            power = 0.0
            info['reason'] = 'Above cut-out speed'
            self._check_failure_risk(wind_speed, temperature)
        elif wind_speed >= self.params.rated_speed:
            power = self.params.rated_power
        else:
            power_ratio = ((wind_speed ** 3 - self.params.cut_in_speed ** 3) /
                            (self.params.rated_speed ** 3 - self.params.cut_in_speed ** 3))
            power = self.params.rated_power * power_ratio

        maintenance_degradation = self._calculate_maintenance_degradation()
        info['maintenance_degradation'] = maintenance_degradation

        final_power = power * temp_effect * maintenance_degradation * self.params.efficiency
        final_power = max(0.0, min(final_power, self.params.rated_power))

        self.current_power_output = final_power
        self.total_energy_produced += final_power * time_step
        self.operating_hours += time_step

        info['power_output'] = final_power
        info['capacity_factor'] = final_power / self.params.rated_power if self.params.rated_power > 0 else 0

        return final_power, info

    def _calculate_temperature_effect(self, temperature: float) -> float:
        """
        计算温度对风力发电效率的影响
        南极低温环境可能导致机械部件效率下降
        """
        if temperature > self.params.extreme_temp_max:
            return 0.0
        
        if temperature < self.params.extreme_temp_min:
            return 0.0

        if temperature >= -20:
            return 1.0
        
        temp_factor = 1.0 - 0.005 * abs(temperature + 20)
        return max(0.5, temp_factor)

    def _calculate_maintenance_degradation(self) -> float:
        """
        计算维护状态对性能的影响
        """
        hours_since_maintenance = self.operating_hours % self.params.maintenance_interval_hours
        
        if hours_since_maintenance < self.params.maintenance_interval_hours * 0.7:
            return 1.0
        
        degradation = 1.0 - 0.05 * (hours_since_maintenance / self.params.maintenance_interval_hours - 0.7) / 0.3
        return max(0.9, degradation)

    def _check_failure_risk(self, wind_speed: float, temperature: float):
        """
        检查极端条件下的故障风险
        """
        risk_score = 0.0
        
        if wind_speed > self.params.cut_out_speed * 1.2:
            risk_score += 0.5
            
        if temperature < -50:
            risk_score += 0.3
            
        if np.random.random() < risk_score * self.params.failure_rate:
            self.trigger_failure("Extreme conditions")

    def trigger_failure(self, reason: str):
        """
        触发系统故障
        """
        self.is_operational = False
        self.fault_history.append({
            'timestamp': datetime.now(),
            'reason': reason,
            'operating_hours': self.operating_hours
        })

    def perform_maintenance(self):
        """
        执行维护操作
        """
        self.is_operational = True
        self.operating_hours = 0.0

    def get_status(self) -> Dict:
        """
        获取系统当前状态
        """
        return {
            'rated_power': self.params.rated_power,
            'current_power': self.current_power_output,
            'total_energy': self.total_energy_produced,
            'operating_hours': self.operating_hours,
            'is_operational': self.is_operational,
            'fault_count': len(self.fault_history)
        }
