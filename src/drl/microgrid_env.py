"""
微电网Gym环境 - 用于深度强化学习训练
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, List
import gymnasium as gym
from gymnasium import spaces

from ..physics_models.battery_second_order_model import BatterySecondOrderModel, BatteryConfig
from ..physics_models.pv_double_diode_model import PVDoubleDiodeModel, PVCellParams, PVArrayConfig
from ..physics_models.electrolyzer_electrochemical_model import (
    ElectrolyzerElectrochemicalModel, 
    ElectrolyzerParams, 
    FuelCellParams
)
from ..physics_models.extreme_environment_model import (
    ExtremeEnvironmentModel, 
    EnvironmentConditions
)


@dataclass
class MicrogridState:
    """微电网状态"""
    battery_soc: float
    battery_voltage: float
    battery_current: float
    battery_temp: float
    
    hydrogen_storage_kg: float
    electrolyzer_temp: float
    
    pv_snow_coverage: float
    
    wind_turbine_ice_accretion: float
    
    env_temperature: float
    env_wind_speed: float
    env_solar_radiation: float
    env_humidity: float
    env_visibility: float
    
    day_of_year: int
    hour_of_day: int
    
    energy_demand: float
    
    step_count: int = 0


@dataclass
class MicrogridAction:
    """微电网动作"""
    battery_charge_rate: float
    battery_discharge_rate: float
    
    electrolyzer_power: float
    fuel_cell_power: float
    
    wind_turbine_setpoint: float
    pv_mppt_adjustment: float


class MicrogridEnv(gym.Env):
    """
    微电网强化学习环境
    
    观测空间:
        - 电池状态: SOC, 电压, 电流, 温度
        - 氢能状态: 储氢量, 电解槽温度
        - 光伏状态: 积雪覆盖率
        - 风机状态: 积冰厚度
        - 环境状态: 温度, 风速, 辐照度, 湿度, 能见度
        - 时间状态: 年第几天, 小时
        - 负载状态: 当前能源需求
        
    动作空间:
        - 电池充放电率 (-1到1，负为放电，正为充电)
        - 电解槽功率 (0到1)
        - 燃料电池功率 (0到1)
        - 风机设定点 (0到1)
        - 光伏MPPT调整 (-0.1到0.1)
    """
    
    metadata = {'render_modes': ['human']}
    
    def __init__(self,
                 max_steps: int = 8760,
                 enable_extreme_events: bool = True,
                 reward_weights: Optional[Dict] = None):
        super().__init__()
        
        self.max_steps = max_steps
        self.enable_extreme_events = enable_extreme_events
        
        self.reward_weights = reward_weights or {
            'energy_efficiency': 0.3,
            'unmet_demand': -1.0,
            'battery_health': 0.1,
            'hydrogen_utilization': 0.1,
            'renewable_utilization': 0.2,
            'extreme_survival': 0.2
        }
        
        self._init_components()
        self._init_action_space()
        self._init_observation_space()
        
        self.current_state: Optional[MicrogridState] = None
        self.step_count = 0
        
        self.history = []
        self.total_reward = 0.0

    def _init_components(self):
        """初始化物理组件模型"""
        battery_config = BatteryConfig(
            nominal_capacity_ah=1000.0,
            nominal_voltage=3.6,
            series_cells=100,
            parallel_strings=10
        )
        self.battery = BatterySecondOrderModel(battery_config)
        
        pv_params = PVCellParams()
        pv_config = PVArrayConfig()
        self.pv_array = PVDoubleDiodeModel(pv_params, pv_config)
        
        electrolyzer_params = ElectrolyzerParams()
        fuel_cell_params = FuelCellParams()
        self.hydrogen_system = ElectrolyzerElectrochemicalModel(
            electrolyzer_params, fuel_cell_params
        )
        self.hydrogen_system.hydrogen_storage_max_kg = 50.0
        self.hydrogen_system.hydrogen_storage_kg = 25.0
        
        self.environment_model = ExtremeEnvironmentModel()

    def _init_action_space(self):
        """初始化动作空间"""
        self.action_space = spaces.Box(
            low=np.array([-1.0, 0.0, 0.0, 0.0, -0.1]),
            high=np.array([1.0, 1.0, 1.0, 1.0, 0.1]),
            dtype=np.float32
        )

    def _init_observation_space(self):
        """初始化观测空间"""
        low = np.array([
            0.0, 0.0, -500.0, -60.0,
            0.0, -40.0,
            0.0, 0.0,
            -60.0, 0.0, 0.0, 0.0, 0.0,
            1, 0,
            10.0
        ])
        
        high = np.array([
            1.0, 450.0, 500.0, 40.0,
            50.0, 90.0,
            1.0, 5.0,
            40.0, 35.0, 1200.0, 100.0, 20.0,
            365, 23,
            100.0
        ])
        
        self.observation_space = spaces.Box(
            low=low.astype(np.float32),
            high=high.astype(np.float32),
            dtype=np.float32
        )

    def _generate_environment_conditions(self, step: int) -> EnvironmentConditions:
        """生成环境条件"""
        day_of_year = (step % 365) + 1
        hour_of_day = step % 24
        
        seasonal_factor = np.sin(2 * np.pi * (day_of_year - 81) / 365)
        daily_factor = np.sin((hour_of_day - 6) * np.pi / 12)
        daily_factor = np.clip(daily_factor, 0, 1)
        
        temperature = -30 + 15 * seasonal_factor + 5 * daily_factor
        temperature += np.random.normal(0, 3)
        
        wind_speed = 8 + 3 * np.random.normal(0, 1.5) + 2 * np.abs(seasonal_factor)
        wind_speed = np.clip(wind_speed, 0, 30)
        
        solar_radiation = 200 * daily_factor * (0.6 + 0.4 * seasonal_factor)
        solar_radiation += np.random.normal(0, 30)
        solar_radiation = np.clip(solar_radiation, 0, 1200)
        
        humidity = 70 + 10 * np.random.normal(0, 5) - 5 * daily_factor
        humidity = np.clip(humidity, 30, 95)
        
        visibility = 10.0
        precipitation = 0.0
        
        if self.enable_extreme_events:
            if np.random.random() < 0.02:
                temperature = min(-50, temperature - 10)
            if np.random.random() < 0.01:
                wind_speed = min(25, wind_speed + 10)
                visibility = 0.5
                precipitation = 5.0
        
        return EnvironmentConditions(
            temperature_C=temperature,
            wind_speed_m_s=wind_speed,
            solar_radiation_W_m2=solar_radiation,
            humidity_percent=humidity,
            visibility_km=visibility,
            precipitation_mm_h=precipitation,
            day_of_year=day_of_year,
            hour_of_day=hour_of_day
        )

    def _calculate_energy_demand(self, conditions: EnvironmentConditions) -> float:
        """计算能源需求"""
        hour = conditions.hour_of_day
        day_of_year = conditions.day_of_year
        
        base_load = 25.0
        
        work_hours = 8 <= hour < 18
        night_hours = hour < 6 or hour >= 22
        
        research_load = 15.0 if work_hours else 5.0
        research_load += np.random.normal(0, 2)
        
        life_load = 8.0 if night_hours else 12.0
        life_load += np.random.normal(0, 1)
        
        temp_factor = 1 + 0.02 * (30 - conditions.temperature_C) / 10
        heating_load = 10.0 * np.clip(temp_factor, 0.8, 1.5)
        
        total_demand = base_load + research_load + life_load + heating_load
        
        return max(20.0, total_demand)

    def _state_to_observation(self, state: MicrogridState) -> np.ndarray:
        """将状态转换为观测数组"""
        return np.array([
            state.battery_soc,
            state.battery_voltage,
            state.battery_current,
            state.battery_temp,
            state.hydrogen_storage_kg,
            state.electrolyzer_temp,
            state.pv_snow_coverage,
            state.wind_turbine_ice_accretion,
            state.env_temperature,
            state.env_wind_speed,
            state.env_solar_radiation,
            state.env_humidity,
            state.env_visibility,
            state.day_of_year,
            state.hour_of_day,
            state.energy_demand
        ], dtype=np.float32)

    def _get_current_state(self) -> MicrogridState:
        """获取当前系统状态"""
        battery_status = self.battery.get_status()
        hydrogen_status = self.hydrogen_system.get_status()
        
        return MicrogridState(
            battery_soc=battery_status['soc'],
            battery_voltage=battery_status['voltage'],
            battery_current=battery_status['current'],
            battery_temp=battery_status['temperature_C'],
            hydrogen_storage_kg=hydrogen_status['hydrogen_storage_kg'],
            electrolyzer_temp=hydrogen_status['stack_temperature'],
            pv_snow_coverage=self.pv_array.snow_coverage,
            wind_turbine_ice_accretion=0.0,
            env_temperature=self._last_conditions.temperature_C if hasattr(self, '_last_conditions') else -30,
            env_wind_speed=self._last_conditions.wind_speed_m_s if hasattr(self, '_last_conditions') else 8,
            env_solar_radiation=self._last_conditions.solar_radiation_W_m2 if hasattr(self, '_last_conditions') else 200,
            env_humidity=self._last_conditions.humidity_percent if hasattr(self, '_last_conditions') else 70,
            env_visibility=self._last_conditions.visibility_km if hasattr(self, '_last_conditions') else 10,
            day_of_year=self._last_conditions.day_of_year if hasattr(self, '_last_conditions') else 180,
            hour_of_day=self._last_conditions.hour_of_day if hasattr(self, '_last_conditions') else 12,
            energy_demand=self._last_demand if hasattr(self, '_last_demand') else 50,
            step_count=self.step_count
        )

    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        """重置环境"""
        super().reset(seed=seed)
        
        self.step_count = 0
        self.total_reward = 0.0
        self.history = []
        
        self.battery = BatterySecondOrderModel(BatteryConfig())
        self.pv_array = PVDoubleDiodeModel()
        self.hydrogen_system = ElectrolyzerElectrochemicalModel()
        self.hydrogen_system.hydrogen_storage_max_kg = 50.0
        self.hydrogen_system.hydrogen_storage_kg = 25.0
        
        self._last_conditions = self._generate_environment_conditions(0)
        self._last_demand = self._calculate_energy_demand(self._last_conditions)
        
        self.current_state = self._get_current_state()
        observation = self._state_to_observation(self.current_state)
        
        info = {
            'step': self.step_count,
            'state': self.current_state
        }
        
        return observation, info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """执行一步仿真"""
        action = np.clip(action, self.action_space.low, self.action_space.high)
        
        conditions = self._generate_environment_conditions(self.step_count)
        self._last_conditions = conditions
        
        energy_demand = self._calculate_energy_demand(conditions)
        self._last_demand = energy_demand
        
        env_assessment = self.environment_model.assess_environment_impact(conditions)
        
        pv_result = self.pv_array.get_power_output(
            ambient_temp=conditions.temperature_C,
            solar_radiation=conditions.solar_radiation_W_m2,
            wind_speed=conditions.wind_speed_m_s,
            day_of_year=conditions.day_of_year,
            precipitation=conditions.precipitation_mm_h,
            time_step_hours=1.0
        )
        pv_power = pv_result.get('P_mp', 0.0)
        
        wind_factor = env_assessment['component_impacts']['wind']['total_degradation_factor']
        rated_wind_power = 100.0
        wind_speed = conditions.wind_speed_m_s
        
        if wind_speed < 3.0:
            wind_power = 0.0
        elif wind_speed >= 25.0:
            wind_power = 0.0
        elif wind_speed >= 12.0:
            wind_power = rated_wind_power
        else:
            wind_ratio = (wind_speed ** 3 - 3 ** 3) / (12 ** 3 - 3 ** 3)
            wind_power = rated_wind_power * wind_ratio
        
        wind_power *= wind_factor
        wind_power *= action[3]
        
        total_renewable = pv_power + wind_power
        
        battery_action = action[0]
        electrolyzer_power = action[1] * 50.0
        fuel_cell_power = action[2] * 40.0
        
        power_balance = total_renewable - energy_demand
        
        unmet_demand = 0.0
        battery_charge_power = 0.0
        battery_discharge_power = 0.0
        
        if power_balance > 0:
            excess = power_balance
            
            if battery_action > 0:
                max_charge = 100.0 * battery_action
                battery_charge_accepted = self.battery.charge(
                    charging_current_A=max_charge / 3.6,
                    duration_hours=1.0,
                    ambient_temp_C=conditions.temperature_C
                )
                battery_charge_power = battery_charge_accepted * 3.6
                excess -= battery_charge_power
            
            if excess > 0 and electrolyzer_power > 0:
                h2_result = self.hydrogen_system.produce_hydrogen(
                    power_kw=min(excess, electrolyzer_power),
                    ambient_temp_C=conditions.temperature_C,
                    time_step_hours=1.0
                )
                excess -= h2_result.get('power_consumed_kwh', 0)
            
            if excess > 0:
                pass
                
        elif power_balance < 0:
            deficit = abs(power_balance)
            
            if battery_action < 0:
                max_discharge = 100.0 * abs(battery_action)
                battery_discharge_provided = self.battery.discharge(
                    discharge_current_A=max_discharge / 3.6,
                    duration_hours=1.0,
                    ambient_temp_C=conditions.temperature_C
                )
                battery_discharge_power = battery_discharge_provided * 3.6
                deficit -= battery_discharge_power
            
            if deficit > 0 and fuel_cell_power > 0:
                fc_result = self.hydrogen_system.generate_power_from_hydrogen(
                    power_needed_kw=min(deficit, fuel_cell_power),
                    time_step_hours=1.0
                )
                fc_power = fc_result.get('power_generated_kwh', 0)
                deficit -= fc_power
            
            if deficit > 0:
                unmet_demand = deficit
        
        energy_efficiency = self._calculate_efficiency(
            total_renewable, energy_demand, unmet_demand
        )
        
        battery_status = self.battery.get_status()
        battery_health = 1.0 - abs(battery_status['soc'] - 0.5) * 0.5
        
        hydrogen_storage = self.hydrogen_system.hydrogen_storage_kg
        hydrogen_util = 1.0 - abs(hydrogen_storage - 25.0) / 25.0
        
        renewable_util = 1.0 - unmet_demand / max(energy_demand, 1)
        
        is_extreme = env_assessment['current_environment'] != 'normal'
        extreme_survival = 1.0 if is_extreme and unmet_demand < 5 else 0.5
        
        reward = (
            self.reward_weights['energy_efficiency'] * energy_efficiency +
            self.reward_weights['unmet_demand'] * (unmet_demand / 50.0) +
            self.reward_weights['battery_health'] * battery_health +
            self.reward_weights['hydrogen_utilization'] * hydrogen_util +
            self.reward_weights['renewable_utilization'] * renewable_util +
            self.reward_weights['extreme_survival'] * extreme_survival
        )
        
        self.total_reward += reward
        
        self.current_state = self._get_current_state()
        observation = self._state_to_observation(self.current_state)
        
        self.step_count += 1
        terminated = self.step_count >= self.max_steps
        truncated = False
        
        step_history = {
            'step': self.step_count,
            'reward': reward,
            'total_reward': self.total_reward,
            'total_renewable': total_renewable,
            'energy_demand': energy_demand,
            'unmet_demand': unmet_demand,
            'battery_soc': battery_status['soc'],
            'hydrogen_storage': hydrogen_storage,
            'is_extreme': is_extreme,
            'environment': env_assessment['current_environment']
        }
        self.history.append(step_history)
        
        info = {
            'step': self.step_count,
            'total_reward': self.total_reward,
            'unmet_demand': unmet_demand,
            'energy_efficiency': energy_efficiency,
            'environment': env_assessment
        }
        
        return observation, reward, terminated, truncated, info

    def _calculate_efficiency(self, 
                                total_renewable: float,
                                demand: float,
                                unmet: float) -> float:
        """计算能源效率"""
        if total_renewable <= 0:
            return 0.0
        effective = demand - unmet
        return effective / total_renewable if total_renewable > 0 else 0.0

    def render(self, mode: str = 'human'):
        """渲染环境状态"""
        if self.current_state is None:
            return
        
        if mode == 'human':
            print(f"\nStep {self.step_count}:")
            print(f"  环境: T={self.current_state.env_temperature:.1f}°C, "
                  f"风速={self.current_state.env_wind_speed:.1f}m/s, "
                  f"辐照度={self.current_state.env_solar_radiation:.0f}W/m²")
            print(f"  电池: SOC={self.current_state.battery_soc:.2%}, "
                  f"电压={self.current_state.battery_voltage:.1f}V")
            print(f"  氢能: 存储={self.current_state.hydrogen_storage_kg:.1f}kg")
            print(f"  需求: {self.current_state.energy_demand:.1f}kW")
            print(f"  累计奖励: {self.total_reward:.2f}")

    def get_history(self) -> List[Dict]:
        """获取训练历史"""
        return self.history

    def get_statistics(self) -> Dict:
        """获取统计信息"""
        if not self.history:
            return {}
        
        df = type('obj', (object,), {'__getitem__': lambda s, k: [h[k] for h in self.history]})
        
        unmet_demands = [h['unmet_demand'] for h in self.history]
        total_unmet = sum(unmet_demands)
        outage_count = sum(1 for u in unmet_demands if u > 0.1)
        
        efficiencies = [h.get('energy_efficiency', 0) for h in self.history]
        avg_efficiency = sum(efficiencies) / len(efficiencies) if efficiencies else 0
        
        extreme_count = sum(1 for h in self.history if h.get('is_extreme', False))
        
        return {
            'total_steps': self.step_count,
            'total_reward': self.total_reward,
            'avg_reward': self.total_reward / max(self.step_count, 1),
            'total_unmet_demand': total_unmet,
            'outage_count': outage_count,
            'avg_energy_efficiency': avg_efficiency,
            'extreme_event_count': extreme_count
        }
