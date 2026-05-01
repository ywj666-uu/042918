"""
高保真数字孪生体 - 支持DRL自适应决策
整合物理模型、LSTM时序预测和深度强化学习
"""

import numpy as np
import torch
from dataclasses import dataclass
from typing import Optional, Dict, Tuple, List, Any
from datetime import datetime, timedelta
from enum import Enum
import threading

from ..physics_models.battery_second_order_model import BatterySecondOrderModel, BatteryConfig
from ..physics_models.pv_double_diode_model import PVDoubleDiodeModel
from ..physics_models.electrolyzer_electrochemical_model import (
    ElectrolyzerElectrochemicalModel,
    ElectrolyzerParams,
    FuelCellParams
)
from ..physics_models.extreme_environment_model import (
    ExtremeEnvironmentModel,
    EnvironmentConditions,
    EnvironmentType
)
from ..drl.microgrid_env import MicrogridEnv, MicrogridState, MicrogridAction
from ..drl.ppo_agent import PPOAgent
from ..drl.lstm_feature_extractor import LSTMFeatureExtractor, HybridLSTMModel


class TwinMode(Enum):
    """数字孪生运行模式"""
    SYNCHRONIZATION = "synchronization"
    PREDICTION = "prediction"
    OPTIMIZATION = "optimization"
    SCENARIO_ANALYSIS = "scenario_analysis"
    ADAPTIVE_CONTROL = "adaptive_control"


@dataclass
class HighFidelityTwinConfig:
    """高保真数字孪生配置"""
    battery_config: BatteryConfig = None
    enable_drl: bool = True
    enable_lstm_prediction: bool = True
    prediction_horizon_hours: float = 24.0
    sync_interval_seconds: float = 60.0
    enable_extreme_scenarios: bool = True


class HighFidelityDigitalTwin:
    """
    高保真数字孪生体
    
    核心功能:
    1. 高保真物理模型层 (电池二阶模型、光伏双二极管模型、电解槽电化学模型)
    2. 极端环境非线性衰减量化
    3. LSTM时序特征提取与预测
    4. DRL自适应决策与控制
    5. 实时同步与状态估计
    """
    
    def __init__(self, 
                 config: Optional[HighFidelityTwinConfig] = None,
                 drl_agent: Optional[PPOAgent] = None):
        
        self.config = config or HighFidelityTwinConfig()
        
        self._init_physics_models()
        
        self.environment_model = ExtremeEnvironmentModel()
        
        self.lstm_feature_extractor: Optional[LSTMFeatureExtractor] = None
        self.lstm_predictor: Optional[HybridLSTMModel] = None
        
        if self.config.enable_lstm_prediction:
            self._init_lstm_models()
        
        self.drl_agent = drl_agent
        self.drl_env: Optional[MicrogridEnv] = None
        
        if self.config.enable_drl:
            self._init_drl_components()
        
        self.real_system_state: Dict = {}
        self.virtual_system_state: Dict = {}
        
        self.is_synchronized = False
        self.current_mode = TwinMode.SYNCHRONIZATION
        
        self.synchronization_history: List[Dict] = []
        self.prediction_history: List[Dict] = []
        self.optimization_history: List[Dict] = []
        
        self._sync_thread: Optional[threading.Thread] = None
        self._stop_sync = threading.Event()
        
        self.operation_logs: List[Dict] = []

    def _init_physics_models(self):
        """初始化物理模型"""
        battery_config = self.config.battery_config or BatteryConfig(
            nominal_capacity_ah=1000.0,
            nominal_voltage=3.6,
            series_cells=100,
            parallel_strings=10
        )
        self.battery_model = BatterySecondOrderModel(battery_config)
        
        self.pv_model = PVDoubleDiodeModel()
        
        electrolyzer_params = ElectrolyzerParams()
        fuel_cell_params = FuelCellParams()
        self.hydrogen_model = ElectrolyzerElectrochemicalModel(
            electrolyzer_params, fuel_cell_params
        )
        self.hydrogen_model.hydrogen_storage_max_kg = 50.0
        self.hydrogen_model.hydrogen_storage_kg = 25.0

    def _init_lstm_models(self):
        """初始化LSTM模型"""
        self.lstm_feature_extractor = LSTMFeatureExtractor(
            input_size=16,
            hidden_size=128,
            num_layers=2,
            dropout=0.2
        )
        
        self.lstm_predictor = HybridLSTMModel(
            input_size=16,
            lstm_hidden_size=128,
            lstm_num_layers=2,
            output_size=64,
            dropout=0.2
        )

    def _init_drl_components(self):
        """初始化DRL组件"""
        self.drl_env = MicrogridEnv(
            max_steps=8760,
            enable_extreme_events=True
        )

    def load_drl_agent(self, 
                        state_dim: int = 16,
                        action_dim: int = 5,
                        model_path: Optional[str] = None):
        """
        加载或创建DRL智能体
        
        参数:
            state_dim: 状态维度
            action_dim: 动作维度
            model_path: 预训练模型路径
        """
        from ..drl.ppo_agent import TrainingConfig
        
        training_config = TrainingConfig(
            lr_actor=3e-4,
            lr_critic=3e-4,
            gamma=0.99,
            gae_lambda=0.95,
            clip_epsilon=0.2,
            n_epochs=10,
            batch_size=64,
            n_steps=2048
        )
        
        self.drl_agent = PPOAgent(
            state_dim=state_dim,
            action_dim=action_dim,
            config=training_config
        )
        
        if model_path:
            self.drl_agent.load(model_path)

    def update_real_system_state(self, state_data: Dict):
        """
        更新实际物理系统状态
        
        参数:
            state_data: 包含实际系统状态的字典
        """
        self.real_system_state = {
            'timestamp': datetime.now(),
            **state_data
        }
        self.is_synchronized = False

    def synchronize(self) -> Dict:
        """
        执行虚拟模型与实际系统的同步
        
        返回:
            同步结果字典
        """
        self.current_mode = TwinMode.SYNCHRONIZATION
        
        if not self.real_system_state:
            result = {
                'success': False,
                'timestamp': datetime.now(),
                'error': 'No real system state available'
            }
            return result
        
        try:
            sync_result = self._perform_high_fidelity_sync()
            
            self.is_synchronized = True
            self.current_mode = TwinMode.PREDICTION
            
            sync_record = {
                'timestamp': datetime.now(),
                'success': True,
                **sync_result
            }
            self.synchronization_history.append(sync_record)
            
            return sync_record
            
        except Exception as e:
            result = {
                'success': False,
                'timestamp': datetime.now(),
                'error': str(e)
            }
            return result

    def _perform_high_fidelity_sync(self) -> Dict:
        """
        执行高保真同步
        使用物理模型状态估计进行精确同步
        """
        real_state = self.real_system_state
        
        adjustments = {}
        
        if 'battery_soc' in real_state:
            target_soc = real_state['battery_soc']
            current_soc = self.battery_model.get_status()['soc']
            
            capacity = self.battery_model.config.nominal_capacity_ah
            voltage = self.battery_model.nominal_voltage
            
            delta_ah = (target_soc - current_soc) * capacity
            
            if delta_ah > 0:
                self.battery_model.charge(
                    charging_current_A=delta_ah,
                    duration_hours=1.0,
                    ambient_temp_C=real_state.get('temperature', -30)
                )
            elif delta_ah < 0:
                self.battery_model.discharge(
                    discharge_current_A=abs(delta_ah),
                    duration_hours=1.0,
                    ambient_temp_C=real_state.get('temperature', -30)
                )
            
            adjustments['battery_soc'] = target_soc - current_soc
        
        if 'battery_voltage' in real_state:
            self.battery_model.voltage = real_state['battery_voltage']
            adjustments['battery_voltage'] = real_state['battery_voltage']
        
        if 'hydrogen_storage_kg' in real_state:
            target_storage = real_state['hydrogen_storage_kg']
            current_storage = self.hydrogen_model.hydrogen_storage_kg
            self.hydrogen_model.hydrogen_storage_kg = target_storage
            adjustments['hydrogen_storage'] = target_storage - current_storage
        
        if 'pv_snow_coverage' in real_state:
            self.pv_model.snow_coverage = real_state['pv_snow_coverage']
            adjustments['pv_snow_coverage'] = real_state['pv_snow_coverage']
        
        self.virtual_system_state = self._get_virtual_state()
        
        sync_metrics = self._calculate_sync_quality(real_state, self.virtual_system_state)
        
        return {
            'adjustments': adjustments,
            'sync_metrics': sync_metrics,
            'real_state': real_state,
            'virtual_state': self.virtual_system_state
        }

    def _get_virtual_state(self) -> Dict:
        """获取虚拟系统当前状态"""
        battery_status = self.battery_model.get_status()
        hydrogen_status = self.hydrogen_model.get_status()
        
        return {
            'battery_soc': battery_status['soc'],
            'battery_voltage': battery_status['voltage'],
            'battery_current': battery_status['current'],
            'battery_temp': battery_status['temperature_C'],
            'hydrogen_storage_kg': hydrogen_status['hydrogen_storage_kg'],
            'electrolyzer_temp': hydrogen_status['stack_temperature'],
            'pv_snow_coverage': self.pv_model.snow_coverage,
            'timestamp': datetime.now()
        }

    def _calculate_sync_quality(self, 
                                  real_state: Dict,
                                  virtual_state: Dict) -> Dict:
        """计算同步质量指标"""
        metrics = {}
        
        for key in ['battery_soc', 'hydrogen_storage_kg', 'pv_snow_coverage']:
            if key in real_state and key in virtual_state:
                real_val = real_state[key]
                virtual_val = virtual_state[key]
                metrics[f'{key}_error'] = abs(real_val - virtual_val)
                metrics[f'{key}_relative_error'] = (
                    abs(real_val - virtual_val) / max(abs(real_val), 1e-6) * 100
                )
        
        if 'battery_soc_error' in metrics:
            metrics['overall_sync_quality'] = 1.0 - min(1.0, metrics['battery_soc_error'] * 10)
        
        return metrics

    def predict_with_lstm(self,
                           historical_data: np.ndarray,
                           prediction_steps: int = 24) -> np.ndarray:
        """
        使用LSTM进行时序预测
        
        参数:
            historical_data: 历史数据 [batch, seq_len, features]
            prediction_steps: 预测步数
            
        返回:
            预测结果
        """
        if self.lstm_predictor is None:
            raise ValueError("LSTM predictor not initialized")
        
        self.lstm_predictor.eval()
        
        with torch.no_grad():
            input_tensor = torch.FloatTensor(historical_data)
            
            if input_tensor.dim() == 2:
                input_tensor = input_tensor.unsqueeze(0)
            
            predictions, _ = self.lstm_predictor(input_tensor)
            
            return predictions.numpy()

    def predict_environment(self,
                             start_day_of_year: int,
                             hours: float = 24.0) -> List[EnvironmentConditions]:
        """
        预测环境条件
        
        参数:
            start_day_of_year: 起始年第几天
            hours: 预测时长
            
        返回:
            环境条件列表
        """
        conditions_list = []
        steps = int(hours)
        
        for step in range(steps):
            day_of_year = (start_day_of_year + step // 24) % 365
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
            
            conditions = EnvironmentConditions(
                temperature_C=temperature,
                wind_speed_m_s=wind_speed,
                solar_radiation_W_m2=solar_radiation,
                humidity_percent=70 + np.random.normal(0, 5),
                day_of_year=day_of_year,
                hour_of_day=hour_of_day
            )
            
            conditions_list.append(conditions)
        
        return conditions_list

    def get_drl_action(self, state: np.ndarray, deterministic: bool = True) -> np.ndarray:
        """
        获取DRL智能体的动作
        
        参数:
            state: 状态数组
            deterministic: 是否确定性
            
        返回:
            动作数组
        """
        if self.drl_agent is None:
            raise ValueError("DRL agent not initialized")
        
        action, _ = self.drl_agent.select_action(state, deterministic=deterministic)
        return action

    def execute_adaptive_control(self, 
                                    conditions: EnvironmentConditions,
                                    energy_demand: float) -> Dict:
        """
        执行自适应控制 (DRL驱动)
        
        参数:
            conditions: 环境条件
            energy_demand: 能源需求
            
        返回:
            控制结果
        """
        self.current_mode = TwinMode.ADAPTIVE_CONTROL
        
        env_assessment = self.environment_model.assess_environment_impact(conditions)
        
        current_state = self._build_drl_state(conditions, energy_demand)
        
        if self.drl_agent is not None and self.is_synchronized:
            action = self.get_drl_action(current_state, deterministic=True)
        else:
            action = self._get_default_action()
        
        control_result = self._execute_control_action(
            action=action,
            conditions=conditions,
            energy_demand=energy_demand
        )
        
        control_record = {
            'timestamp': datetime.now(),
            'conditions': {
                'temperature': conditions.temperature_C,
                'wind_speed': conditions.wind_speed_m_s,
                'solar_radiation': conditions.solar_radiation_W_m2,
                'environment_type': env_assessment['current_environment']
            },
            'action': action.tolist() if isinstance(action, np.ndarray) else action,
            'result': control_result,
            'energy_demand': energy_demand
        }
        
        self.operation_logs.append(control_record)
        
        return control_record

    def _build_drl_state(self, 
                          conditions: EnvironmentConditions,
                          energy_demand: float) -> np.ndarray:
        """构建DRL状态向量"""
        battery_status = self.battery_model.get_status()
        hydrogen_status = self.hydrogen_model.get_status()
        
        state = np.array([
            battery_status['soc'],
            battery_status['voltage'],
            battery_status['current'],
            battery_status['temperature_C'],
            hydrogen_status['hydrogen_storage_kg'],
            hydrogen_status['stack_temperature'],
            self.pv_model.snow_coverage,
            0.0,
            conditions.temperature_C,
            conditions.wind_speed_m_s,
            conditions.solar_radiation_W_m2,
            conditions.humidity_percent,
            conditions.visibility_km,
            conditions.day_of_year,
            conditions.hour_of_day,
            energy_demand
        ], dtype=np.float32)
        
        return state

    def _get_default_action(self) -> np.ndarray:
        """获取默认动作"""
        return np.array([0.0, 0.5, 0.5, 1.0, 0.0], dtype=np.float32)

    def _execute_control_action(self,
                                  action: np.ndarray,
                                  conditions: EnvironmentConditions,
                                  energy_demand: float) -> Dict:
        """
        执行控制动作
        
        参数:
            action: 动作向量
            conditions: 环境条件
            energy_demand: 能源需求
            
        返回:
            执行结果
        """
        battery_action = action[0]
        electrolyzer_power = action[1] * 50.0
        fuel_cell_power = action[2] * 40.0
        wind_setpoint = action[3]
        
        pv_result = self.pv_model.get_power_output(
            ambient_temp=conditions.temperature_C,
            solar_radiation=conditions.solar_radiation_W_m2,
            wind_speed=conditions.wind_speed_m_s,
            day_of_year=conditions.day_of_year,
            precipitation=conditions.precipitation_mm_h
        )
        pv_power = pv_result.get('P_mp', 0.0)
        
        wind_factor = 1.0
        wind_factor = self.environment_model.calculate_wind_turbine_degradation(
            temperature_C=conditions.temperature_C,
            wind_speed=conditions.wind_speed_m_s
        )['total_degradation_factor']
        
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
        
        wind_power *= wind_factor * wind_setpoint
        
        total_renewable = pv_power + wind_power
        
        power_balance = total_renewable - energy_demand
        
        unmet_demand = 0.0
        battery_charge_kw = 0.0
        battery_discharge_kw = 0.0
        h2_produced_kg = 0.0
        h2_used_kg = 0.0
        fc_power_kw = 0.0
        
        if power_balance > 0:
            excess = power_balance
            
            if battery_action > 0:
                max_charge_kw = 100.0 * battery_action
                charge_current = max_charge_kw / self.battery_model.nominal_voltage
                
                actual_charge_ah = self.battery_model.charge(
                    charging_current_A=charge_current,
                    duration_hours=1.0,
                    ambient_temp_C=conditions.temperature_C
                )
                
                battery_charge_kw = actual_charge_ah * self.battery_model.nominal_voltage
                excess -= battery_charge_kw
            
            if excess > 0 and electrolyzer_power > 0:
                h2_result = self.hydrogen_model.produce_hydrogen(
                    power_kw=min(excess, electrolyzer_power),
                    ambient_temp_C=conditions.temperature_C,
                    time_step_hours=1.0
                )
                h2_produced_kg = h2_result.get('hydrogen_produced_kg', 0)
                excess -= h2_result.get('power_consumed_kwh', 0)
        
        elif power_balance < 0:
            deficit = abs(power_balance)
            
            if battery_action < 0:
                max_discharge_kw = 100.0 * abs(battery_action)
                discharge_current = max_discharge_kw / self.battery_model.nominal_voltage
                
                actual_discharge_ah = self.battery_model.discharge(
                    discharge_current_A=discharge_current,
                    duration_hours=1.0,
                    ambient_temp_C=conditions.temperature_C
                )
                
                battery_discharge_kw = actual_discharge_ah * self.battery_model.nominal_voltage
                deficit -= battery_discharge_kw
            
            if deficit > 0 and fuel_cell_power > 0:
                fc_result = self.hydrogen_model.generate_power_from_hydrogen(
                    power_needed_kw=min(deficit, fuel_cell_power),
                    time_step_hours=1.0
                )
                fc_power_kw = fc_result.get('power_generated_kwh', 0)
                h2_used_kg = fc_result.get('hydrogen_consumed_kg', 0)
                deficit -= fc_power_kw
            
            if deficit > 0:
                unmet_demand = deficit
        
        energy_efficiency = self._calculate_efficiency(
            total_renewable, energy_demand, unmet_demand
        )
        
        return {
            'total_renewable_power_kw': total_renewable,
            'pv_power_kw': pv_power,
            'wind_power_kw': wind_power,
            'energy_demand_kw': energy_demand,
            'power_balance_kw': power_balance,
            'battery_charge_kw': battery_charge_kw,
            'battery_discharge_kw': battery_discharge_kw,
            'battery_soc': self.battery_model.get_status()['soc'],
            'hydrogen_produced_kg': h2_produced_kg,
            'hydrogen_used_kg': h2_used_kg,
            'hydrogen_storage_kg': self.hydrogen_model.hydrogen_storage_kg,
            'fuel_cell_power_kw': fc_power_kw,
            'unmet_demand_kw': unmet_demand,
            'energy_efficiency': energy_efficiency,
            'pv_snow_coverage': self.pv_model.snow_coverage
        }

    def _calculate_efficiency(self,
                                total_renewable: float,
                                demand: float,
                                unmet: float) -> float:
        """计算能源效率"""
        if total_renewable <= 0:
            return 0.0
        effective = demand - unmet
        return effective / total_renewable if total_renewable > 0 else 0.0

    def run_scenario_analysis(self, 
                                scenario_name: str,
                                conditions: EnvironmentConditions,
                                duration_hours: float = 24.0) -> Dict:
        """
        运行场景分析
        
        参数:
            scenario_name: 场景名称
            conditions: 环境条件
            duration_hours: 持续时长
            
        返回:
            场景分析结果
        """
        self.current_mode = TwinMode.SCENARIO_ANALYSIS
        
        original_state = self._get_virtual_state()
        
        env_assessment = self.environment_model.assess_environment_impact(conditions)
        
        baseline_power = self._estimate_baseline_power(conditions)
        
        scenario_logs = []
        total_reward = 0.0
        
        steps = int(duration_hours)
        
        for step in range(steps):
            hour_of_day = step % 24
            
            step_conditions = EnvironmentConditions(
                temperature_C=conditions.temperature_C + np.random.normal(0, 2),
                wind_speed_m_s=conditions.wind_speed_m_s + np.random.normal(0, 1),
                solar_radiation_W_m2=conditions.solar_radiation_W_m2 * (
                    1 if 6 <= hour_of_day < 18 else 0.1
                ),
                humidity_percent=conditions.humidity_percent,
                day_of_year=conditions.day_of_year,
                hour_of_day=hour_of_day
            )
            
            base_load = 25.0
            work_hours = 8 <= hour_of_day < 18
            night_hours = hour_of_day < 6 or hour_of_day >= 22
            
            research_load = 15.0 if work_hours else 5.0
            life_load = 8.0 if night_hours else 12.0
            
            temp_factor = 1 + 0.02 * (30 - step_conditions.temperature_C) / 10
            heating_load = 10.0 * np.clip(temp_factor, 0.8, 1.5)
            
            energy_demand = base_load + research_load + life_load + heating_load
            
            result = self.execute_adaptive_control(step_conditions, energy_demand)
            
            step_reward = (
                0.3 * result['energy_efficiency'] -
                1.0 * (result['unmet_demand_kw'] / max(energy_demand, 1)) +
                0.1 * (1.0 - abs(result['battery_soc'] - 0.5) * 2)
            )
            total_reward += step_reward
            
            scenario_logs.append({
                'step': step,
                'hour': hour_of_day,
                'conditions': {
                    'temperature': step_conditions.temperature_C,
                    'wind_speed': step_conditions.wind_speed_m_s,
                    'solar_radiation': step_conditions.solar_radiation_W_m2
                },
                'result': result,
                'reward': step_reward
            })
        
        final_state = self._get_virtual_state()
        
        analysis_result = {
            'scenario_name': scenario_name,
            'environment_type': env_assessment['current_environment'],
            'duration_hours': duration_hours,
            'total_reward': total_reward,
            'avg_reward': total_reward / steps if steps > 0 else 0,
            'baseline_power_estimate': baseline_power,
            'initial_state': original_state,
            'final_state': final_state,
            'step_logs': scenario_logs,
            'summary': self._summarize_scenario(scenario_logs)
        }
        
        self.optimization_history.append(analysis_result)
        
        return analysis_result

    def _estimate_baseline_power(self, conditions: EnvironmentConditions) -> Dict:
        """估计基准功率"""
        pv_result = self.pv_model.get_power_output(
            ambient_temp=conditions.temperature_C,
            solar_radiation=conditions.solar_radiation_W_m2,
            wind_speed=conditions.wind_speed_m_s,
            day_of_year=conditions.day_of_year
        )
        
        return {
            'pv_power_kw': pv_result.get('P_mp', 0.0),
            'estimated_wind_power_kw': 100.0 * min(1.0, conditions.wind_speed_m_s / 12.0)
        }

    def _summarize_scenario(self, logs: List[Dict]) -> Dict:
        """汇总场景结果"""
        if not logs:
            return {}
        
        total_unmet = sum(log['result']['unmet_demand_kw'] for log in logs)
        avg_efficiency = np.mean([log['result']['energy_efficiency'] for log in logs])
        outage_count = sum(1 for log in logs if log['result']['unmet_demand_kw'] > 0.1)
        
        total_renewable = sum(log['result']['total_renewable_power_kw'] for log in logs)
        total_demand = sum(log['result']['energy_demand_kw'] for log in logs)
        
        return {
            'total_unmet_demand_kwh': total_unmet,
            'avg_energy_efficiency': avg_efficiency,
            'outage_count': outage_count,
            'total_renewable_energy_kwh': total_renewable,
            'total_energy_demand_kwh': total_demand,
            'renewable_coverage': (total_demand - total_unmet) / total_demand if total_demand > 0 else 0
        }

    def get_current_status(self) -> Dict:
        """获取当前状态"""
        return {
            'is_synchronized': self.is_synchronized,
            'current_mode': self.current_mode.value,
            'real_system_state': self.real_system_state,
            'virtual_system_state': self.virtual_system_state,
            'sync_history_count': len(self.synchronization_history),
            'optimization_history_count': len(self.optimization_history),
            'operation_log_count': len(self.operation_logs),
            'physics_models': {
                'battery': self.battery_model.get_status(),
                'hydrogen': self.hydrogen_model.get_status(),
                'pv': {'snow_coverage': self.pv_model.snow_coverage}
            },
            'drl_available': self.drl_agent is not None,
            'lstm_available': self.lstm_predictor is not None
        }

    def reset(self):
        """重置数字孪生体"""
        self._init_physics_models()
        
        self.real_system_state = {}
        self.virtual_system_state = {}
        
        self.is_synchronized = False
        self.current_mode = TwinMode.SYNCHRONIZATION
        
        self.synchronization_history.clear()
        self.prediction_history.clear()
        self.optimization_history.clear()
        self.operation_logs.clear()
