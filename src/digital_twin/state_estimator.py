"""
数字孪生模型核心 - 实现物理系统与虚拟模型的实时同步
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Optional, Dict, List, Tuple, Callable
from datetime import datetime, timedelta
from enum import Enum
import threading
import time

from ..microgrid_sim.microgrid_scheduler import MicrogridScheduler, MicrogridConfig
from ..data_fusion.data_loader import DataLoader


class TwinState(Enum):
    """数字孪生状态枚举"""
    IDLE = "idle"
    SYNCHRONIZING = "synchronizing"
    RUNNING = "running"
    PREDICTING = "predicting"
    ANALYZING = "analyzing"
    ERROR = "error"


@dataclass
class TwinConfig:
    """数字孪生配置参数"""
    sync_interval_seconds: float = 60.0
    prediction_horizon_hours: float = 24.0
    prediction_time_step_hours: float = 1.0
    enable_real_time_sync: bool = False
    max_history_hours: float = 720.0


class DigitalTwin:
    """
    数字孪生模型
    实现物理微电网系统与虚拟仿真模型的实时同步、预测和分析
    """

    def __init__(self,
                 microgrid_config: Optional[MicrogridConfig] = None,
                 twin_config: Optional[TwinConfig] = None,
                 data_loader: Optional[DataLoader] = None):
        
        self.microgrid_config = microgrid_config or MicrogridConfig()
        self.twin_config = twin_config or TwinConfig()
        self.data_loader = data_loader or DataLoader()
        
        self.virtual_microgrid = MicrogridScheduler(self.microgrid_config)
        
        self.state = TwinState.IDLE
        self.current_time = datetime.now()
        self.is_synchronized = False
        
        self.real_system_state: Dict = {}
        self.virtual_system_state: Dict = {}
        
        self.synchronization_history: List[Dict] = []
        self.prediction_results: List[Dict] = []
        self.analysis_results: List[Dict] = []
        
        self._sync_thread: Optional[threading.Thread] = None
        self._stop_sync = threading.Event()
        
        self.state_callbacks: List[Callable] = []
        self.sync_callbacks: List[Callable] = []

    def update_real_system_state(self, state_data: Dict):
        """
        更新实际物理系统的状态数据
        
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
        self.state = TwinState.SYNCHRONIZING
        
        if not self.real_system_state:
            result = {
                'success': False,
                'timestamp': datetime.now(),
                'error': 'No real system state available'
            }
            self.state = TwinState.ERROR
            return result
        
        try:
            sync_result = self._perform_synchronization()
            
            self.is_synchronized = True
            self.state = TwinState.RUNNING
            
            sync_record = {
                'timestamp': datetime.now(),
                'success': True,
                **sync_result
            }
            self.synchronization_history.append(sync_record)
            
            self._trim_history()
            
            self._notify_sync_callbacks(sync_record)
            
            return sync_record
            
        except Exception as e:
            result = {
                'success': False,
                'timestamp': datetime.now(),
                'error': str(e)
            }
            self.state = TwinState.ERROR
            return result

    def _perform_synchronization(self) -> Dict:
        """
        执行实际的同步逻辑
        使用状态估计方法将虚拟模型调整到与实际系统一致
        """
        real_state = self.real_system_state
        virtual_state = self.virtual_microgrid.get_system_status()
        
        adjustments = {}
        
        if 'battery_soc' in real_state:
            target_soc = real_state['battery_soc']
            self.virtual_microgrid.battery_system.current_soc = target_soc
            adjustments['battery_soc'] = target_soc - virtual_state['battery']['current_soc']
            
        if 'hydrogen_storage' in real_state:
            target_storage = real_state['hydrogen_storage']
            self.virtual_microgrid.hydrogen_system.current_storage = target_storage
            adjustments['hydrogen_storage'] = target_storage - virtual_state['hydrogen']['current_storage']
            
        if 'wind_power' in real_state:
            real_wind = real_state['wind_power']
            virtual_wind = virtual_state['wind']['current_power']
            adjustments['wind_power_diff'] = real_wind - virtual_wind
            
        if 'solar_power' in real_state:
            real_solar = real_state['solar_power']
            virtual_solar = virtual_state['solar']['current_power']
            adjustments['solar_power_diff'] = real_solar - virtual_solar
        
        self.virtual_system_state = self.virtual_microgrid.get_system_status()
        
        sync_metrics = self._calculate_sync_metrics(real_state, self.virtual_system_state)
        
        return {
            'adjustments': adjustments,
            'sync_metrics': sync_metrics,
            'real_state': real_state,
            'virtual_state': self.virtual_system_state
        }

    def _calculate_sync_metrics(self, real_state: Dict, virtual_state: Dict) -> Dict:
        """
        计算同步质量指标
        """
        metrics = {}
        
        if 'battery_soc' in real_state:
            real_soc = real_state['battery_soc']
            virtual_soc = virtual_state['battery']['current_soc']
            metrics['battery_soc_error'] = abs(real_soc - virtual_soc)
            metrics['battery_soc_rmse'] = ((real_soc - virtual_soc) ** 2) ** 0.5
            
        if 'hydrogen_storage' in real_state:
            real_h2 = real_state['hydrogen_storage']
            virtual_h2 = virtual_state['hydrogen']['current_storage']
            metrics['hydrogen_storage_error'] = abs(real_h2 - virtual_h2)
            
        if 'total_renewable_power' in real_state:
            real_power = real_state['total_renewable_power']
            virtual_power = (virtual_state['wind']['current_power'] + 
                           virtual_state['solar']['current_power'])
            metrics['power_error'] = abs(real_power - virtual_power)
            metrics['relative_power_error'] = (metrics['power_error'] / 
                                              max(real_power, 1)) * 100
        
        return metrics

    def predict(self,
                forecast_hours: Optional[float] = None,
                weather_forecast: Optional[pd.DataFrame] = None,
                demand_forecast: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        执行预测仿真
        
        参数:
            forecast_hours: 预测时长 (小时)
            weather_forecast: 天气预测数据
            demand_forecast: 能源需求预测数据
            
        返回:
            预测结果DataFrame
        """
        self.state = TwinState.PREDICTING
        
        if not self.is_synchronized:
            self.synchronize()
        
        forecast_hours = forecast_hours or self.twin_config.prediction_horizon_hours
        
        prediction_microgrid = self._create_prediction_instance()
        
        if weather_forecast is None or demand_forecast is None:
            weather_forecast, demand_forecast = self._generate_forecast_data(forecast_hours)
        
        results = []
        time_steps = int(forecast_hours / self.twin_config.prediction_time_step_hours)
        
        for step in range(time_steps):
            meteo_row = weather_forecast.iloc[step] if step < len(weather_forecast) else weather_forecast.iloc[-1]
            demand_row = demand_forecast.iloc[step] if step < len(demand_forecast) else demand_forecast.iloc[-1]
            
            meteo_data = {
                'wind_speed': meteo_row.get('wind_speed', 0),
                'temperature': meteo_row.get('temperature', -30),
                'solar_radiation': meteo_row.get('solar_radiation', 0)
            }
            
            energy_demand = demand_row.get('total_consumption', 50)
            
            result = prediction_microgrid.step(
                meteo_data, energy_demand, self.twin_config.prediction_time_step_hours
            )
            result['prediction_step'] = step
            result['prediction_time'] = self.current_time + timedelta(
                hours=step * self.twin_config.prediction_time_step_hours
            )
            
            results.append(result)
        
        prediction_df = pd.DataFrame(results)
        
        prediction_record = {
            'timestamp': datetime.now(),
            'forecast_hours': forecast_hours,
            'num_steps': len(results),
            'results': prediction_df
        }
        self.prediction_results.append(prediction_record)
        
        self.state = TwinState.RUNNING
        
        return prediction_df

    def _create_prediction_instance(self) -> MicrogridScheduler:
        """
        创建用于预测的微电网实例（从当前状态克隆）
        """
        new_scheduler = MicrogridScheduler(self.microgrid_config)
        
        current_status = self.virtual_microgrid.get_system_status()
        
        new_scheduler.battery_system.current_soc = current_status['battery']['current_soc']
        new_scheduler.hydrogen_system.current_storage = current_status['hydrogen']['current_storage']
        
        return new_scheduler

    def _generate_forecast_data(self, hours: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        生成预测数据（当没有实际预测数据时使用）
        """
        import numpy as np
        
        time_steps = int(hours / self.twin_config.prediction_time_step_hours)
        date_range = pd.date_range(
            start=self.current_time,
            periods=time_steps,
            freq=f'{int(self.twin_config.prediction_time_step_hours * 60)}min'
        )
        
        hour_of_day = date_range.hour
        day_of_year = date_range.dayofyear
        
        seasonal_factor = np.sin((day_of_year - 80) * 2 * np.pi / 365)
        daily_factor = np.sin((hour_of_day - 6) * np.pi / 12)
        daily_factor = np.clip(daily_factor, 0, 1)
        
        temperature = -30 + 15 * seasonal_factor + 5 * daily_factor + np.random.normal(0, 2, time_steps)
        wind_speed = 8 + 3 * np.random.normal(0, 1.5, time_steps) + 2 * np.abs(seasonal_factor)
        solar_radiation = 200 * daily_factor * (0.6 + 0.4 * seasonal_factor) + np.random.normal(0, 20, time_steps)
        solar_radiation = np.clip(solar_radiation, 0, 1200)
        
        weather_df = pd.DataFrame({
            'timestamp': date_range,
            'wind_speed': wind_speed,
            'temperature': temperature,
            'solar_radiation': solar_radiation
        }).set_index('timestamp')
        
        work_hours = (hour_of_day >= 8) & (hour_of_day < 18)
        night_hours = (hour_of_day < 6) | (hour_of_day >= 22)
        
        base_load = 25
        research_load = np.where(work_hours, 15 + np.random.normal(0, 2, time_steps), 5)
        life_load = np.where(night_hours, 8, 12)
        heating_factor = 1 + 0.02 * (30 - temperature) / 10
        heating_load = 10 * np.clip(heating_factor, 0.8, 1.5)
        
        total_consumption = base_load + research_load + life_load + heating_load
        
        demand_df = pd.DataFrame({
            'timestamp': date_range,
            'total_consumption': total_consumption,
            'base_load': base_load,
            'research_load': research_load,
            'life_load': life_load,
            'heating_load': heating_load
        }).set_index('timestamp')
        
        return weather_df, demand_df

    def analyze_what_if(self,
                          scenario: str,
                          parameters: Dict) -> Dict:
        """
        执行"如果-将会"分析
        
        参数:
            scenario: 场景类型
            parameters: 场景参数
            
        返回:
            分析结果字典
        """
        self.state = TwinState.ANALYZING
        
        base_results = self.predict(forecast_hours=24)
        
        analysis_microgrid = self._create_prediction_instance()
        
        scenario_results = self._apply_scenario(analysis_microgrid, scenario, parameters)
        
        comparison = self._compare_scenarios(base_results, scenario_results)
        
        analysis_record = {
            'timestamp': datetime.now(),
            'scenario': scenario,
            'parameters': parameters,
            'base_results': base_results,
            'scenario_results': scenario_results,
            'comparison': comparison
        }
        self.analysis_results.append(analysis_record)
        
        self.state = TwinState.RUNNING
        
        return analysis_record

    def _apply_scenario(self,
                         microgrid: MicrogridScheduler,
                         scenario: str,
                         parameters: Dict) -> pd.DataFrame:
        """
        应用特定场景进行分析
        """
        weather_forecast, demand_forecast = self._generate_forecast_data(24)
        
        if scenario == 'extreme_cold':
            temp_reduction = parameters.get('temp_reduction', 15)
            weather_forecast['temperature'] -= temp_reduction
            
        elif scenario == 'low_wind':
            wind_factor = parameters.get('wind_factor', 0.3)
            weather_forecast['wind_speed'] *= wind_factor
            
        elif scenario == 'high_demand':
            demand_factor = parameters.get('demand_factor', 1.5)
            demand_forecast['total_consumption'] *= demand_factor
            
        elif scenario == 'component_failure':
            component = parameters.get('component', 'wind')
            if component == 'wind':
                microgrid.wind_system.is_operational = False
            elif component == 'solar':
                microgrid.solar_system.is_operational = False
            elif component == 'battery':
                microgrid.battery_system.is_operational = False
                
        results = microgrid.run_simulation(weather_forecast, demand_forecast)
        
        return results

    def _compare_scenarios(self,
                             base_results: pd.DataFrame,
                             scenario_results: pd.DataFrame) -> Dict:
        """
        比较基准场景和测试场景
        """
        comparison = {
            'efficiency_change': (
                scenario_results['energy_efficiency'].mean() - 
                base_results['energy_efficiency'].mean()
            ),
            'unmet_demand_change': (
                scenario_results.get('unmet_demand', pd.Series([0])).sum() - 
                base_results.get('unmet_demand', pd.Series([0])).sum()
            ),
            'avg_battery_soc_change': (
                scenario_results['battery_soc'].mean() - 
                base_results['battery_soc'].mean()
            ),
            'renewable_utilization_change': (
                scenario_results['total_renewable_power'].sum() - 
                base_results['total_renewable_power'].sum()
            )
        }
        
        return comparison

    def start_real_time_sync(self):
        """
        启动实时同步线程
        """
        if self._sync_thread and self._sync_thread.is_alive():
            return
            
        self._stop_sync.clear()
        self._sync_thread = threading.Thread(target=self._sync_loop, daemon=True)
        self._sync_thread.start()
        
        self.twin_config.enable_real_time_sync = True

    def stop_real_time_sync(self):
        """
        停止实时同步线程
        """
        self._stop_sync.set()
        if self._sync_thread:
            self._sync_thread.join(timeout=5.0)
            
        self.twin_config.enable_real_time_sync = False

    def _sync_loop(self):
        """
        实时同步循环
        """
        while not self._stop_sync.is_set():
            try:
                self.synchronize()
            except Exception as e:
                print(f"Synchronization error: {e}")
                
            self._stop_sync.wait(self.twin_config.sync_interval_seconds)

    def _trim_history(self):
        """
        限制历史记录大小
        """
        max_records = int(self.twin_config.max_history_hours * 3600 / 
                         self.twin_config.sync_interval_seconds)
        
        if len(self.synchronization_history) > max_records:
            self.synchronization_history = self.synchronization_history[-max_records:]

    def _notify_sync_callbacks(self, sync_result: Dict):
        """
        通知同步回调函数
        """
        for callback in self.sync_callbacks:
            try:
                callback(sync_result)
            except Exception as e:
                print(f"Callback error: {e}")

    def add_sync_callback(self, callback: Callable):
        """
        添加同步完成回调函数
        """
        self.sync_callbacks.append(callback)

    def get_current_state(self) -> Dict:
        """
        获取数字孪生当前状态
        """
        return {
            'twin_state': self.state.value,
            'current_time': self.current_time,
            'is_synchronized': self.is_synchronized,
            'real_system_state': self.real_system_state,
            'virtual_system_state': self.virtual_system_state,
            'sync_history_count': len(self.synchronization_history),
            'prediction_count': len(self.prediction_results)
        }

    def reset(self):
        """
        重置数字孪生到初始状态
        """
        self.stop_real_time_sync()
        
        self.virtual_microgrid.reset()
        self.state = TwinState.IDLE
        self.current_time = datetime.now()
        self.is_synchronized = False
        
        self.real_system_state = {}
        self.virtual_system_state = {}
        
        self.synchronization_history.clear()
        self.prediction_results.clear()
        self.analysis_results.clear()
