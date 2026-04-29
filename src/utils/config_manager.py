"""
配置管理模块 - 管理项目配置和参数
"""

import os
import json
from dataclasses import dataclass, field, asdict
from typing import Dict, Optional, Union
from pathlib import Path


@dataclass
class StationConfig:
    """南极秦岭站配置"""
    station_name: str = "Qinling"
    latitude: float = -69.380
    longitude: float = 76.364
    altitude: float = 2840
    timezone: str = "UTC+5"
    
    extreme_temp_min: float = -60.0
    extreme_temp_max: float = -10.0
    average_wind_speed: float = 8.5
    average_solar_radiation: float = 180


@dataclass
class SimulationConfig:
    """仿真配置"""
    time_step_hours: float = 1.0
    prediction_horizon_hours: float = 24.0
    warm_up_period_hours: float = 24.0
    
    enable_extreme_weather_scenarios: bool = True
    extreme_weather_probability: float = 0.05


@dataclass
class OptimizationConfig:
    """优化配置"""
    objective: str = "multi_objective"
    
    weights: Dict = field(default_factory=lambda: {
        'energy_efficiency': 0.4,
        'cost': 0.2,
        'reliability': 0.25,
        'emissions': 0.15
    })
    
    mpc_horizon: int = 12
    mpc_control_interval: int = 1
    
    genetic_algorithm_params: Dict = field(default_factory=lambda: {
        'population_size': 50,
        'generations': 100,
        'mutation_rate': 0.1,
        'crossover_rate': 0.7
    })


@dataclass
class ComponentConfig:
    """系统组件配置"""
    wind_power_capacity: float = 100.0
    solar_power_capacity: float = 80.0
    battery_capacity: float = 200.0
    battery_initial_soc: float = 0.5
    hydrogen_storage_capacity: float = 50.0
    hydrogen_initial_storage: float = 20.0
    electrolyzer_power: float = 50.0
    fuel_cell_power: float = 40.0


@dataclass
class DataConfig:
    """数据配置"""
    data_directory: str = "./data"
    output_directory: str = "./output"
    
    enable_data_generation: bool = True
    sample_data_days: int = 365
    
    data_sources: Dict = field(default_factory=lambda: {
        'meteorological': 'Qinling_meteorological.csv',
        'energy_production': 'energy_production.csv',
        'energy_consumption': 'energy_consumption.csv'
    })


class ConfigManager:
    """配置管理器"""

    def __init__(self, config_file: Optional[Union[str, Path]] = None):
        self.config_file = Path(config_file) if config_file else None
        
        self.station = StationConfig()
        self.simulation = SimulationConfig()
        self.optimization = OptimizationConfig()
        self.components = ComponentConfig()
        self.data = DataConfig()
        
        if self.config_file and self.config_file.exists():
            self.load_config()
        
        self._ensure_directories()

    def _ensure_directories(self):
        """确保必要的目录存在"""
        Path(self.data.data_directory).mkdir(parents=True, exist_ok=True)
        Path(self.data.output_directory).mkdir(parents=True, exist_ok=True)

    def load_config(self, config_file: Optional[Union[str, Path]] = None):
        """从文件加载配置"""
        config_file = Path(config_file) if config_file else self.config_file
        
        if not config_file or not config_file.exists():
            raise FileNotFoundError(f"Config file not found: {config_file}")
        
        with open(config_file, 'r', encoding='utf-8') as f:
            config_data = json.load(f)
        
        if 'station' in config_data:
            self.station = StationConfig(**config_data['station'])
        if 'simulation' in config_data:
            self.simulation = SimulationConfig(**config_data['simulation'])
        if 'optimization' in config_data:
            self.optimization = OptimizationConfig(**config_data['optimization'])
        if 'components' in config_data:
            self.components = ComponentConfig(**config_data['components'])
        if 'data' in config_data:
            self.data = DataConfig(**config_data['data'])

    def save_config(self, config_file: Optional[Union[str, Path]] = None):
        """保存配置到文件"""
        config_file = Path(config_file) if config_file else self.config_file
        
        if not config_file:
            raise ValueError("No config file specified")
        
        config_data = {
            'station': asdict(self.station),
            'simulation': asdict(self.simulation),
            'optimization': asdict(self.optimization),
            'components': asdict(self.components),
            'data': asdict(self.data)
        }
        
        config_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(config_file, 'w', encoding='utf-8') as f:
            json.dump(config_data, f, indent=2, ensure_ascii=False)

    def get_all_config(self) -> Dict:
        """获取所有配置为字典"""
        return {
            'station': asdict(self.station),
            'simulation': asdict(self.simulation),
            'optimization': asdict(self.optimization),
            'components': asdict(self.components),
            'data': asdict(self.data)
        }

    def update_from_dict(self, config_dict: Dict):
        """从字典更新配置"""
        if 'station' in config_dict:
            for key, value in config_dict['station'].items():
                if hasattr(self.station, key):
                    setattr(self.station, key, value)
        
        if 'simulation' in config_dict:
            for key, value in config_dict['simulation'].items():
                if hasattr(self.simulation, key):
                    setattr(self.simulation, key, value)
        
        if 'optimization' in config_dict:
            for key, value in config_dict['optimization'].items():
                if hasattr(self.optimization, key):
                    setattr(self.optimization, key, value)
        
        if 'components' in config_dict:
            for key, value in config_dict['components'].items():
                if hasattr(self.components, key):
                    setattr(self.components, key, value)
        
        if 'data' in config_dict:
            for key, value in config_dict['data'].items():
                if hasattr(self.data, key):
                    setattr(self.data, key, value)
