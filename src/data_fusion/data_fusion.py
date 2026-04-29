"""
数据加载模块 - 用于加载南极秦岭站的多源数据
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Union
from datetime import datetime, timedelta


class DataLoader:
    """
    多源数据加载器
    支持加载气象、地理、能源产出与消耗等多维度数据
    """

    def __init__(self, data_dir: Optional[Union[str, Path]] = None):
        self.data_dir = Path(data_dir) if data_dir else Path.cwd() / "data"
        self._ensure_data_dir()

    def _ensure_data_dir(self):
        """确保数据目录存在"""
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def load_meteorological_data(self, 
                                    start_date: Optional[str] = None,
                                    end_date: Optional[str] = None,
                                    station_name: str = "Qinling") -> pd.DataFrame:
        """
        加载气象数据
        包含：风速、风向、气温、湿度、太阳辐射、降水等
        
        参数:
            start_date: 开始日期 (YYYY-MM-DD)
            end_date: 结束日期 (YYYY-MM-DD)
            station_name: 站点名称
            
        返回:
            包含气象数据的DataFrame
        """
        data_file = self.data_dir / f"{station_name}_meteorological.csv"
        
        if data_file.exists():
            df = pd.read_csv(data_file, parse_dates=['timestamp'])
        else:
            df = self._generate_sample_meteorological_data(
                start_date, end_date, station_name
            )
        
        if start_date:
            df = df[df['timestamp'] >= pd.to_datetime(start_date)]
        if end_date:
            df = df[df['timestamp'] <= pd.to_datetime(end_date)]
            
        return df.set_index('timestamp')

    def load_geographical_data(self, station_name: str = "Qinling") -> Dict:
        """
        加载地理数据
        包含：经纬度、海拔、地形特征、太阳能照射角度等
        
        参数:
            station_name: 站点名称
            
        返回:
            包含地理信息的字典
        """
        geo_data = {
            "Qinling": {
                "latitude": -69.380,
                "longitude": 76.364,
                "altitude": 2840,
                "timezone": "UTC+5",
                "terrain_complexity": 0.65,
                "average_wind_speed": 8.5,
                "average_solar_radiation": 180,
                "extreme_temp_min": -60,
                "extreme_temp_max": -10,
                "permafrost_depth": 450,
                "snow_coverage_days": 270
            }
        }
        
        return geo_data.get(station_name, geo_data["Qinling"])

    def load_energy_production_data(self,
                                       start_date: Optional[str] = None,
                                       end_date: Optional[str] = None,
                                       source_type: str = "all") -> pd.DataFrame:
        """
        加载能源产出数据
        包含：风能、太阳能、氢能等产出数据
        
        参数:
            start_date: 开始日期
            end_date: 结束日期
            source_type: 能源类型 (wind, solar, hydrogen, all)
            
        返回:
            包含能源产出数据的DataFrame
        """
        data_file = self.data_dir / "energy_production.csv"
        
        if data_file.exists():
            df = pd.read_csv(data_file, parse_dates=['timestamp'])
        else:
            df = self._generate_sample_energy_production_data(start_date, end_date)
        
        if start_date:
            df = df[df['timestamp'] >= pd.to_datetime(start_date)]
        if end_date:
            df = df[df['timestamp'] <= pd.to_datetime(end_date)]
        
        if source_type != "all":
            if source_type == "wind":
                df = df[['timestamp', 'wind_power', 'wind_capacity_factor']]
            elif source_type == "solar":
                df = df[['timestamp', 'solar_power', 'solar_capacity_factor']]
            elif source_type == "hydrogen":
                df = df[['timestamp', 'hydrogen_production', 'fuel_cell_output']]
                
        return df.set_index('timestamp')

    def load_energy_consumption_data(self,
                                        start_date: Optional[str] = None,
                                        end_date: Optional[str] = None) -> pd.DataFrame:
        """
        加载能源消耗数据
        包含：科研设备、生活设施、维持系统等能耗数据
        
        参数:
            start_date: 开始日期
            end_date: 结束日期
            
        返回:
            包含能源消耗数据的DataFrame
        """
        data_file = self.data_dir / "energy_consumption.csv"
        
        if data_file.exists():
            df = pd.read_csv(data_file, parse_dates=['timestamp'])
        else:
            df = self._generate_sample_consumption_data(start_date, end_date)
        
        if start_date:
            df = df[df['timestamp'] >= pd.to_datetime(start_date)]
        if end_date:
            df = df[df['timestamp'] <= pd.to_datetime(end_date)]
            
        return df.set_index('timestamp')

    def _generate_sample_meteorological_data(self,
                                               start_date: Optional[str],
                                               end_date: Optional[str],
                                               station_name: str) -> pd.DataFrame:
        """
        生成样本气象数据（用于演示）
        """
        if not start_date:
            start_date = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")
        if not end_date:
            end_date = datetime.now().strftime("%Y-%m-%d")
            
        date_range = pd.date_range(start=start_date, end=end_date, freq='H')
        n = len(date_range)
        
        np.random.seed(42)
        
        day_of_year = date_range.dayofyear
        hour_of_day = date_range.hour
        
        seasonal_factor = np.sin((day_of_year - 80) * 2 * np.pi / 365)
        daily_factor = np.sin((hour_of_day - 6) * np.pi / 12)
        daily_factor = np.clip(daily_factor, 0, 1)
        
        temperature = -30 + 15 * seasonal_factor + 5 * daily_factor + np.random.normal(0, 3, n)
        wind_speed = 8 + 4 * np.random.normal(0, 2, n) + 3 * np.abs(seasonal_factor)
        wind_speed = np.clip(wind_speed, 0, 30)
        
        solar_radiation = 200 * daily_factor * (0.6 + 0.4 * seasonal_factor) + np.random.normal(0, 30, n)
        solar_radiation = np.clip(solar_radiation, 0, 1200)
        
        humidity = 70 + 10 * np.random.normal(0, 5, n) - 5 * daily_factor
        humidity = np.clip(humidity, 30, 95)
        
        pressure = 1013 + 20 * np.random.normal(0, 5, n)
        
        df = pd.DataFrame({
            'timestamp': date_range,
            'temperature': temperature,
            'wind_speed': wind_speed,
            'wind_direction': np.random.uniform(0, 360, n),
            'solar_radiation': solar_radiation,
            'humidity': humidity,
            'pressure': pressure,
            'precipitation': np.where(np.random.random(n) < 0.1, 
                                       np.random.uniform(0, 10, n), 0),
            'cloud_cover': np.random.uniform(0, 1, n)
        })
        
        return df

    def _generate_sample_energy_production_data(self,
                                                  start_date: Optional[str],
                                                  end_date: Optional[str]) -> pd.DataFrame:
        """
        生成样本能源产出数据
        """
        if not start_date:
            start_date = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")
        if not end_date:
            end_date = datetime.now().strftime("%Y-%m-%d")
            
        date_range = pd.date_range(start=start_date, end=end_date, freq='H')
        n = len(date_range)
        
        np.random.seed(42)
        
        day_of_year = date_range.dayofyear
        hour_of_day = date_range.hour
        
        seasonal_factor = np.sin((day_of_year - 80) * 2 * np.pi / 365)
        daily_factor = np.sin((hour_of_day - 6) * np.pi / 12)
        daily_factor = np.clip(daily_factor, 0, 1)
        
        wind_capacity = 100
        wind_power = wind_capacity * np.clip(
            (8 + 4 * np.random.normal(0, 2, n)) / 12, 0, 1
        )
        wind_power = wind_power * (0.8 + 0.2 * seasonal_factor)
        
        solar_capacity = 80
        solar_power = solar_capacity * daily_factor * (0.7 + 0.3 * seasonal_factor)
        solar_power = solar_power * (0.9 + 0.1 * np.random.normal(0, 0.1, n))
        solar_power = np.clip(solar_power, 0, solar_capacity)
        
        hydrogen_efficiency = 0.65
        excess_power = np.maximum(0, wind_power + solar_power - 50)
        hydrogen_production = excess_power * hydrogen_efficiency / 33.3
        
        fuel_cell_output = np.where(
            wind_power + solar_power < 30,
            np.minimum(hydrogen_production * 33.3 * 0.6, 30 - wind_power - solar_power),
            0
        )
        
        df = pd.DataFrame({
            'timestamp': date_range,
            'wind_power': wind_power,
            'wind_capacity_factor': wind_power / wind_capacity,
            'solar_power': solar_power,
            'solar_capacity_factor': solar_power / solar_capacity,
            'hydrogen_production': hydrogen_production,
            'fuel_cell_output': fuel_cell_output,
            'total_renewable_power': wind_power + solar_power
        })
        
        return df

    def _generate_sample_consumption_data(self,
                                            start_date: Optional[str],
                                            end_date: Optional[str]) -> pd.DataFrame:
        """
        生成样本能源消耗数据
        """
        if not start_date:
            start_date = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")
        if not end_date:
            end_date = datetime.now().strftime("%Y-%m-%d")
            
        date_range = pd.date_range(start=start_date, end=end_date, freq='H')
        n = len(date_range)
        
        np.random.seed(42)
        
        hour_of_day = date_range.hour
        day_of_week = date_range.dayofweek
        
        work_hours = (hour_of_day >= 8) & (hour_of_day < 18)
        night_hours = (hour_of_day < 6) | (hour_of_day >= 22)
        weekend = day_of_week >= 5
        
        base_load = 25
        
        research_load = np.where(
            work_hours & ~weekend,
            15 + 5 * np.random.normal(0, 0.5, n),
            5 + 2 * np.random.normal(0, 0.3, n)
        )
        
        life_load = np.where(
            night_hours,
            8 + 2 * np.random.normal(0, 0.3, n),
            12 + 3 * np.random.normal(0, 0.4, n)
        )
        
        heating_factor = 1 + 0.02 * (30 - np.random.normal(-30, 15, n)) / 10
        heating_load = 10 * np.clip(heating_factor, 0.8, 1.5)
        
        df = pd.DataFrame({
            'timestamp': date_range,
            'base_load': base_load,
            'research_load': research_load,
            'life_load': life_load,
            'heating_load': heating_load,
            'total_consumption': base_load + research_load + life_load + heating_load,
            'is_work_hour': work_hours,
            'is_night': night_hours,
            'is_weekend': weekend
        })
        
        return df

    def load_all_data(self,
                       start_date: Optional[str] = None,
                       end_date: Optional[str] = None) -> Dict[str, Union[pd.DataFrame, Dict]]:
        """
        加载所有可用数据
        
        参数:
            start_date: 开始日期
            end_date: 结束日期
            
        返回:
            包含所有数据的字典
        """
        return {
            'meteorological': self.load_meteorological_data(start_date, end_date),
            'geographical': self.load_geographical_data(),
            'energy_production': self.load_energy_production_data(start_date, end_date),
            'energy_consumption': self.load_energy_consumption_data(start_date, end_date)
        }
