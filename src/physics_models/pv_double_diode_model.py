"""
光伏阵列双二极管模型 (Double Diode Model)
高精度物理模型，考虑温度、辐照度、积雪覆盖等因素
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, Optional, Tuple


@dataclass
class PVCellParams:
    """光伏电池参数（标准测试条件STC：1000W/m², 25°C, AM1.5）"""
    I_sc_ref: float = 8.5
    V_oc_ref: float = 36.5
    I_mp_ref: float = 8.0
    V_mp_ref: float = 29.5
    N_s: int = 60
    K_i: float = 0.0032
    K_v: float = -0.08
    E_g: float = 1.12
    a_0: float = 1.0
    a_1: float = 1.2
    R_s: float = 0.25
    R_sh_ref: float = 500.0
    n: float = 1.3


@dataclass
class PVArrayConfig:
    """光伏阵列配置"""
    modules_in_series: int = 20
    modules_in_parallel: int = 5
    total_capacity_kw: float = 80.0
    tilt_angle: float = 30.0
    azimuth_angle: float = 180.0
    height_above_ground: float = 2.5


class PVDoubleDiodeModel:
    """
    光伏阵列双二极管物理模型
    
    双二极管模型公式：
    I = I_ph - I_d1 - I_d2 - I_sh
    
    其中：
    - I_ph: 光生电流
    - I_d1: 第一二极管电流（扩散电流）
    - I_d2: 第二二极管电流（复合电流）
    - I_sh: 并联电阻漏电流
    
    考虑因素：
    1. 温度依赖性
    2. 辐照度依赖性
    3. 积雪覆盖衰减
    4. 南极极夜极昼效应
    5. 低温下的性能变化
    """
    
    k = 1.380649e-23
    q = 1.602176634e-19
    T_ref = 25.0 + 273.15
    
    def __init__(self,
                 cell_params: Optional[PVCellParams] = None,
                 array_config: Optional[PVArrayConfig] = None):
        self.cell_params = cell_params or PVCellParams()
        self.array_config = array_config or PVArrayConfig()
        
        self._initialize_derived_params()
        
        self.operating_point = {'V': 0.0, 'I': 0.0, 'P': 0.0}
        self.mppt_voltage = self.cell_params.V_mp_ref * self.array_config.modules_in_series
        
        self.snow_coverage = 0.0
        self.snow_accumulation_rate = 0.005
        self.snow_melting_rate = 0.002
        
        self.operation_history = []

    def _initialize_derived_params(self):
        """初始化派生参数"""
        p = self.cell_params
        
        self.V_t_ref = (self.k * self.T_ref) / self.q
        
        self.I_d1_ref = p.I_sc_ref / (
            np.exp(p.V_oc_ref / (p.a_0 * p.N_s * self.V_t_ref)) - 1
        )
        
        self.I_d2_ref = p.I_sc_ref / (
            np.exp(p.V_oc_ref / (p.a_1 * p.N_s * self.V_t_ref)) - 1
        )
        
        self.I_ph_ref = (
            p.I_sc_ref + 
            self.I_d1_ref * (1 - np.exp(p.V_oc_ref / (p.a_0 * p.N_s * self.V_t_ref))) +
            self.I_d2_ref * (1 - np.exp(p.V_oc_ref / (p.a_1 * p.N_s * self.V_t_ref))) +
            p.V_oc_ref / p.R_sh_ref
        )

    def calculate_cell_temperature(self,
                                    ambient_temp: float,
                                    solar_radiation: float,
                                    wind_speed: float = 5.0) -> float:
        """
        计算光伏电池工作温度
        
        参数:
            ambient_temp: 环境温度 (°C)
            solar_radiation: 太阳辐照度 (W/m²)
            wind_speed: 风速 (m/s)
            
        返回:
            电池工作温度 (°C)
        """
        NOCT = 45.0
        T_amb_noct = 20.0
        G_noct = 800.0
        
        if solar_radiation <= 0:
            return ambient_temp
        
        delta_T = (NOCT - T_amb_noct) * (solar_radiation / G_noct)
        
        wind_cooling = -2.0 * (1 - np.exp(-wind_speed / 3.0))
        
        T_cell = ambient_temp + delta_T + wind_cooling
        
        return T_cell

    def calculate_temperature_dependent_params(self,
                                                 T_cell: float,
                                                 G: float) -> Dict:
        """
        计算温度相关参数
        
        参数:
            T_cell: 电池温度 (°C)
            G: 太阳辐照度 (W/m²)
            
        返回:
            包含温度相关参数的字典
        """
        p = self.cell_params
        T_cell_k = T_cell + 273.15
        
        V_t = (self.k * T_cell_k) / self.q
        
        G_ratio = G / 1000.0 if G > 0 else 0.0
        
        delta_T = T_cell - 25.0
        
        I_ph = G_ratio * (self.I_ph_ref + p.K_i * delta_T)
        
        I_d1 = self.I_d1_ref * (
            (T_cell_k / self.T_ref) ** 3 *
            np.exp(
                (self.q * p.E_g) / (p.a_0 * self.k) *
                (1 / self.T_ref - 1 / T_cell_k)
            )
        )
        
        I_d2 = self.I_d2_ref * (
            (T_cell_k / self.T_ref) ** 3 *
            np.exp(
                (self.q * p.E_g) / (p.a_1 * self.k) *
                (1 / self.T_ref - 1 / T_cell_k)
            )
        )
        
        R_sh = p.R_sh_ref * G_ratio if G_ratio > 0.1 else p.R_sh_ref * 10
        
        V_oc = (p.V_oc_ref + p.K_v * delta_T)
        I_sc = p.I_sc_ref + p.K_i * delta_T
        
        return {
            'I_ph': I_ph,
            'I_d1': I_d1,
            'I_d2': I_d2,
            'R_sh': R_sh,
            'V_t': V_t,
            'V_oc': V_oc,
            'I_sc': I_sc,
            'T_cell_k': T_cell_k
        }

    def calculate_iv_curve(self,
                            ambient_temp: float,
                            solar_radiation: float,
                            wind_speed: float = 5.0,
                            num_points: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算I-V曲线
        
        参数:
            ambient_temp: 环境温度 (°C)
            solar_radiation: 太阳辐照度 (W/m²)
            wind_speed: 风速 (m/s)
            num_points: 曲线上的点数
            
        返回:
            (电压数组, 电流数组)
        """
        if solar_radiation <= 0:
            return np.zeros(num_points), np.zeros(num_points)
        
        T_cell = self.calculate_cell_temperature(ambient_temp, solar_radiation, wind_speed)
        params = self.calculate_temperature_dependent_params(T_cell, solar_radiation)
        
        p = self.cell_params
        V_oc_array = params['V_oc'] * self.array_config.modules_in_series
        
        voltages = np.linspace(0, V_oc_array, num_points)
        currents = np.zeros(num_points)
        
        for i, V_total in enumerate(voltages):
            V_cell = V_total / self.array_config.modules_in_series
            
            I_d1 = params['I_d1'] * (
                np.exp(V_cell / (p.a_0 * p.N_s * params['V_t'])) - 1
            )
            
            I_d2 = params['I_d2'] * (
                np.exp(V_cell / (p.a_1 * p.N_s * params['V_t'])) - 1
            )
            
            I_sh = V_cell / params['R_sh']
            
            I_cell = params['I_ph'] - I_d1 - I_d2 - I_sh
            
            I_cell = max(0, I_cell)
            
            currents[i] = I_cell * self.array_config.modules_in_parallel
        
        return voltages, currents

    def find_mppt(self,
                   ambient_temp: float,
                   solar_radiation: float,
                   wind_speed: float = 5.0) -> Dict:
        """
        寻找最大功率点 (MPPT)
        
        参数:
            ambient_temp: 环境温度 (°C)
            solar_radiation: 太阳辐照度 (W/m²)
            wind_speed: 风速 (m/s)
            
        返回:
            包含最大功率点信息的字典
        """
        if solar_radiation <= 0:
            return {
                'V_mp': 0.0,
                'I_mp': 0.0,
                'P_mp': 0.0,
                'V_oc': 0.0,
                'I_sc': 0.0,
                'T_cell': ambient_temp
            }
        
        T_cell = self.calculate_cell_temperature(ambient_temp, solar_radiation, wind_speed)
        params = self.calculate_temperature_dependent_params(T_cell, solar_radiation)
        
        V_oc_array = params['V_oc'] * self.array_config.modules_in_series
        I_sc_array = params['I_sc'] * self.array_config.modules_in_parallel
        
        voltages, currents = self.calculate_iv_curve(
            ambient_temp, solar_radiation, wind_speed, num_points=200
        )
        
        powers = voltages * currents
        
        max_power_idx = np.argmax(powers)
        
        self.operating_point = {
            'V': voltages[max_power_idx],
            'I': currents[max_power_idx],
            'P': powers[max_power_idx]
        }
        
        self.mppt_voltage = voltages[max_power_idx]
        
        return {
            'V_mp': voltages[max_power_idx],
            'I_mp': currents[max_power_idx],
            'P_mp': powers[max_power_idx],
            'V_oc': V_oc_array,
            'I_sc': I_sc_array,
            'T_cell': T_cell,
            'fill_factor': powers[max_power_idx] / (V_oc_array * I_sc_array) if V_oc_array * I_sc_array > 0 else 0
        }

    def update_snow_coverage(self,
                               temperature: float,
                               precipitation: float,
                               wind_speed: float,
                               time_step_hours: float = 1.0) -> float:
        """
        更新积雪覆盖状态
        
        参数:
            temperature: 环境温度 (°C)
            precipitation: 降水量 (mm/h)
            wind_speed: 风速 (m/s)
            time_step_hours: 时间步长 (小时)
            
        返回:
            更新后的积雪覆盖率 (0-1)
        """
        if temperature < 0:
            snow_accumulation = precipitation * self.snow_accumulation_rate * time_step_hours
            wind_scour = wind_speed * 0.001 * time_step_hours
            net_change = snow_accumulation - wind_scour
            self.snow_coverage = min(1.0, self.snow_coverage + net_change)
        else:
            melting = self.snow_melting_rate * time_step_hours * (1 + temperature / 10)
            self.snow_coverage = max(0.0, self.snow_coverage - melting)
        
        return self.snow_coverage

    def calculate_snow_attenuation(self) -> float:
        """
        计算积雪覆盖导致的辐照度衰减
        
        返回:
            衰减系数 (0-1，1表示无衰减)
        """
        if self.snow_coverage <= 0:
            return 1.0
        
        attenuation = np.exp(-5.0 * self.snow_coverage)
        
        return max(0.01, attenuation)

    def calculate_polar_day_night_effect(self,
                                           day_of_year: int,
                                           latitude: float = -69.38) -> Tuple[float, float]:
        """
        计算南极极夜极昼效应
        
        参数:
            day_of_year: 一年中的第几天 (1-365)
            latitude: 纬度 (默认秦岭站纬度)
            
        返回:
            (日照时长比例, 有效辐照系数)
        """
        polar_circle = -66.56
        
        if latitude >= polar_circle:
            return 1.0, 1.0
        
        axial_tilt = 23.44 * np.pi / 180
        lat_rad = abs(latitude) * np.pi / 180
        
        solar_declination = axial_tilt * np.sin(
            2 * np.pi * (day_of_year - 81) / 365
        )
        
        tan_term = -np.tan(lat_rad) * np.tan(solar_declination)
        
        if tan_term >= 1:
            day_length_ratio = 0.0
        elif tan_term <= -1:
            day_length_ratio = 1.0
        else:
            day_length_ratio = np.arccos(tan_term) / np.pi
        
        effective_irradiance_factor = day_length_ratio * (
            0.5 + 0.5 * np.sin(2 * np.pi * (day_of_year - 81) / 365)
        )
        
        return day_length_ratio, effective_irradiance_factor

    def get_power_output(self,
                          ambient_temp: float,
                          solar_radiation: float,
                          wind_speed: float = 5.0,
                          day_of_year: Optional[int] = None,
                          precipitation: float = 0.0,
                          time_step_hours: float = 1.0) -> Dict:
        """
        获取光伏阵列功率输出（综合所有环境因素）
        
        参数:
            ambient_temp: 环境温度 (°C)
            solar_radiation: 太阳辐照度 (W/m²)
            wind_speed: 风速 (m/s)
            day_of_year: 一年中的第几天 (用于极夜极昼计算)
            precipitation: 降水量 (mm/h)
            time_step_hours: 时间步长 (小时)
            
        返回:
            包含功率输出信息的字典
        """
        effective_radiation = solar_radiation
        
        if day_of_year is not None:
            day_ratio, irradiance_factor = self.calculate_polar_day_night_effect(day_of_year)
            effective_radiation *= irradiance_factor
        
        self.update_snow_coverage(ambient_temp, precipitation, wind_speed, time_step_hours)
        snow_attenuation = self.calculate_snow_attenuation()
        effective_radiation *= snow_attenuation
        
        if ambient_temp < -40:
            temp_factor = 1.0 - 0.002 * abs(ambient_temp + 40)
            effective_radiation *= max(0.7, temp_factor)
        
        mppt_result = self.find_mppt(ambient_temp, effective_radiation, wind_speed)
        
        result = {
            **mppt_result,
            'effective_radiation': effective_radiation,
            'raw_radiation': solar_radiation,
            'snow_coverage': self.snow_coverage,
            'snow_attenuation': snow_attenuation
        }
        
        if day_of_year is not None:
            day_ratio, irradiance_factor = self.calculate_polar_day_night_effect(day_of_year)
            result['day_length_ratio'] = day_ratio
            result['irradiance_factor'] = irradiance_factor
        
        self.operation_history.append({
            'timestamp': __import__('datetime').datetime.now(),
            **result
        })
        
        return result

    def get_status(self) -> Dict:
        """获取当前状态"""
        return {
            'snow_coverage': self.snow_coverage,
            'operating_point': self.operating_point,
            'mppt_voltage': self.mppt_voltage,
            'array_config': {
                'modules_in_series': self.array_config.modules_in_series,
                'modules_in_parallel': self.array_config.modules_in_parallel,
                'total_capacity_kw': self.array_config.total_capacity_kw
            }
        }
