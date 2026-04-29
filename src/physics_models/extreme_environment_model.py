"""
极端环境非线性衰减机制模型
量化南极极夜、极昼、极端寒潮、暴风雪对设备效率的非线性影响
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, List
from enum import Enum


class EnvironmentType(Enum):
    """环境类型枚举"""
    NORMAL = "normal"
    POLAR_NIGHT = "polar_night"
    POLAR_DAY = "polar_day"
    EXTREME_COLD = "extreme_cold"
    BLIZZARD = "blizzard"
    COMBINED_EXTREME = "combined_extreme"


@dataclass
class EnvironmentConditions:
    """环境条件参数"""
    temperature_C: float = -30.0
    wind_speed_m_s: float = 8.0
    solar_radiation_W_m2: float = 200.0
    humidity_percent: float = 70.0
    pressure_hPa: float = 1013.0
    precipitation_mm_h: float = 0.0
    visibility_km: float = 10.0
    day_of_year: int = 180
    hour_of_day: int = 12


class ExtremeEnvironmentModel:
    """
    极端环境非线性衰减模型
    
    核心功能：
    1. 量化极夜极昼对能源系统的影响
    2. 量化极端低温(-60℃)的非线性衰减
    3. 量化暴风雪遮蔽效应
    4. 综合多因素衰减评估
    """
    
    def __init__(self):
        self._initialize_temperature_models()
        self._initialize_blizzard_models()
        self._initialize_polar_day_night_models()
        
        self.current_environment = EnvironmentType.NORMAL
        self.extreme_event_history = []

    def _initialize_temperature_models(self):
        """初始化温度相关的衰减模型"""
        self.temperature_params = {
            'battery': {
                'T_opt_min': -10,
                'T_opt_max': 25,
                'T_critical': -40,
                'T_failure': -55,
                'alpha_cold': 0.03,
                'alpha_cold_steep': 0.08,
                'beta': 2.0
            },
            'solar': {
                'T_opt_min': -40,
                'T_opt_max': 25,
                'T_critical': -50,
                'temp_coeff_Voc': -0.08,
                'temp_coeff_Isc': 0.0032,
                'snow_accumulation_rate': 0.005
            },
            'wind': {
                'T_opt_min': -30,
                'T_opt_max': 40,
                'T_critical': -50,
                'T_brittle': -45,
                'lubrication_degradation': 0.02,
                'material_brittleness_factor': 0.1
            },
            'electrolyzer': {
                'T_operating_min': 50,
                'T_operating_max': 80,
                'T_startup_min': 0,
                'warmup_energy_per_degree': 0.5,
                'cold_start_penalty': 0.3
            }
        }

    def _initialize_blizzard_models(self):
        """初始化暴风雪相关模型"""
        self.blizzard_params = {
            'wind_speed_threshold': 15.0,
            'visibility_threshold': 1.0,
            'solar_attenuation_base': 0.9,
            'solar_attenuation_steep': 0.99,
            'snow_loading_rate': 0.01,
            'ice_accretion_rate': 0.005,
            'structural_load_factor': 0.15
        }

    def _initialize_polar_day_night_models(self):
        """初始化极夜极昼相关模型"""
        self.polar_params = {
            'latitude': -69.38,
            'polar_circle': -66.56,
            'polar_night_start_day': 120,
            'polar_night_end_day': 240,
            'polar_day_start_day': 300,
            'polar_day_end_day': 60,
            'transition_days': 30
        }

    def calculate_battery_temperature_degradation(self, temperature_C: float, soc: float = 0.5) -> Dict:
        """
        计算电池在低温下的非线性衰减
        
        参数:
            temperature_C: 环境温度 (°C)
            soc: 电池荷电状态 (0-1)
            
        返回:
            包含衰减因素的字典
        """
        p = self.temperature_params['battery']
        
        if temperature_C > p['T_opt_max']:
            temp_factor = 1.0 - 0.005 * (temperature_C - p['T_opt_max'])
            degradation_mode = 'heat_degradation'
        elif p['T_opt_min'] <= temperature_C <= p['T_opt_max']:
            temp_factor = 1.0
            degradation_mode = 'optimal'
        elif p['T_critical'] <= temperature_C < p['T_opt_min']:
            delta_T = abs(temperature_C - p['T_opt_min'])
            temp_factor = 1.0 - p['alpha_cold'] * (delta_T ** p['beta'])
            degradation_mode = 'moderate_cold'
        elif p['T_failure'] <= temperature_C < p['T_critical']:
            delta_T = abs(temperature_C - p['T_critical'])
            base_factor = 1.0 - p['alpha_cold'] * (abs(p['T_critical'] - p['T_opt_min']) ** p['beta'])
            temp_factor = base_factor - p['alpha_cold_steep'] * delta_T
            degradation_mode = 'extreme_cold'
        else:
            temp_factor = 0.0
            degradation_mode = 'failure'
        
        temp_factor = max(0.0, min(1.0, temp_factor))
        
        soc_factor = 1.0
        if temperature_C < -30:
            if soc < 0.3:
                soc_factor = 0.7 + 0.3 * (soc / 0.3)
            elif soc > 0.8:
                soc_factor = 1.0 - 0.1 * ((soc - 0.8) / 0.2)
        
        charge_acceptance_factor = temp_factor * soc_factor
        
        internal_resistance_factor = 1.0
        if temperature_C < -20:
            delta_T = abs(temperature_C + 20)
            internal_resistance_factor = 1.0 + 0.05 * delta_T
        
        capacity_retention = temp_factor
        
        return {
            'temperature_C': temperature_C,
            'degradation_mode': degradation_mode,
            'temperature_factor': temp_factor,
            'soc_factor': soc_factor,
            'charge_acceptance_factor': charge_acceptance_factor,
            'internal_resistance_factor': internal_resistance_factor,
            'capacity_retention': capacity_retention,
            'effective_power_factor': temp_factor * soc_factor
        }

    def calculate_solar_environment_degradation(self,
                                                  temperature_C: float,
                                                  solar_radiation: float,
                                                  snow_coverage: float = 0.0,
                                                  wind_speed: float = 5.0) -> Dict:
        """
        计算光伏系统的环境衰减
        
        参数:
            temperature_C: 环境温度
            solar_radiation: 太阳辐照度
            snow_coverage: 积雪覆盖率 (0-1)
            wind_speed: 风速
            
        返回:
            包含衰减因素的字典
        """
        p = self.temperature_params['solar']
        
        if temperature_C > p['T_opt_max']:
            Voc_factor = 1.0 + p['temp_coeff_Voc'] * (temperature_C - 25) / 100
            Isc_factor = 1.0 + p['temp_coeff_Isc'] * (temperature_C - 25)
            temp_power_factor = Voc_factor * Isc_factor
        elif temperature_C < p['T_critical']:
            temp_power_factor = 0.7
        else:
            temp_power_factor = 1.0
        
        snow_attenuation = np.exp(-5.0 * snow_coverage)
        snow_attenuation = max(0.01, snow_attenuation)
        
        effective_radiation = solar_radiation * snow_attenuation
        
        wind_snow_scour = min(1.0, wind_speed / 20.0)
        
        if temperature_C < 0 and snow_coverage > 0.01:
            ice_formation_factor = 1.0 - 0.01 * abs(temperature_C) * snow_coverage
        else:
            ice_formation_factor = 1.0
        
        total_degradation_factor = temp_power_factor * snow_attenuation * ice_formation_factor
        
        return {
            'temperature_C': temperature_C,
            'snow_coverage': snow_coverage,
            'temperature_factor': temp_power_factor,
            'snow_attenuation': snow_attenuation,
            'ice_formation_factor': ice_formation_factor,
            'wind_snow_scour': wind_snow_scour,
            'effective_radiation': effective_radiation,
            'total_degradation_factor': total_degradation_factor
        }

    def calculate_wind_turbine_degradation(self,
                                             temperature_C: float,
                                             wind_speed: float,
                                             ice_accretion: float = 0.0) -> Dict:
        """
        计算风力涡轮机的极端环境衰减
        
        参数:
            temperature_C: 环境温度
            wind_speed: 风速
            ice_accretion: 积冰厚度 (cm)
            
        返回:
            包含衰减因素的字典
        """
        p = self.temperature_params['wind']
        
        if temperature_C >= p['T_opt_min']:
            temp_factor = 1.0
            degradation_mode = 'normal'
        elif p['T_critical'] <= temperature_C < p['T_opt_min']:
            delta_T = abs(temperature_C - p['T_opt_min'])
            lubrication_factor = 1.0 - p['lubrication_degradation'] * delta_T
            temp_factor = lubrication_factor
            degradation_mode = 'reduced_lubrication'
        elif p['T_brittle'] <= temperature_C < p['T_critical']:
            lubrication_factor = 1.0 - p['lubrication_degradation'] * abs(p['T_critical'] - p['T_opt_min'])
            delta_brittle = abs(temperature_C - p['T_critical'])
            brittleness_factor = 1.0 - p['material_brittleness_factor'] * (delta_brittle / 5.0)
            temp_factor = lubrication_factor * brittleness_factor
            degradation_mode = 'material_brittleness'
        else:
            temp_factor = 0.5
            degradation_mode = 'extreme_risk'
        
        ice_factor = 1.0
        if ice_accretion > 0:
            ice_factor = 1.0 - 0.1 * ice_accretion
            ice_factor = max(0.3, ice_factor)
        
        cut_out_speed = 25.0
        if wind_speed > cut_out_speed:
            overspeed_factor = 0.0
        elif wind_speed > cut_out_speed * 0.8:
            overspeed_factor = 1.0 - 0.5 * (wind_speed - cut_out_speed * 0.8) / (cut_out_speed * 0.2)
        else:
            overspeed_factor = 1.0
        
        total_factor = temp_factor * ice_factor * overspeed_factor
        total_factor = max(0.0, min(1.0, total_factor))
        
        return {
            'temperature_C': temperature_C,
            'wind_speed': wind_speed,
            'degradation_mode': degradation_mode,
            'temperature_factor': temp_factor,
            'ice_factor': ice_factor,
            'overspeed_factor': overspeed_factor,
            'total_degradation_factor': total_factor,
            'recommended_operation': total_factor > 0.5
        }

    def calculate_polar_day_night_factor(self, day_of_year: int) -> Dict:
        """
        计算极夜极昼效应因子
        
        参数:
            day_of_year: 一年中的第几天 (1-365)
            
        返回:
            包含极夜极昼影响的字典
        """
        p = self.polar_params
        
        axial_tilt = 23.44 * np.pi / 180
        lat_rad = abs(p['latitude']) * np.pi / 180
        
        solar_declination = axial_tilt * np.sin(
            2 * np.pi * (day_of_year - 81) / 365
        )
        
        tan_term = -np.tan(lat_rad) * np.tan(solar_declination)
        
        if tan_term >= 1:
            day_length_ratio = 0.0
            season = 'polar_night'
        elif tan_term <= -1:
            day_length_ratio = 1.0
            season = 'polar_day'
        else:
            day_length_ratio = np.arccos(tan_term) / np.pi
            season = 'transition'
        
        effective_irradiance_factor = day_length_ratio
        
        if season == 'polar_night':
            irradiance_factor = 0.02
        elif season == 'polar_day':
            irradiance_factor = 0.8 + 0.2 * np.sin(2 * np.pi * (day_of_year - 350) / 365)
        else:
            irradiance_factor = day_length_ratio * (
                0.5 + 0.5 * np.sin(2 * np.pi * (day_of_year - 81) / 365)
            )
        
        return {
            'day_of_year': day_of_year,
            'season': season,
            'day_length_ratio': day_length_ratio,
            'effective_irradiance_factor': irradiance_factor,
            'solar_declination_deg': solar_declination * 180 / np.pi,
            'is_polar_night': season == 'polar_night',
            'is_polar_day': season == 'polar_day'
        }

    def calculate_blizzard_impact(self,
                                    wind_speed: float,
                                    visibility: float,
                                    temperature_C: float,
                                    precipitation: float = 0.0) -> Dict:
        """
        计算暴风雪的影响
        
        参数:
            wind_speed: 风速 (m/s)
            visibility: 能见度 (km)
            temperature_C: 温度
            precipitation: 降水量 (mm/h)
            
        返回:
            包含暴风雪影响的字典
        """
        p = self.blizzard_params
        
        is_blizzard = (wind_speed >= p['wind_speed_threshold'] and 
                      visibility <= p['visibility_threshold'])
        
        if is_blizzard:
            intensity = min(1.0, (wind_speed - p['wind_speed_threshold']) / 10.0 + 
                           (p['visibility_threshold'] - visibility) / p['visibility_threshold'])
            
            solar_attenuation = p['solar_attenuation_base'] + p['solar_attenuation_steep'] * intensity
            solar_attenuation = min(0.99, solar_attenuation)
            
            snow_loading = p['snow_loading_rate'] * precipitation * intensity
            ice_accretion = p['ice_accretion_rate'] * (temperature_C < -5) * intensity
            
            structural_risk = intensity * p['structural_load_factor']
            
            operational_recommendation = 'shutdown' if intensity > 0.7 else 'reduced_operation'
            
        else:
            intensity = 0.0
            solar_attenuation = 0.0
            snow_loading = 0.0
            ice_accretion = 0.0
            structural_risk = 0.0
            operational_recommendation = 'normal'
        
        return {
            'is_blizzard': is_blizzard,
            'blizzard_intensity': intensity,
            'solar_attenuation': 1.0 - solar_attenuation,
            'snow_loading_rate': snow_loading,
            'ice_accretion_rate': ice_accretion,
            'structural_risk_factor': structural_risk,
            'operational_recommendation': operational_recommendation,
            'wind_speed': wind_speed,
            'visibility': visibility
        }

    def assess_environment_impact(self, conditions: EnvironmentConditions) -> Dict:
        """
        综合评估环境对整个微电网系统的影响
        
        参数:
            conditions: 环境条件
            
        返回:
            包含系统级影响评估的字典
        """
        polar_info = self.calculate_polar_day_night_factor(conditions.day_of_year)
        
        blizzard_info = self.calculate_blizzard_impact(
            conditions.wind_speed_m_s,
            conditions.visibility_km,
            conditions.temperature_C,
            conditions.precipitation_mm_h
        )
        
        battery_impact = self.calculate_battery_temperature_degradation(
            conditions.temperature_C
        )
        
        snow_coverage = min(1.0, blizzard_info['snow_loading_rate'] * 24)
        solar_impact = self.calculate_solar_environment_degradation(
            conditions.temperature_C,
            conditions.solar_radiation_W_m2,
            snow_coverage=snow_coverage,
            wind_speed=conditions.wind_speed_m_s
        )
        
        ice_accretion = blizzard_info['ice_accretion_rate'] * 10
        wind_impact = self.calculate_wind_turbine_degradation(
            conditions.temperature_C,
            conditions.wind_speed_m_s,
            ice_accretion=ice_accretion
        )
        
        electrolyzer_impact = {
            'can_operate': conditions.temperature_C >= 0,
            'warmup_required': conditions.temperature_C < 50,
            'warmup_energy_needed': max(0, 50 - conditions.temperature_C) * 0.5
        }
        
        environment_types = []
        if polar_info['is_polar_night']:
            environment_types.append(EnvironmentType.POLAR_NIGHT)
        if polar_info['is_polar_day']:
            environment_types.append(EnvironmentType.POLAR_DAY)
        if conditions.temperature_C < -50:
            environment_types.append(EnvironmentType.EXTREME_COLD)
        if blizzard_info['is_blizzard']:
            environment_types.append(EnvironmentType.BLIZZARD)
        
        if len(environment_types) > 1:
            self.current_environment = EnvironmentType.COMBINED_EXTREME
        elif len(environment_types) == 1:
            self.current_environment = environment_types[0]
        else:
            self.current_environment = EnvironmentType.NORMAL
        
        system_availability = (
            0.25 * battery_impact['effective_power_factor'] +
            0.25 * solar_impact['total_degradation_factor'] +
            0.25 * wind_impact['total_degradation_factor'] +
            0.25 * (1.0 if electrolyzer_impact['can_operate'] else 0.5)
        )
        
        return {
            'current_environment': self.current_environment.value,
            'environment_types': [e.value for e in environment_types],
            'polar_info': polar_info,
            'blizzard_info': blizzard_info,
            'component_impacts': {
                'battery': battery_impact,
                'solar': solar_impact,
                'wind': wind_impact,
                'electrolyzer': electrolyzer_impact
            },
            'system_availability_estimate': system_availability,
            'conditions': {
                'temperature_C': conditions.temperature_C,
                'wind_speed_m_s': conditions.wind_speed_m_s,
                'solar_radiation_W_m2': conditions.solar_radiation_W_m2,
                'day_of_year': conditions.day_of_year
            }
        }

    def get_extreme_scenarios(self) -> List[Dict]:
        """
        获取预设的极端场景配置
        """
        return [
            {
                'name': '极端寒潮 (-60°C)',
                'type': 'extreme_cold',
                'conditions': {
                    'temperature_C': -60,
                    'wind_speed_m_s': 5,
                    'solar_radiation_W_m2': 100,
                    'humidity_percent': 30,
                    'visibility_km': 10,
                    'day_of_year': 180
                },
                'description': '模拟南极冬季极端低温场景'
            },
            {
                'name': '暴风雪天气',
                'type': 'blizzard',
                'conditions': {
                    'temperature_C': -35,
                    'wind_speed_m_s': 25,
                    'solar_radiation_W_m2': 50,
                    'humidity_percent': 90,
                    'visibility_km': 0.5,
                    'precipitation_mm_h': 5,
                    'day_of_year': 200
                },
                'description': '模拟暴风雪遮蔽场景'
            },
            {
                'name': '极夜期',
                'type': 'polar_night',
                'conditions': {
                    'temperature_C': -50,
                    'wind_speed_m_s': 10,
                    'solar_radiation_W_m2': 0,
                    'humidity_percent': 60,
                    'visibility_km': 10,
                    'day_of_year': 180
                },
                'description': '模拟南极极夜期'
            },
            {
                'name': '极昼期',
                'type': 'polar_day',
                'conditions': {
                    'temperature_C': -20,
                    'wind_speed_m_s': 6,
                    'solar_radiation_W_m2': 400,
                    'humidity_percent': 50,
                    'visibility_km': 15,
                    'day_of_year': 360
                },
                'description': '模拟南极极昼期'
            },
            {
                'name': '复合极端场景',
                'type': 'combined',
                'conditions': {
                    'temperature_C': -55,
                    'wind_speed_m_s': 20,
                    'solar_radiation_W_m2': 10,
                    'humidity_percent': 80,
                    'visibility_km': 0.8,
                    'precipitation_mm_h': 3,
                    'day_of_year': 190
                },
                'description': '模拟极夜+暴风雪+极端低温复合场景'
            }
        ]
