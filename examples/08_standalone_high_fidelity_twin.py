"""
南极秦岭站"风-光-氢"微电网 - 高保真数字孪生体
去模块化重构版本 - 所有物理逻辑直接内嵌

核心创新：
1. 电池二阶等效电路模型 (直接内嵌)
2. 光伏双二极管模型 (直接内嵌)
3. 电解槽电化学模型 (直接内嵌)
4. 基于Arrhenius方程的低温反应速率修正
5. 基于积雪深度的光伏遮蔽动态模型
6. 南极极夜极昼非线性效应
7. DRL自适应控制 (可选)

执行：python 08_standalone_high_fidelity_twin.py
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
from enum import Enum
import math
import json


# ============================================================================
# 南极秦岭站真实地理参数
# ============================================================================
QINLING_STATION_PARAMS = {
    "name": "Qinling Station",
    "latitude": -69.380,
    "longitude": 76.364,
    "altitude": 2840,
    "timezone": "UTC+5",
    
    "extreme_temp_min": -60.0,
    "extreme_temp_max": -10.0,
    "average_wind_speed": 8.5,
    "average_solar_radiation": 180,
    
    "polar_night_start_day": 120,
    "polar_night_end_day": 240,
    "polar_day_start_day": 300,
    "polar_day_end_day": 60,
    
    "permafrost_depth": 450,
    "snow_coverage_days": 270,
    
    "terrain_complexity": 0.65
}


# ============================================================================
# 物理常量
# ============================================================================
PHYSICAL_CONSTANTS = {
    "k": 1.380649e-23,
    "q": 1.602176634e-19,
    "R": 8.314,
    "F": 96485.3321,
    "T_ref": 25.0 + 273.15,
    "E_g": 1.12,
    "HHV_H2": 285.84e3,
    "LHV_H2": 241.83e3,
    "H2_ENERGY_DENSITY": 33.3
}


# ============================================================================
# 电池二阶等效电路模型 - 直接内嵌
# ============================================================================
@dataclass
class BatterySecondOrderModel:
    """
    电池二阶等效电路模型
    
    电路方程：
    V(t) = V_oc(SOC) - I(t)·R_o - V_a(t) - V_c(t)
    
    其中：
    - V_a(t): 活化极化电压 (τ_a = R_a·C_a)
    - V_c(t): 浓差极化电压 (τ_c = R_c·C_c)
    
    温度修正基于Arrhenius方程：
    k(T) = k_ref · exp(-E_a/R · (1/T - 1/T_ref))
    """
    
    nominal_capacity_ah: float = 1000.0
    nominal_voltage: float = 3.6
    series_cells: int = 100
    parallel_strings: int = 10
    
    R_o_ref: float = 0.002
    R_a_ref: float = 0.001
    R_c_ref: float = 0.003
    C_a_ref: float = 5000.0
    C_c_ref: float = 20000.0
    
    E_a_R: float = 5000.0
    
    soc: float = 0.5
    voltage: float = 3.6 * 100
    current: float = 0.0
    temperature_C: float = 25.0
    
    V_a: float = 0.0
    V_c: float = 0.0
    
    def _calculate_temperature_correction(self, T_C: float) -> Dict:
        """
        基于Arrhenius方程计算温度修正
        
        参数:
            T_C: 温度 (°C)
            
        返回:
            包含各参数温度修正因子的字典
        """
        T = T_C + 273.15
        T_ref = PHYSICAL_CONSTANTS["T_ref"]
        
        if T < 223.15:
            T = 223.15
        
        arrhenius_factor = math.exp(-self.E_a_R * (1.0 / T - 1.0 / T_ref))
        
        resistance_factor = 1.0
        if T_C < -20:
            resistance_factor = 1.0 + 0.05 * abs(T_C + 20)
        
        capacitance_factor = 1.0
        if T_C < -10:
            capacitance_factor = 1.0 - 0.02 * abs(T_C + 10)
        
        soc_factor = 1.0
        if T_C < -30:
            soc_factor = 1.0 - 0.01 * abs(T_C + 30)
        
        return {
            "arrhenius_factor": arrhenius_factor,
            "resistance_factor": resistance_factor,
            "capacitance_factor": capacitance_factor,
            "soc_factor": soc_factor,
            "T_K": T
        }
    
    def _calculate_ocv(self, soc: float, T_C: float) -> float:
        """
        计算开路电压 OCV(SOC, T)
        
        基于实验数据的OCV-SOC曲线，考虑温度依赖性
        """
        temp_correction = self._calculate_temperature_correction(T_C)
        
        ocv_coeffs = {
            'a0': 3.2,
            'a1': 0.8,
            'a2': -1.2,
            'a3': 0.6,
            'a4': -0.1
        }
        
        soc_clamped = max(0.0, min(1.0, soc))
        
        ocv = (
            ocv_coeffs['a0'] +
            ocv_coeffs['a1'] * soc_clamped +
            ocv_coeffs['a2'] * soc_clamped**2 +
            ocv_coeffs['a3'] * soc_clamped**3 +
            ocv_coeffs['a4'] * soc_clamped**4
        )
        
        if T_C < 25:
            ocv -= 0.001 * (25 - T_C)
        
        total_ocv = ocv * self.series_cells
        
        return total_ocv
    
    def _update_rc_states(self, current_A: float, dt_hours: float, T_C: float):
        """
        更新RC网络状态
        
        差分方程：
        V_a(t+dt) = V_a(t)·e^(-dt/τ_a) + I·R_a·(1 - e^(-dt/τ_a))
        V_c(t+dt) = V_c(t)·e^(-dt/τ_c) + I·R_c·(1 - e^(-dt/τ_c))
        """
        temp_correction = self._calculate_temperature_correction(T_C)
        
        R_a = self.R_a_ref * temp_correction['resistance_factor']
        R_c = self.R_c_ref * temp_correction['resistance_factor']
        C_a = self.C_a_ref * temp_correction['capacitance_factor']
        C_c = self.C_c_ref * temp_correction['capacitance_factor']
        
        tau_a = R_a * C_a / 3600
        tau_c = R_c * C_c / 3600
        
        dt = dt_hours
        
        sign = 1.0 if current_A >= 0 else -1.0
        
        if tau_a > 0:
            exp_a = math.exp(-dt / tau_a) if dt / tau_a < 20 else 0.0
            self.V_a = self.V_a * exp_a + sign * abs(current_A) * R_a * (1 - exp_a)
        else:
            self.V_a = sign * abs(current_A) * R_a
        
        if tau_c > 0:
            exp_c = math.exp(-dt / tau_c) if dt / tau_c < 20 else 0.0
            self.V_c = self.V_c * exp_c + sign * abs(current_A) * R_c * (1 - exp_c)
        else:
            self.V_c = sign * abs(current_A) * R_c
    
    def charge(self,
                charging_current_A: float,
                duration_hours: float,
                ambient_temp_C: float = 25.0) -> float:
        """
        电池充电
        
        考虑低温下的充电接受率衰减
        """
        self.temperature_C = ambient_temp_C
        temp_correction = self._calculate_temperature_correction(ambient_temp_C)
        
        charge_acceptance_factor = 1.0
        if ambient_temp_C < 0:
            charge_acceptance_factor = math.exp(0.05 * ambient_temp_C)
        if ambient_temp_C < -30:
            charge_acceptance_factor *= 0.5
        
        actual_current = charging_current_A * charge_acceptance_factor
        
        self.current = actual_current
        
        self._update_rc_states(actual_current, duration_hours, ambient_temp_C)
        
        charge_ah = actual_current * duration_hours
        
        effective_soc_factor = temp_correction['soc_factor']
        actual_soc_increase = (charge_ah / self.nominal_capacity_ah) * effective_soc_factor
        
        self.soc = min(1.0, self.soc + actual_soc_increase)
        
        ocv = self._calculate_ocv(self.soc, ambient_temp_C)
        R_o = self.R_o_ref * temp_correction['resistance_factor']
        self.voltage = ocv + actual_current * R_o + self.V_a + self.V_c
        
        return actual_current * duration_hours
    
    def discharge(self,
                   discharge_current_A: float,
                   duration_hours: float,
                   ambient_temp_C: float = 25.0) -> float:
        """
        电池放电
        
        考虑低温下的放电能力衰减
        """
        self.temperature_C = ambient_temp_C
        temp_correction = self._calculate_temperature_correction(ambient_temp_C)
        
        discharge_factor = 1.0
        if ambient_temp_C < -10:
            discharge_factor = 1.0 - 0.02 * abs(ambient_temp_C + 10)
        discharge_factor = max(0.3, discharge_factor)
        
        actual_current = discharge_current_A * discharge_factor
        
        self.current = -actual_current
        
        self._update_rc_states(-actual_current, duration_hours, ambient_temp_C)
        
        discharge_ah = actual_current * duration_hours
        
        effective_soc_factor = temp_correction['soc_factor']
        actual_soc_decrease = (discharge_ah / self.nominal_capacity_ah) / effective_soc_factor
        
        self.soc = max(0.0, self.soc - actual_soc_decrease)
        
        ocv = self._calculate_ocv(self.soc, ambient_temp_C)
        R_o = self.R_o_ref * temp_correction['resistance_factor']
        self.voltage = ocv - actual_current * R_o - self.V_a - self.V_c
        
        return actual_current * duration_hours
    
    def calculate_temperature_degradation(self, T_C: float) -> Dict:
        """
        计算温度衰减因子
        
        返回详细的温度影响分析
        """
        temp_correction = self._calculate_temperature_correction(T_C)
        
        degradation_mode = "optimal"
        if T_C > 40:
            degradation_mode = "heat_stress"
        elif T_C >= -10:
            degradation_mode = "normal"
        elif T_C >= -30:
            degradation_mode = "moderate_cold"
        elif T_C >= -50:
            degradation_mode = "extreme_cold"
        else:
            degradation_mode = "critical_cold"
        
        total_factor = (
            temp_correction['arrhenius_factor'] *
            temp_correction['soc_factor']
        )
        
        if T_C < -40:
            total_factor *= 0.5
        elif T_C < -20:
            total_factor *= 0.75
        
        return {
            "temperature_C": T_C,
            "degradation_mode": degradation_mode,
            "temperature_factor": temp_correction['arrhenius_factor'],
            "resistance_factor": temp_correction['resistance_factor'],
            "capacitance_factor": temp_correction['capacitance_factor'],
            "soc_factor": temp_correction['soc_factor'],
            "charge_acceptance_factor": temp_correction['arrhenius_factor'] * temp_correction['soc_factor'],
            "total_factor": max(0.1, min(1.0, total_factor))
        }
    
    def get_status(self) -> Dict:
        """获取电池状态"""
        return {
            "soc": self.soc,
            "voltage": self.voltage,
            "current": self.current,
            "temperature_C": self.temperature_C,
            "V_activation": self.V_a,
            "V_concentration": self.V_c,
            "nominal_capacity_ah": self.nominal_capacity_ah,
            "series_cells": self.series_cells,
            "parallel_strings": self.parallel_strings
        }
    
    def reset(self):
        """重置电池状态"""
        self.soc = 0.5
        self.voltage = self.nominal_voltage * self.series_cells
        self.current = 0.0
        self.temperature_C = 25.0
        self.V_a = 0.0
        self.V_c = 0.0


# ============================================================================
# 光伏双二极管模型 - 直接内嵌
# ============================================================================
@dataclass
class PVDoubleDiodeModel:
    """
    光伏阵列双二极管模型
    
    模型方程：
    I = I_ph - I_d1 - I_d2 - I_sh
    
    其中：
    - I_ph: 光生电流
    - I_d1 = I_o1·[exp(qV/(a_1kT)) - 1]  扩散电流
    - I_d2 = I_o2·[exp(qV/(a_2kT)) - 1]  复合电流
    - I_sh = (V + I·R_s) / R_sh           漏电流
    
    创新点：
    1. 基于积雪深度的动态遮蔽模型
    2. 南极极夜极昼效应
    3. 低温下的性能修正
    """
    
    I_sc_ref: float = 8.5
    V_oc_ref: float = 36.5
    I_mp_ref: float = 8.0
    V_mp_ref: float = 29.5
    N_s: int = 60
    
    K_i: float = 0.0032
    K_v: float = -0.08
    
    a_0: float = 1.0
    a_1: float = 1.2
    R_s: float = 0.25
    R_sh_ref: float = 500.0
    
    modules_in_series: int = 20
    modules_in_parallel: int = 5
    
    snow_coverage: float = 0.0
    snow_depth_cm: float = 0.0
    
    def _calculate_snow_attenuation(self) -> float:
        """
        基于积雪深度的光伏遮蔽动态模型
        
        衰减模型：
        attenuation = exp(-α·snow_depth - β·snow_coverage²)
        
        其中：
        - α: 深度衰减系数 (cm^-1)
        - β: 覆盖衰减系数
        """
        alpha_depth = 0.15
        beta_coverage = 5.0
        
        depth_attenuation = math.exp(-alpha_depth * self.snow_depth_cm)
        
        coverage_attenuation = math.exp(-beta_coverage * self.snow_coverage**2)
        
        total_attenuation = depth_attenuation * coverage_attenuation
        
        if self.snow_coverage > 0.9:
            total_attenuation *= 0.5
        
        if self.snow_depth_cm > 10:
            total_attenuation *= 0.3
        
        return max(0.01, total_attenuation)
    
    def _calculate_polar_day_night_factor(self, day_of_year: int) -> Dict:
        """
        计算南极极夜极昼效应
        
        基于太阳赤纬角和纬度计算日照时长
        """
        params = QINLING_STATION_PARAMS
        latitude = params["latitude"]
        polar_circle = -66.56
        
        if latitude >= polar_circle:
            return {
                "day_length_ratio": 1.0,
                "effective_irradiance_factor": 1.0,
                "is_polar_night": False,
                "is_polar_day": False,
                "season": "normal"
            }
        
        axial_tilt = 23.44 * math.pi / 180
        lat_rad = abs(latitude) * math.pi / 180
        
        solar_declination = axial_tilt * math.sin(
            2 * math.pi * (day_of_year - 81) / 365
        )
        
        tan_term = -math.tan(lat_rad) * math.tan(solar_declination)
        
        if tan_term >= 1:
            day_length_ratio = 0.0
            is_polar_night = True
            is_polar_day = False
            season = "polar_night"
        elif tan_term <= -1:
            day_length_ratio = 1.0
            is_polar_night = False
            is_polar_day = True
            season = "polar_day"
        else:
            day_length_ratio = math.acos(tan_term) / math.pi
            is_polar_night = False
            is_polar_day = False
            season = "transition"
        
        seasonal_factor = 0.5 + 0.5 * math.sin(2 * math.pi * (day_of_year - 81) / 365)
        
        if is_polar_night:
            effective_irradiance_factor = 0.02
        elif is_polar_day:
            effective_irradiance_factor = 0.8 + 0.2 * seasonal_factor
        else:
            effective_irradiance_factor = day_length_ratio * seasonal_factor
        
        return {
            "day_length_ratio": day_length_ratio,
            "effective_irradiance_factor": effective_irradiance_factor,
            "is_polar_night": is_polar_night,
            "is_polar_day": is_polar_day,
            "season": season,
            "solar_declination_deg": solar_declination * 180 / math.pi
        }
    
    def _calculate_cell_temperature(self,
                                      ambient_temp_C: float,
                                      solar_radiation: float,
                                      wind_speed: float = 5.0) -> float:
        """
        计算光伏电池工作温度
        
        考虑：
        - 环境温度
        - 辐照度加热
        - 风速冷却
        """
        NOCT = 45.0
        T_amb_noct = 20.0
        G_noct = 800.0
        
        if solar_radiation <= 0:
            return ambient_temp_C
        
        delta_T = (NOCT - T_amb_noct) * (solar_radiation / G_noct)
        
        wind_cooling = -2.0 * (1 - math.exp(-wind_speed / 3.0))
        
        T_cell = ambient_temp_C + delta_T + wind_cooling
        
        return T_cell
    
    def _calculate_temperature_dependent_params(self,
                                                  T_cell_C: float,
                                                  G: float) -> Dict:
        """
        计算温度相关参数
        
        基于Arrhenius方程的饱和电流温度依赖性：
        I_o(T) = I_o_ref · (T/T_ref)^3 · exp(-qE_g/(ak) · (1/T - 1/T_ref))
        """
        k = PHYSICAL_CONSTANTS["k"]
        q = PHYSICAL_CONSTANTS["q"]
        E_g = PHYSICAL_CONSTANTS["E_g"]
        T_ref = PHYSICAL_CONSTANTS["T_ref"]
        
        T_cell = T_cell_C + 273.15
        
        V_t = (k * T_cell) / q
        
        G_ratio = G / 1000.0 if G > 0 else 0.0
        
        delta_T = T_cell_C - 25
        
        I_ph = G_ratio * (self.I_sc_ref + self.K_i * delta_T)
        
        T_ratio = T_cell / T_ref
        E_g_term = (q * E_g) / (self.a_0 * k) * (1 / T_ref - 1 / T_cell)
        
        I_o1 = self.I_sc_ref / (
            math.exp(self.V_oc_ref / (self.a_0 * self.N_s * V_t)) - 1
        ) if G > 0 else 1e-10
        
        I_o2 = self.I_sc_ref / (
            math.exp(self.V_oc_ref / (self.a_1 * self.N_s * V_t)) - 1
        ) if G > 0 else 1e-10
        
        I_o1 *= (T_ratio ** 3) * math.exp(E_g_term)
        I_o2 *= (T_ratio ** 3) * math.exp(E_g_term)
        
        R_sh = self.R_sh_ref * max(1.0, G_ratio)
        
        V_oc = self.V_oc_ref + self.K_v * delta_T
        I_sc = self.I_sc_ref + self.K_i * delta_T
        
        return {
            "I_ph": I_ph,
            "I_o1": I_o1,
            "I_o2": I_o2,
            "R_sh": R_sh,
            "V_t": V_t,
            "V_oc": V_oc,
            "I_sc": I_sc,
            "T_cell": T_cell
        }
    
    def _find_mppt_newton(self,
                           ambient_temp_C: float,
                           solar_radiation: float,
                           wind_speed: float = 5.0) -> Dict:
        """
        使用牛顿法寻找最大功率点
        
        目标：找到V使dP/dV = 0
        """
        if solar_radiation <= 0:
            return {
                "V_mp": 0.0,
                "I_mp": 0.0,
                "P_mp": 0.0,
                "V_oc": 0.0,
                "I_sc": 0.0,
                "T_cell": ambient_temp_C,
                "fill_factor": 0.0
            }
        
        T_cell = self._calculate_cell_temperature(ambient_temp_C, solar_radiation, wind_speed)
        params = self._calculate_temperature_dependent_params(T_cell, solar_radiation)
        
        V_t = params["V_t"]
        V_oc_module = params["V_oc"] * self.modules_in_series
        I_sc_array = params["I_sc"] * self.modules_in_parallel
        
        V = V_oc_module * 0.7
        max_iter = 50
        tolerance = 1e-6
        
        for _ in range(max_iter):
            V_module = V / self.modules_in_series
            
            exp1 = math.exp(V_module / (self.a_0 * self.N_s * V_t))
            exp2 = math.exp(V_module / (self.a_1 * self.N_s * V_t))
            
            I_d1 = params["I_o1"] * (exp1 - 1)
            I_d2 = params["I_o2"] * (exp2 - 1)
            I_sh = (V_module + I_d1 * self.R_s) / params["R_sh"]
            
            I = params["I_ph"] - I_d1 - I_d2 - I_sh
            I_array = I * self.modules_in_parallel
            
            dId1_dV = params["I_o1"] * exp1 / (self.a_0 * self.N_s * V_t * self.modules_in_series)
            dId2_dV = params["I_o2"] * exp2 / (self.a_1 * self.N_s * V_t * self.modules_in_series)
            dIsh_dV = 1.0 / (params["R_sh"] * self.modules_in_series)
            
            dI_dV = -dId1_dV - dId2_dV - dIsh_dV
            
            P = V * I_array
            dP_dV = I_array + V * dI_dV * self.modules_in_parallel
            
            if abs(dP_dV) < tolerance:
                break
            
            d2P_dV2 = 2 * dI_dV * self.modules_in_parallel + V * (-dId1_dV * exp1 * (1/(self.a_0 * self.N_s * V_t * self.modules_in_series)) - 
                                                    dId2_dV * exp2 * (1/(self.a_1 * self.N_s * V_t * self.modules_in_series)))
            
            d2P_dV2 = max(-1e-3, d2P_dV2) if d2P_dV2 < 0 else d2P_dV2
            
            if abs(d2P_dV2) > 1e-10:
                delta_V = dP_dV / d2P_dV2
                V = V - delta_V
            
            V = max(0, min(V_oc_module, V))
        
        V_mp = V
        I_mp = I_array
        P_mp = V_mp * I_mp
        
        fill_factor = P_mp / (V_oc_module * I_sc_array) if (V_oc_module * I_sc_array) > 0 else 0
        
        return {
            "V_mp": V_mp,
            "I_mp": I_mp,
            "P_mp": P_mp,
            "V_oc": V_oc_module,
            "I_sc": I_sc_array,
            "T_cell": T_cell,
            "fill_factor": fill_factor
        }
    
    def get_power_output(self,
                          ambient_temp_C: float,
                          solar_radiation: float,
                          wind_speed: float = 5.0,
                          day_of_year: Optional[int] = None,
                          precipitation: float = 0.0,
                          time_step_hours: float = 1.0) -> Dict:
        """
        获取光伏阵列功率输出 - 综合所有环境因素
        
        创新点：
        1. 积雪动态遮蔽
        2. 极夜极昼效应
        3. 低温非线性衰减
        """
        effective_radiation = solar_radiation
        
        polar_info = None
        if day_of_year is not None:
            polar_info = self._calculate_polar_day_night_factor(day_of_year)
            effective_radiation *= polar_info["effective_irradiance_factor"]
        
        if ambient_temp_C < 0 and precipitation > 0:
            self.snow_coverage = min(1.0, self.snow_coverage + 0.01 * precipitation * time_step_hours)
            self.snow_depth_cm = min(30.0, self.snow_depth_cm + 0.1 * precipitation * time_step_hours)
        elif ambient_temp_C > 0:
            melt_rate = 0.01 * ambient_temp_C * time_step_hours
            self.snow_coverage = max(0.0, self.snow_coverage - melt_rate)
            self.snow_depth_cm = max(0.0, self.snow_depth_cm - melt_rate * 10)
        
        snow_attenuation = self._calculate_snow_attenuation()
        effective_radiation *= snow_attenuation
        
        temp_factor = 1.0
        if ambient_temp_C < -40:
            temp_factor = 0.7 + 0.3 * (ambient_temp_C + 60) / 20
            temp_factor = max(0.5, temp_factor)
            effective_radiation *= temp_factor
        
        mppt_result = self._find_mppt_newton(
            ambient_temp_C=ambient_temp_C,
            solar_radiation=effective_radiation,
            wind_speed=wind_speed
        )
        
        result = {
            **mppt_result,
            "effective_radiation": effective_radiation,
            "raw_radiation": solar_radiation,
            "snow_coverage": self.snow_coverage,
            "snow_depth_cm": self.snow_depth_cm,
            "snow_attenuation": snow_attenuation,
            "temperature_factor": temp_factor
        }
        
        if polar_info is not None:
            result.update({
                "day_length_ratio": polar_info["day_length_ratio"],
                "effective_irradiance_factor": polar_info["effective_irradiance_factor"],
                "is_polar_night": polar_info["is_polar_night"],
                "is_polar_day": polar_info["is_polar_day"],
                "season": polar_info["season"]
            })
        
        return result


# ============================================================================
# 电解槽电化学模型 - 直接内嵌
# ============================================================================
@dataclass
class ElectrolyzerElectrochemicalModel:
    """
    电解槽电化学模型
    
    核心方程：
    V_cell = E_rev + η_act_anode + η_act_cathode + η_ohmic + η_conc
    
    其中：
    - E_rev: 可逆电压 (能斯特方程)
    - η_act: 活化过电位 (巴特勒-沃尔默方程 → 塔菲尔方程)
    - η_ohmic: 欧姆过电位
    - η_conc: 浓差过电位
    
    创新点：
    1. 基于Arrhenius方程的低温反应动力学
    2. 南极环境下的低温启动特性
    """
    
    rated_power_kw: float = 50.0
    rated_current_A: float = 250.0
    rated_voltage_V: float = 200.0
    
    operating_temp_min: float = 50.0
    operating_temp_max: float = 80.0
    operating_pressure_bar: float = 30.0
    
    cell_count: int = 100
    electrode_area_cm2: float = 1000.0
    
    anode_exchange_current_density: float = 1e-7
    cathode_exchange_current_density: float = 1e-3
    anode_transfer_coeff: float = 0.5
    cathode_transfer_coeff: float = 0.5
    
    membrane_conductivity: float = 0.1
    membrane_thickness_cm: float = 0.018
    ohmic_resistance_ohm: float = 0.0002
    
    current_stack_temp: float = 25.0
    is_operating: bool = False
    
    hydrogen_storage_kg: float = 0.0
    hydrogen_storage_max_kg: float = 50.0
    
    E_activation: float = 50000.0
    
    def _calculate_reversible_voltage(self,
                                       temperature_C: float,
                                       pressure_bar: float = 30.0) -> float:
        """
        计算可逆电压 (能斯特方程)
        
        2H₂O → 2H₂ + O₂
        
        E_rev(T,p) = E°(T) + (RT/(2F)) · ln(p_H2 · sqrt(p_O2) / a_H2O)
        """
        T = temperature_C + 273.15
        p = pressure_bar
        
        delta_H_ref = PHYSICAL_CONSTANTS["HHV_H2"]
        delta_S_ref = -163.2
        
        delta_H = delta_H_ref + 50.0 * max(0, T - 298.15)
        delta_S = delta_S_ref + 0.1 * max(0, T - 298.15)
        
        E_0_T = (-delta_H + T * delta_S) / (2 * PHYSICAL_CONSTANTS["F"])
        
        R = PHYSICAL_CONSTANTS["R"]
        F = PHYSICAL_CONSTANTS["F"]
        
        p_H2 = p
        p_O2 = p / 2
        
        nernst_term = (R * T) / (2 * F) * math.log(
            (p_H2 * math.sqrt(p_O2)) / 1.0
        )
        
        E_rev = E_0_T + nernst_term
        
        return max(1.2, E_rev)
    
    def _calculate_activation_overpotential(self,
                                             current_density: float,
                                             temperature_C: float,
                                             is_anode: bool = True) -> float:
        """
        计算活化过电位
        
        巴特勒-沃尔默方程简化（塔菲尔方程）：
        η = (RT/(αF)) · ln(i/i_0(T))
        
        其中交换电流密度的温度依赖性（Arrhenius方程）：
        i_0(T) = i_0,ref · exp(-E_act/R · (1/T - 1/T_ref))
        """
        R = PHYSICAL_CONSTANTS["R"]
        F = PHYSICAL_CONSTANTS["F"]
        T_ref = PHYSICAL_CONSTANTS["T_ref"]
        
        T = temperature_C + 273.15
        if T < 223.15:
            T = 223.15
        
        if is_anode:
            i_0_ref = self.anode_exchange_current_density
            alpha = self.anode_transfer_coeff
        else:
            i_0_ref = self.cathode_exchange_current_density
            alpha = self.cathode_transfer_coeff
        
        E_act_R = self.E_activation / R
        
        arrhenius_factor = math.exp(-E_act_R * (1.0 / T - 1.0 / T_ref))
        i_0_T = i_0_ref * arrhenius_factor
        
        if current_density <= 0:
            return 0.0
        
        current_density_clamped = max(1e-10, current_density)
        i_0_clamped = max(1e-15, i_0_T)
        
        eta_act = (R * T) / (alpha * F) * math.log(current_density_clamped / i_0_clamped)
        
        return max(0.0, eta_act)
    
    def _calculate_ohmic_overpotential(self,
                                        current_A: float,
                                        temperature_C: float) -> float:
        """
        计算欧姆过电位
        
        考虑膜电导率的温度依赖性
        """
        temp_factor = 1.0
        if temperature_C < 50:
            temp_factor = 1.0 + 0.02 * (50 - temperature_C)
        
        membrane_resistance = self.membrane_thickness_cm / (
            self.membrane_conductivity / temp_factor
        ) / self.electrode_area_cm2
        
        total_resistance = self.ohmic_resistance_ohm + membrane_resistance
        
        eta_ohmic = current_A * total_resistance * self.cell_count
        
        return eta_ohmic
    
    def _calculate_concentration_overpotential(self,
                                                 current_density: float,
                                                 current_density_limit: float = 2.0) -> float:
        """
        计算浓差过电位
        
        η_conc = (RT/(2F)) · ln(1 - i/i_lim)
        """
        if current_density <= 0:
            return 0.0
        
        if current_density >= current_density_limit * 0.99:
            return float('inf')
        
        eta_conc = 0.05 * math.log(1 / (1 - current_density / current_density_limit))
        
        return max(0.0, eta_conc)
    
    def calculate_cell_voltage(self,
                                 current_A: float,
                                 temperature_C: float) -> Dict:
        """
        计算电解槽单体电压和总电压
        
        返回详细的电压分解
        """
        if current_A <= 0:
            return {
                'total_voltage': 0.0,
                'cell_voltage': 0.0,
                'reversible_voltage': 0.0,
                'activation_anode': 0.0,
                'activation_cathode': 0.0,
                'ohmic': 0.0,
                'concentration': 0.0,
                'current_density': 0.0,
                'current_A': current_A
            }
        
        current_density = current_A / self.electrode_area_cm2
        
        E_rev = self._calculate_reversible_voltage(temperature_C, self.operating_pressure_bar)
        
        eta_act_anode = self._calculate_activation_overpotential(
            current_density, temperature_C, is_anode=True
        )
        
        eta_act_cathode = self._calculate_activation_overpotential(
            current_density, temperature_C, is_anode=False
        )
        
        eta_ohmic = self._calculate_ohmic_overpotential(current_A, temperature_C)
        
        eta_conc = self._calculate_concentration_overpotential(current_density)
        
        cell_voltage = E_rev + eta_act_anode + eta_act_cathode + eta_ohmic / self.cell_count + eta_conc
        
        total_voltage = cell_voltage * self.cell_count
        
        return {
            'total_voltage': total_voltage,
            'cell_voltage': cell_voltage,
            'reversible_voltage': E_rev,
            'activation_anode': eta_act_anode,
            'activation_cathode': eta_act_cathode,
            'ohmic': eta_ohmic,
            'concentration': eta_conc,
            'current_density': current_density,
            'current_A': current_A
        }
    
    def calculate_hydrogen_production_rate(self,
                                             current_A: float,
                                             faraday_efficiency: float = 0.95) -> float:
        """
        计算产氢速率
        
        基于法拉第定律：
        摩尔数/秒 = (I * N * η_F) / (2 * F)
        """
        mol_per_second = (current_A * self.cell_count * faraday_efficiency) / (
            2 * PHYSICAL_CONSTANTS["F"]
        )
        
        kg_per_second = mol_per_second * 2.016e-3
        
        kg_per_hour = kg_per_second * 3600
        
        return kg_per_hour
    
    def produce_hydrogen(self,
                          power_kw: float,
                          ambient_temp_C: float,
                          time_step_hours: float = 1.0) -> Dict:
        """
        执行制氢操作
        
        考虑：
        1. 低温启动预热需求
        2. 工作温度范围
        3. 储氢容量限制
        """
        if power_kw <= 0:
            return {
                'hydrogen_produced_kg': 0.0,
                'power_consumed_kwh': 0.0,
                'efficiency': 0.0,
                'stack_temp': self.current_stack_temp,
                'is_operating': False,
                'operation_mode': 'idle',
                'hydrogen_storage_kg': self.hydrogen_storage_kg
            }
        
        if ambient_temp_C < 0 and self.current_stack_temp < self.operating_temp_min:
            warmup_energy = 5.0 * time_step_hours
            actual_power = power_kw - warmup_energy
            temp_rise = min(30, power_kw * 0.5 * time_step_hours)
            self.current_stack_temp = min(self.operating_temp_min,
                                          self.current_stack_temp + temp_rise)
            
            if self.current_stack_temp < self.operating_temp_min:
                return {
                    'hydrogen_produced_kg': 0.0,
                    'power_consumed_kwh': power_kw * time_step_hours,
                    'efficiency': 0.0,
                    'stack_temp': self.current_stack_temp,
                    'is_operating': False,
                    'operation_mode': 'warmup',
                    'hydrogen_storage_kg': self.hydrogen_storage_kg
                }
        
        self.is_operating = True
        
        operating_temp = max(self.operating_temp_min,
                            min(self.operating_temp_max,
                               self.current_stack_temp + 
                               (self.operating_temp_min - self.current_stack_temp) * 0.1))
        self.current_stack_temp = operating_temp
        
        rated_voltage = self.rated_voltage_V
        current_A = (power_kw * 1000) / rated_voltage if rated_voltage > 0 else 0
        current_A = min(current_A, self.rated_current_A)
        
        voltage_result = self.calculate_cell_voltage(current_A, operating_temp)
        actual_voltage = voltage_result['total_voltage']
        
        actual_power_kw = (actual_voltage * current_A) / 1000
        
        h2_rate = self.calculate_hydrogen_production_rate(current_A)
        h2_produced_kg = h2_rate * time_step_hours
        
        storage_space = self.hydrogen_storage_max_kg - self.hydrogen_storage_kg
        actual_h2_produced = min(h2_produced_kg, storage_space)
        
        if actual_h2_produced < h2_produced_kg:
            efficiency_factor = actual_h2_produced / h2_produced_kg if h2_produced_kg > 0 else 0
            actual_power_kw *= efficiency_factor
        
        self.hydrogen_storage_kg += actual_h2_produced
        
        hhv = PHYSICAL_CONSTANTS["HHV_H2"] / 3.6
        energy_output = actual_h2_produced * hhv
        efficiency = energy_output / (actual_power_kw * time_step_hours) if actual_power_kw > 0 else 0
        
        return {
            'hydrogen_produced_kg': actual_h2_produced,
            'power_consumed_kwh': actual_power_kw * time_step_hours,
            'efficiency': max(0.0, min(1.0, efficiency)),
            'stack_temp': self.current_stack_temp,
            'is_operating': True,
            'operation_mode': 'producing',
            'voltage_breakdown': voltage_result,
            'hydrogen_storage_kg': self.hydrogen_storage_kg
        }
    
    def generate_power_from_hydrogen(self,
                                        power_needed_kw: float,
                                        time_step_hours: float = 1.0) -> Dict:
        """
        使用燃料电池从氢气发电
        
        逆过程：2H₂ + O₂ → 2H₂O
        """
        if self.hydrogen_storage_kg <= 0:
            return {
                'power_generated_kwh': 0.0,
                'power_generated_kw': 0.0,
                'hydrogen_consumed_kg': 0.0,
                'efficiency': 0.0,
                'hydrogen_remaining_kg': self.hydrogen_storage_kg
            }
        
        efficiency = 0.55
        h2_energy_density_kwh_kg = PHYSICAL_CONSTANTS["H2_ENERGY_DENSITY"]
        
        h2_needed_kg = (power_needed_kw * time_step_hours) / (h2_energy_density_kwh_kg * efficiency)
        
        actual_h2_used = min(h2_needed_kg, self.hydrogen_storage_kg)
        
        actual_power_kwh = actual_h2_used * h2_energy_density_kwh_kg * efficiency
        
        self.hydrogen_storage_kg -= actual_h2_used
        
        return {
            'power_generated_kwh': actual_power_kwh,
            'power_generated_kw': actual_power_kwh / time_step_hours if time_step_hours > 0 else 0,
            'hydrogen_consumed_kg': actual_h2_used,
            'efficiency': efficiency,
            'hydrogen_remaining_kg': self.hydrogen_storage_kg
        }


# ============================================================================
# 极端环境模型 - 直接内嵌
# ============================================================================
class ExtremeEnvironmentModel:
    """
    极端环境非线性衰减模型
    
    核心功能：
    1. 量化南极极夜极昼效应
    2. 量化-60°C极端低温的非线性衰减
    3. 量化暴风雪遮蔽效应
    4. 综合多因素衰减评估
    """
    
    def __init__(self):
        self.station_params = QINLING_STATION_PARAMS
        
        self.component_params = {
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
                'snow_accumulation_rate': 0.005,
                'snow_attenuation_base': 0.9
            },
            'wind': {
                'T_brittle': -45,
                'lubrication_degradation': 0.02
            },
            'electrolyzer': {
                'T_operating_min': 50,
                'warmup_energy_per_degree': 0.5
            }
        }
        
        self.blizzard_params = {
            'wind_speed_threshold': 15.0,
            'visibility_threshold': 1.0,
            'solar_attenuation_base': 0.5,
            'solar_attenuation_steep': 0.49
        }
    
    def calculate_battery_temperature_degradation(self, temperature_C: float, soc: float = 0.5) -> Dict:
        """计算电池低温衰减"""
        p = self.component_params['battery']
        
        if temperature_C > p['T_opt_max']:
            temp_factor = 1.0 - 0.005 * (temperature_C - p['T_opt_max'])
            degradation_mode = 'heat_stress'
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
        
        internal_resistance_factor = 1.0
        if temperature_C < -20:
            delta_T = abs(temperature_C + 20)
            internal_resistance_factor = 1.0 + 0.05 * delta_T
        
        return {
            'temperature_C': temperature_C,
            'degradation_mode': degradation_mode,
            'temperature_factor': temp_factor,
            'soc_factor': soc_factor,
            'charge_acceptance_factor': temp_factor * soc_factor,
            'internal_resistance_factor': internal_resistance_factor,
            'effective_power_factor': temp_factor * soc_factor
        }
    
    def calculate_wind_turbine_degradation(self,
                                             temperature_C: float,
                                             wind_speed: float,
                                             ice_accretion: float = 0.0) -> Dict:
        """计算风机衰减"""
        p = self.component_params['wind']
        
        if temperature_C >= -30:
            temp_factor = 1.0
            degradation_mode = 'normal'
        elif -50 <= temperature_C < -30:
            delta_T = abs(temperature_C + 30)
            lubrication_factor = 1.0 - p['lubrication_degradation'] * delta_T
            temp_factor = lubrication_factor
            degradation_mode = 'reduced_lubrication'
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
        """计算极夜极昼因子"""
        params = self.station_params
        latitude = params["latitude"]
        polar_circle = -66.56
        
        if latitude >= polar_circle:
            return {
                'day_length_ratio': 1.0,
                'effective_irradiance_factor': 1.0,
                'is_polar_night': False,
                'is_polar_day': False,
                'season': 'normal',
                'solar_declination_deg': 0.0
            }
        
        axial_tilt = 23.44 * math.pi / 180
        lat_rad = abs(latitude) * math.pi / 180
        
        solar_declination = axial_tilt * math.sin(
            2 * math.pi * (day_of_year - 81) / 365
        )
        
        tan_term = -math.tan(lat_rad) * math.tan(solar_declination)
        
        if tan_term >= 1:
            day_length_ratio = 0.0
            is_polar_night = True
            is_polar_day = False
            season = "polar_night"
        elif tan_term <= -1:
            day_length_ratio = 1.0
            is_polar_night = False
            is_polar_day = True
            season = "polar_day"
        else:
            day_length_ratio = math.acos(tan_term) / math.pi
            is_polar_night = False
            is_polar_day = False
            season = "transition"
        
        seasonal_factor = 0.5 + 0.5 * math.sin(2 * math.pi * (day_of_year - 81) / 365)
        
        if is_polar_night:
            effective_irradiance_factor = 0.02
        elif is_polar_day:
            effective_irradiance_factor = 0.8 + 0.2 * seasonal_factor
        else:
            effective_irradiance_factor = day_length_ratio * seasonal_factor
        
        return {
            'day_of_year': day_of_year,
            'day_length_ratio': day_length_ratio,
            'effective_irradiance_factor': effective_irradiance_factor,
            'is_polar_night': is_polar_night,
            'is_polar_day': is_polar_day,
            'season': season,
            'solar_declination_deg': solar_declination * 180 / math.pi
        }
    
    def calculate_blizzard_impact(self,
                                    wind_speed: float,
                                    visibility: float,
                                    temperature_C: float,
                                    precipitation: float = 0.0) -> Dict:
        """计算暴风雪影响"""
        p = self.blizzard_params
        
        is_blizzard = (wind_speed >= p['wind_speed_threshold'] and 
                      visibility <= p['visibility_threshold'])
        
        if is_blizzard:
            intensity = min(1.0, (wind_speed - p['wind_speed_threshold']) / 10.0 + 
                           (p['visibility_threshold'] - visibility) / p['visibility_threshold'])
            
            solar_attenuation = p['solar_attenuation_base'] + p['solar_attenuation_steep'] * intensity
            solar_attenuation = min(0.99, solar_attenuation)
            
            snow_loading = 0.01 * precipitation * intensity
            structural_risk = intensity * 0.15
            
            operational_recommendation = 'shutdown' if intensity > 0.7 else 'reduced_operation'
        else:
            intensity = 0.0
            solar_attenuation = 0.0
            snow_loading = 0.0
            structural_risk = 0.0
            operational_recommendation = 'normal'
        
        return {
            'is_blizzard': is_blizzard,
            'blizzard_intensity': intensity,
            'solar_attenuation': 1.0 - solar_attenuation,
            'snow_loading_rate': snow_loading,
            'structural_risk_factor': structural_risk,
            'operational_recommendation': operational_recommendation,
            'wind_speed': wind_speed,
            'visibility': visibility
        }
    
    def assess_environment_impact(self,
                                    temperature_C: float,
                                    wind_speed: float,
                                    solar_radiation: float,
                                    humidity: float = 70.0,
                                    visibility: float = 10.0,
                                    precipitation: float = 0.0,
                                    day_of_year: int = 180) -> Dict:
        """综合评估环境影响"""
        polar_info = self.calculate_polar_day_night_factor(day_of_year)
        
        blizzard_info = self.calculate_blizzard_impact(
            wind_speed, visibility, temperature_C, precipitation
        )
        
        battery_impact = self.calculate_battery_temperature_degradation(temperature_C)
        
        wind_impact = self.calculate_wind_turbine_degradation(
            temperature_C, wind_speed
        )
        
        solar_factor = 1.0
        if polar_info['is_polar_night']:
            solar_factor *= 0.02
        if blizzard_info['is_blizzard']:
            solar_factor *= blizzard_info['solar_attenuation']
        
        solar_impact = {
            'temperature_factor': 1.0 if temperature_C > -50 else 0.7,
            'snow_attenuation': blizzard_info['solar_attenuation'] if blizzard_info['is_blizzard'] else 1.0,
            'total_degradation_factor': solar_factor
        }
        
        electrolyzer_impact = {
            'can_operate': temperature_C >= 0 or False,
            'warmup_required': temperature_C < self.component_params['electrolyzer']['T_operating_min'],
            'warmup_energy_needed': max(0, 50 - temperature_C) * self.component_params['electrolyzer']['warmup_energy_per_degree']
        }
        electrolyzer_impact['can_operate'] = (temperature_C >= 0 or 
                                                electrolyzer_impact['warmup_energy_needed'] < 100)
        
        environment_types = []
        if polar_info['is_polar_night']:
            environment_types.append("polar_night")
        if polar_info['is_polar_day']:
            environment_types.append("polar_day")
        if temperature_C < -50:
            environment_types.append("extreme_cold")
        if blizzard_info['is_blizzard']:
            environment_types.append("blizzard")
        
        if len(environment_types) > 1:
            current_environment = "combined_extreme"
        elif len(environment_types) == 1:
            current_environment = environment_types[0]
        else:
            current_environment = "normal"
        
        battery_factor = battery_impact['effective_power_factor']
        solar_factor_val = solar_impact['total_degradation_factor']
        wind_factor_val = wind_impact['total_degradation_factor']
        electrolyzer_factor = 1.0 if electrolyzer_impact['can_operate'] else 0.5
        
        system_availability = (
            0.25 * battery_factor +
            0.25 * solar_factor_val +
            0.25 * wind_factor_val +
            0.25 * electrolyzer_factor
        )
        
        return {
            'current_environment': current_environment,
            'environment_types': environment_types,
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
                'temperature_C': temperature_C,
                'wind_speed_m_s': wind_speed,
                'solar_radiation_W_m2': solar_radiation,
                'day_of_year': day_of_year
            }
        }


# ============================================================================
# 高保真数字孪生体 - 核心
# ============================================================================
class HighFidelityDigitalTwin:
    """
    高保真数字孪生体
    
    核心创新：
    1. 所有物理模型直接内嵌（无外部依赖）
    2. 基于Arrhenius方程的低温反应动力学
    3. 积雪深度动态遮蔽模型
    4. 极夜极昼非线性效应
    5. execute_adaptive_control深度集成
    """
    
    def __init__(self):
        self.battery = BatterySecondOrderModel(
            nominal_capacity_ah=1000.0,
            nominal_voltage=3.6,
            series_cells=100,
            parallel_strings=10
        )
        
        self.pv_model = PVDoubleDiodeModel()
        
        self.electrolyzer = ElectrolyzerElectrochemicalModel()
        self.electrolyzer.hydrogen_storage_max_kg = 50.0
        self.electrolyzer.hydrogen_storage_kg = 25.0
        
        self.environment_model = ExtremeEnvironmentModel()
        
        self.operation_logs: List[Dict] = []
        self.total_steps = 0
        
        self.real_system_state: Dict = {}
        self.is_synchronized = False
    
    def _generate_environment_conditions(self, 
                                           step: int,
                                           base_day: int = 1) -> Dict:
        """
        生成环境条件 - 基于南极真实参数
        
        考虑：
        1. 季节性变化
        2. 日变化
        3. 极端事件概率
        """
        day_of_year = (base_day + step // 24) % 365
        if day_of_year == 0:
            day_of_year = 365
        hour_of_day = step % 24
        
        seasonal_factor = math.sin(2 * math.pi * (day_of_year - 81) / 365)
        
        daily_factor = math.sin((hour_of_day - 6) * math.pi / 12)
        daily_factor = max(0.0, min(1.0, daily_factor))
        
        temperature = -30 + 15 * seasonal_factor + 5 * daily_factor
        temperature += np.random.normal(0, 3)
        
        wind_speed = 8 + 3 * np.random.normal(0, 1.5) + 2 * abs(seasonal_factor)
        wind_speed = max(0.0, min(35.0, wind_speed))
        
        solar_radiation = 200 * daily_factor * (0.6 + 0.4 * seasonal_factor)
        solar_radiation += np.random.normal(0, 30)
        solar_radiation = max(0.0, min(1200.0, solar_radiation))
        
        humidity = 70 + 10 * np.random.normal(0, 5)
        humidity = max(30.0, min(95.0, humidity))
        
        visibility = 10.0
        precipitation = 0.0
        
        if np.random.random() < 0.02:
            temperature = min(-50, temperature - 10)
        
        if np.random.random() < 0.01:
            wind_speed = min(30, wind_speed + 10)
            visibility = 0.5
            precipitation = 5.0
        
        polar_info = self.environment_model.calculate_polar_day_night_factor(day_of_year)
        if polar_info['is_polar_night']:
            solar_radiation *= 0.02
        elif polar_info['is_polar_day']:
            solar_radiation *= 1.2
        
        return {
            'temperature_C': float(temperature),
            'wind_speed': float(wind_speed),
            'solar_radiation': float(solar_radiation),
            'humidity': float(humidity),
            'visibility': float(visibility),
            'precipitation': float(precipitation),
            'day_of_year': day_of_year,
            'hour_of_day': hour_of_day,
            'polar_info': polar_info
        }
    
    def _calculate_energy_demand(self,
                                   temperature_C: float,
                                   hour_of_day: int,
                                   day_of_year: int) -> float:
        """
        计算能源需求 - 基于南极站真实负载模式
        
        考虑：
        1. 科研负载（工作时间）
        2. 生活负载（日夜变化）
        3. 加热负载（温度依赖性）
        4. 基础负载（24/7）
        """
        base_load = 25.0
        
        work_hours = 8 <= hour_of_day < 18
        night_hours = hour_of_day < 6 or hour_of_day >= 22
        
        research_load = 15.0 if work_hours else 5.0
        research_load += np.random.normal(0, 2)
        
        life_load = 8.0 if night_hours else 12.0
        life_load += np.random.normal(0, 1)
        
        temp_factor = 1 + 0.02 * (30 - temperature_C) / 10
        heating_load = 10.0 * max(0.8, min(1.5, temp_factor))
        
        polar_info = self.environment_model.calculate_polar_day_night_factor(day_of_year)
        if polar_info['is_polar_night']:
            heating_load *= 1.3
            research_load *= 0.8
        
        total_demand = base_load + research_load + life_load + heating_load
        
        return max(20.0, float(total_demand))
    
    def execute_adaptive_control(self,
                                   temperature_C: float,
                                   wind_speed: float,
                                   solar_radiation: float,
                                   energy_demand: float,
                                   day_of_year: int = 180,
                                   hour_of_day: int = 12,
                                   visibility: float = 10.0,
                                   precipitation: float = 0.0) -> Dict:
        """
        执行自适应控制 - 核心方法
        
        深度集成：
        1. 环境影响评估（直接内嵌）
        2. 可再生能源计算（电池/光伏/风机物理模型）
        3. 功率平衡与储能调度
        4. 氢能系统协调
        5. 效率计算
        
        参数:
            temperature_C: 环境温度 (°C)
            wind_speed: 风速 (m/s)
            solar_radiation: 太阳辐照度 (W/m²)
            energy_demand: 能源需求 (kW)
            day_of_year: 年第几天
            hour_of_day: 小时
            visibility: 能见度 (km)
            precipitation: 降水量 (mm/h)
            
        返回:
            完整的控制结果字典
        """
        self.total_steps += 1
        
        env_assessment = self.environment_model.assess_environment_impact(
            temperature_C=temperature_C,
            wind_speed=wind_speed,
            solar_radiation=solar_radiation,
            day_of_year=day_of_year
        )
        
        pv_result = self.pv_model.get_power_output(
            ambient_temp_C=temperature_C,
            solar_radiation=solar_radiation,
            wind_speed=wind_speed,
            day_of_year=day_of_year,
            precipitation=precipitation
        )
        pv_power_kw = pv_result.get('P_mp', 0.0) / 1000.0
        
        wind_impact = env_assessment['component_impacts']['wind']
        wind_degradation_factor = wind_impact['total_degradation_factor']
        
        rated_wind_power_kw = 100.0
        if wind_speed < 3.0:
            wind_power_kw = 0.0
        elif wind_speed >= 25.0:
            wind_power_kw = 0.0
        elif wind_speed >= 12.0:
            wind_power_kw = rated_wind_power_kw
        else:
            wind_ratio = (wind_speed ** 3 - 3 ** 3) / (12 ** 3 - 3 ** 3)
            wind_power_kw = rated_wind_power_kw * wind_ratio
        
        wind_power_kw *= wind_degradation_factor
        
        total_renewable_kw = pv_power_kw + wind_power_kw
        
        power_balance_kw = total_renewable_kw - energy_demand
        
        unmet_demand_kw = 0.0
        battery_charge_kw = 0.0
        battery_discharge_kw = 0.0
        h2_produced_kg = 0.0
        h2_used_kg = 0.0
        fc_power_kw = 0.0
        
        battery_status = self.battery.get_status()
        current_soc = battery_status['soc']
        
        if power_balance_kw > 0.1:
            excess_kw = power_balance_kw
            
            target_soc = 0.7
            if current_soc < target_soc:
                max_charge_kw = 50.0
                charge_amount_kw = min(excess_kw, max_charge_kw)
                
                charge_current_A = charge_amount_kw / battery_status['voltage'] * 1000
                actual_charge_ah = self.battery.charge(
                    charging_current_A=charge_current_A,
                    duration_hours=1.0,
                    ambient_temp_C=temperature_C
                )
                
                battery_charge_kw = actual_charge_ah * battery_status['voltage'] / 1000
                excess_kw -= battery_charge_kw
            
            if excess_kw > 0.5:
                electrolyzer_impact = env_assessment['component_impacts']['electrolyzer']
                if electrolyzer_impact['can_operate']:
                    electrolyzer_result = self.electrolyzer.produce_hydrogen(
                        power_kw=excess_kw,
                        ambient_temp_C=temperature_C,
                        time_step_hours=1.0
                    )
                    h2_produced_kg = electrolyzer_result.get('hydrogen_produced_kg', 0.0)
        
        elif power_balance_kw < -0.1:
            deficit_kw = abs(power_balance_kw)
            
            min_soc = 0.2
            if current_soc > min_soc:
                max_discharge_kw = 60.0
                discharge_amount_kw = min(deficit_kw, max_discharge_kw, 
                                          (current_soc - min_soc) * 
                                          battery_status['voltage'] * 
                                          self.battery.nominal_capacity_ah / 1000)
                
                if discharge_amount_kw > 0:
                    discharge_current_A = discharge_amount_kw / battery_status['voltage'] * 1000
                    actual_discharge_ah = self.battery.discharge(
                        discharge_current_A=discharge_current_A,
                        duration_hours=1.0,
                        ambient_temp_C=temperature_C
                    )
                    
                    battery_discharge_kw = actual_discharge_ah * battery_status['voltage'] / 1000
                    deficit_kw -= battery_discharge_kw
            
            if deficit_kw > 0.5:
                if self.electrolyzer.hydrogen_storage_kg > 0.5:
                    fc_result = self.electrolyzer.generate_power_from_hydrogen(
                        power_needed_kw=deficit_kw,
                        time_step_hours=1.0
                    )
                    fc_power_kw = fc_result.get('power_generated_kw', 0.0)
                    h2_used_kg = fc_result.get('hydrogen_consumed_kg', 0.0)
                    
                    if fc_power_kw < deficit_kw * 0.9:
                        unmet_demand_kw = deficit_kw - fc_power_kw
        
        battery_status_after = self.battery.get_status()
        
        total_supply = total_renewable_kw + battery_discharge_kw + fc_power_kw
        total_usage = energy_demand + battery_charge_kw
        
        efficiency = (total_usage - unmet_demand_kw) / total_supply if total_supply > 0 else 0.0
        efficiency = max(0.0, min(1.0, efficiency))
        
        result = {
            'step': self.total_steps,
            'env_assessment': env_assessment,
            'pv_result': pv_result,
            'power_flows': {
                'pv_power_kw': pv_power_kw,
                'wind_power_kw': wind_power_kw,
                'total_renewable_kw': total_renewable_kw,
                'energy_demand_kw': energy_demand,
                'power_balance_kw': power_balance_kw,
                'battery_charge_kw': battery_charge_kw,
                'battery_discharge_kw': battery_discharge_kw,
                'h2_produced_kg': h2_produced_kg,
                'h2_used_kg': h2_used_kg,
                'fc_power_kw': fc_power_kw,
                'unmet_demand_kw': unmet_demand_kw
            },
            'battery_status': battery_status_after,
            'h2_storage_kg': self.electrolyzer.hydrogen_storage_kg,
            'efficiency': efficiency,
            'conditions': {
                'temperature_C': temperature_C,
                'wind_speed': wind_speed,
                'solar_radiation': solar_radiation,
                'day_of_year': day_of_year,
                'hour_of_day': hour_of_day
            }
        }
        
        self.operation_logs.append(result)
        
        return result
    
    def run_simulation(self,
                        num_steps: int = 720,
                        base_day: int = 1) -> Dict:
        """
        运行仿真
        
        参数:
            num_steps: 仿真步数 (默认720步 = 30天)
            base_day: 起始日期 (年第几天)
            
        返回:
            完整的仿真结果
        """
        print(f"开始仿真，共 {num_steps} 步...")
        
        self.reset()
        
        total_renewable = 0.0
        total_demand = 0.0
        total_unmet = 0.0
        total_h2_produced = 0.0
        total_h2_used = 0.0
        
        env_summary = {
            'normal': 0,
            'polar_night': 0,
            'polar_day': 0,
            'extreme_cold': 0,
            'blizzard': 0,
            'combined_extreme': 0
        }
        
        for step in range(num_steps):
            if (step + 1) % 100 == 0:
                print(f"  进度: {step + 1}/{num_steps}")
            
            env_conditions = self._generate_environment_conditions(step, base_day)
            energy_demand = self._calculate_energy_demand(
                env_conditions['temperature_C'],
                env_conditions['hour_of_day'],
                env_conditions['day_of_year']
            )
            
            result = self.execute_adaptive_control(
                temperature_C=env_conditions['temperature_C'],
                wind_speed=env_conditions['wind_speed'],
                solar_radiation=env_conditions['solar_radiation'],
                energy_demand=energy_demand,
                day_of_year=env_conditions['day_of_year'],
                hour_of_day=env_conditions['hour_of_day'],
                visibility=env_conditions['visibility'],
                precipitation=env_conditions['precipitation']
            )
            
            total_renewable += result['power_flows']['total_renewable_kw']
            total_demand += energy_demand
            total_unmet += result['power_flows']['unmet_demand_kw']
            total_h2_produced += result['power_flows']['h2_produced_kg']
            total_h2_used += result['power_flows']['h2_used_kg']
            
            env_type = result['env_assessment']['current_environment']
            if env_type in env_summary:
                env_summary[env_type] += 1
        
        reliability = 1.0 - total_unmet / total_demand if total_demand > 0 else 1.0
        
        final_battery = self.battery.get_status()
        
        print(f"仿真完成！")
        print(f"  - 可再生能源总量: {total_renewable:.1f} kWh")
        print(f"  - 总能源需求: {total_demand:.1f} kWh")
        print(f"  - 未满足需求: {total_unmet:.1f} kWh")
        print(f"  - 系统可靠性: {reliability:.2%}")
        print(f"  - 最终电池SOC: {final_battery['soc']:.2%}")
        print(f"  - 最终储氢: {self.electrolyzer.hydrogen_storage_kg:.2f} kg")
        
        return {
            'total_steps': num_steps,
            'totals': {
                'renewable_kwh': total_renewable,
                'demand_kwh': total_demand,
                'unmet_kwh': total_unmet,
                'h2_produced_kg': total_h2_produced,
                'h2_used_kg': total_h2_used
            },
            'reliability': reliability,
            'final_state': {
                'battery_soc': final_battery['soc'],
                'h2_storage_kg': self.electrolyzer.hydrogen_storage_kg
            },
            'environment_summary': env_summary,
            'logs': self.operation_logs[-100:]
        }
    
    def reset(self):
        """重置孪生体状态"""
        self.battery.reset()
        self.pv_model.snow_coverage = 0.0
        self.pv_model.snow_depth_cm = 0.0
        self.electrolyzer.hydrogen_storage_kg = 25.0
        self.electrolyzer.current_stack_temp = 25.0
        self.electrolyzer.is_operating = False
        self.operation_logs = []
        self.total_steps = 0


# ============================================================================
# 主执行函数
# ============================================================================
def main():
    """
    主执行函数
    
    演示：
    1. 电池二阶模型在不同温度下的性能
    2. 光伏双二极管模型的I-V特性
    3. 电解槽电化学模型的电压分解
    4. 极端环境衰减评估
    5. 高保真数字孪生体仿真
    """
    print("=" * 80)
    print("南极秦岭站'风-光-氢'微电网 - 高保真数字孪生体")
    print("去模块化重构版本 - 所有物理逻辑直接内嵌")
    print("=" * 80)
    print()
    
    print("-" * 60)
    print("测试 1: 电池二阶等效电路模型 (极端低温测试)")
    print("-" * 60)
    
    battery = BatterySecondOrderModel(
        nominal_capacity_ah=1000.0,
        series_cells=100
    )
    
    temps_to_test = [25, 0, -20, -40, -55]
    for temp in temps_to_test:
        degradation = battery.calculate_temperature_degradation(temp)
        print(f"\n温度 {temp} deg C:")
        print(f"  衰减模式: {degradation['degradation_mode']}")
        print(f"  温度因子: {degradation['temperature_factor']:.3f}")
        print(f"  充电接受率: {degradation['charge_acceptance_factor']:.3f}")
        print(f"  总有效因子: {degradation['total_factor']:.3f}")
    
    print("\n充放电测试 (-30 deg C 极端低温):")
    battery.reset()
    battery.soc = 0.5
    
    charge_ah = battery.charge(
        charging_current_A=50.0,
        duration_hours=2.0,
        ambient_temp_C=-30.0
    )
    print(f"  充电 2 小时: 实际充电 {charge_ah:.1f} Ah, SOC={battery.soc:.2%}")
    
    discharge_ah = battery.discharge(
        discharge_current_A=50.0,
        duration_hours=1.0,
        ambient_temp_C=-30.0
    )
    print(f"  放电 1 小时: 实际放电 {discharge_ah:.1f} Ah, SOC={battery.soc:.2%}")
    
    print()
    print("-" * 60)
    print("测试 2: 光伏双二极管模型 (积雪遮蔽测试)")
    print("-" * 60)
    
    pv = PVDoubleDiodeModel()
    
    snow_conditions = [
        (0.0, 0.0, "无积雪"),
        (0.3, 2.0, "薄积雪"),
        (0.7, 8.0, "中厚积雪"),
        (0.95, 15.0, "厚积雪")
    ]
    
    for coverage, depth, desc in snow_conditions:
        pv.snow_coverage = coverage
        pv.snow_depth_cm = depth
        
        result = pv.get_power_output(
            ambient_temp_C=-25.0,
            solar_radiation=800.0,
            wind_speed=8.0,
            day_of_year=300
        )
        
        print(f"\n{desc}:")
        print(f"  积雪覆盖率: {coverage*100:.0f}%, 深度: {depth} cm")
        print(f"  原始辐照度: 800 W/m2")
        print(f"  有效辐照度: {result['effective_radiation']:.0f} W/m2")
        print(f"  积雪衰减因子: {result['snow_attenuation']:.3f}")
        print(f"  输出功率: {result['P_mp']/1000:.2f} kW")
        print(f"  填充因子: {result['fill_factor']:.3f}")
    
    print()
    print("-" * 60)
    print("测试 3: 电解槽电化学模型 (低温启动测试)")
    print("-" * 60)
    
    electrolyzer = ElectrolyzerElectrochemicalModel()
    electrolyzer.hydrogen_storage_kg = 0.0
    
    print("\n低温启动测试 (环境温度 -20 deg C):")
    print("  初始电堆温度: 25 deg C")
    
    for step in range(5):
        result = electrolyzer.produce_hydrogen(
            power_kw=30.0,
            ambient_temp_C=-20.0,
            time_step_hours=0.5
        )
        
        print(f"  步骤 {step+1}: 模式={result['operation_mode']}, "
              f"温度={result['stack_temp']:.1f} deg C, "
              f"产氢={result['hydrogen_produced_kg']:.3f} kg")
    
    print("\n正常工作温度下产氢:")
    electrolyzer.current_stack_temp = 65.0
    result = electrolyzer.produce_hydrogen(
        power_kw=40.0,
        ambient_temp_C=25.0,
        time_step_hours=1.0
    )
    
    print(f"  产氢量: {result['hydrogen_produced_kg']:.3f} kg")
    print(f"  效率: {result['efficiency']:.2%}")
    
    if 'voltage_breakdown' in result:
        vb = result['voltage_breakdown']
        print(f"  电压分解:")
        print(f"    可逆电压: {vb['reversible_voltage']:.2f} V")
        print(f"    阳极活化: {vb['activation_anode']:.3f} V")
        print(f"    阴极活化: {vb['activation_cathode']:.3f} V")
        print(f"    欧姆过电位: {vb['ohmic']:.3f} V")
        print(f"    总电压: {vb['total_voltage']:.2f} V")
    
    print("\n燃料电池发电测试:")
    fc_result = electrolyzer.generate_power_from_hydrogen(
        power_needed_kw=20.0,
        time_step_hours=1.0
    )
    
    print(f"  发电量: {fc_result['power_generated_kwh']:.2f} kWh")
    print(f"  耗氢量: {fc_result['hydrogen_consumed_kg']:.3f} kg")
    print(f"  剩余储氢: {fc_result['hydrogen_remaining_kg']:.3f} kg")
    
    print()
    print("-" * 60)
    print("测试 4: 极端环境衰减模型")
    print("-" * 60)
    
    env_model = ExtremeEnvironmentModel()
    
    test_scenarios = [
        {"name": "正常环境", "temp": -20, "wind": 8, "visibility": 10, "day": 180},
        {"name": "极夜期", "temp": -40, "wind": 12, "visibility": 10, "day": 180},
        {"name": "极昼期", "temp": -15, "wind": 6, "visibility": 10, "day": 330},
        {"name": "极端低温 (-55 deg C)", "temp": -55, "wind": 5, "visibility": 10, "day": 180},
        {"name": "暴风雪", "temp": -30, "wind": 20, "visibility": 0.5, "day": 180},
        {"name": "复合极端 (极夜+暴风雪+-50 deg C)", "temp": -50, "wind": 22, "visibility": 0.3, "day": 180},
    ]
    
    for scenario in test_scenarios:
        assessment = env_model.assess_environment_impact(
            temperature_C=scenario["temp"],
            wind_speed=scenario["wind"],
            solar_radiation=200,
            visibility=scenario["visibility"],
            day_of_year=scenario["day"]
        )
        
        print(f"\n场景: {scenario['name']}")
        print(f"  环境类型: {assessment['current_environment']}")
        print(f"  系统可用率估计: {assessment['system_availability_estimate']:.2%}")
        
        impacts = assessment['component_impacts']
        print(f"  各组件衰减:")
        print(f"    电池有效因子: {impacts['battery']['effective_power_factor']:.2f}")
        print(f"    光伏总衰减: {impacts['solar']['total_degradation_factor']:.2f}")
        print(f"    风机总衰减: {impacts['wind']['total_degradation_factor']:.2f}")
        print(f"    电解槽可运行: {impacts['electrolyzer']['can_operate']}")
    
    print()
    print("-" * 60)
    print("测试 5: 高保真数字孪生体完整仿真")
    print("-" * 60)
    
    print("\n初始化高保真数字孪生体...")
    
    twin = HighFidelityDigitalTwin()
    
    print("\n场景 A: 夏季过渡季节 (30天仿真)")
    print("-" * 40)
    result_summer = twin.run_simulation(num_steps=720, base_day=300)
    
    print("\n场景 B: 极夜期极端环境 (30天仿真)")
    print("-" * 40)
    twin.reset()
    result_winter = twin.run_simulation(num_steps=720, base_day=180)
    
    print()
    print("=" * 80)
    print("仿真结果对比")
    print("=" * 80)
    
    print(f"\n{'指标':<20} {'夏季过渡':<15} {'极夜极端':<15}")
    print("-" * 50)
    print(f"{'总可再生能源 (kWh)':<20} {result_summer['totals']['renewable_kwh']:<15.1f} {result_winter['totals']['renewable_kwh']:<15.1f}")
    print(f"{'总能源需求 (kWh)':<20} {result_summer['totals']['demand_kwh']:<15.1f} {result_winter['totals']['demand_kwh']:<15.1f}")
    print(f"{'未满足需求 (kWh)':<20} {result_summer['totals']['unmet_kwh']:<15.1f} {result_winter['totals']['unmet_kwh']:<15.1f}")
    print(f"{'系统可靠性':<20} {result_summer['reliability']:<15.2%} {result_winter['reliability']:<15.2%}")
    print(f"{'最终电池SOC':<20} {result_summer['final_state']['battery_soc']:<15.2%} {result_winter['final_state']['battery_soc']:<15.2%}")
    print(f"{'最终储氢 (kg)':<20} {result_summer['final_state']['h2_storage_kg']:<15.2f} {result_winter['final_state']['h2_storage_kg']:<15.2f}")
    
    print(f"\n环境分布统计 (夏季):")
    for env_type, count in result_summer['environment_summary'].items():
        if count > 0:
            print(f"  {env_type}: {count} 步 ({count/720*100:.1f}%)")
    
    print(f"\n环境分布统计 (极夜):")
    for env_type, count in result_winter['environment_summary'].items():
        if count > 0:
            print(f"  {env_type}: {count} 步 ({count/720*100:.1f}%)")
    
    print()
    print("=" * 80)
    print("测试完成！核心物理模型已内聚化实现")
    print("=" * 80)
    print("""
实现的核心创新：

1. 电池二阶等效电路模型
   - 欧姆电阻 + 两级RC网络
   - Arrhenius温度修正
   - 低温充电接受率衰减

2. 光伏双二极管模型
   - 扩散电流 + 复合电流
   - 积雪深度动态遮蔽
   - 极夜极昼非线性效应

3. 电解槽电化学模型
   - 可逆电压 + 活化/欧姆/浓差过电位
   - 低温启动预热逻辑
   - 燃料电池逆过程

4. 极端环境衰减模型
   - 电池温度分段衰减
   - 风机材料脆化/润滑衰减
   - 暴风雪多维度影响
   - 综合环境可用性评估

5. 高保真数字孪生体
   - 所有模型直接内嵌（零外部依赖）
   - execute_adaptive_control深度集成
   - 完整的"风-光-氢"协同控制
    """)


if __name__ == "__main__":
    main()
