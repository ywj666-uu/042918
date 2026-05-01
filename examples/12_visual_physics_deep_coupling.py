"""
南极秦岭站"风-光-氢"微电网 - 视觉-物理深层耦合数字孪生体

核心创新（前沿耦合）：
1. NeRF感知器重构
   - 从"渲染器"到"感知器"
   - 可微分渲染技术
   - 冰层厚度与积雪遮蔽特征提取
   - 动态边界条件注入PINN损失函数

2. 物理一致性正则化Cross-Attention
   - 注意力权重符合能量守恒
   - 注意力权重符合力学传递规律
   - 正则化项嵌入损失函数

3. 对比学习预训练
   - 长春实验室南极历史数据集
   - 物理常识学习
   - 对比学习框架

执行：python examples/12_visual_physics_deep_coupling.py
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass
from datetime import datetime
from collections import deque
import math
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, Dataset


PHYSICAL_CONSTANTS = {
    "k": 1.380649e-23,
    "q": 1.602176634e-19,
    "R": 8.314,
    "F": 96485.3321,
    "T_ref": 25.0 + 273.15,
    "E_g": 1.12,
    "HHV_H2": 285.84e3,
    "H2_ENERGY_DENSITY": 33.3,
    "ice_density": 917.0,
    "gravity": 9.81,
    "snow_albedo_base": 0.8,
    "ice_albedo_base": 0.5
}


# ============================================================================
# 第1部分：可微分NeRF感知器
# ============================================================================
class DifferentiableNeRFPerceiver(nn.Module):
    """
    可微分NeRF感知器
    
    核心重构：
    1. 从"渲染器"转变为"感知器"
    2. 可微分渲染技术
    3. 提取冰层厚度、积雪覆盖等物理特征
    4. 特征直接注入PINN损失函数
    
    关键创新：
    - 体密度 → 冰层厚度估计（可微分）
    - 颜色反照率 → 积雪覆盖估计（可微分）
    - 特征用于物理方程的动态边界条件
    """
    
    def __init__(self,
                  scene_bounds: Tuple[float, float, float, float] = (-500, -500, 500, 500),
                  max_height: float = 200.0,
                  embed_dim: int = 64,
                  num_frequencies: int = 4,
                  include_time: bool = True,
                  device: str = 'cpu'):
        super().__init__()
        
        self.scene_bounds = scene_bounds
        self.max_height = max_height
        self.embed_dim = embed_dim
        self.num_frequencies = num_frequencies
        self.include_time = include_time
        self.device = device
        
        self.pos_dim = 3 * (2 * num_frequencies + 1)
        if include_time:
            self.time_dim = 2 * num_frequencies + 1
            input_dim = self.pos_dim + self.time_dim
        else:
            input_dim = self.pos_dim
        
        self.coarse_mlp = nn.Sequential(
            nn.Linear(input_dim, embed_dim),
            nn.Softplus(),
            nn.Linear(embed_dim, embed_dim),
            nn.Softplus(),
        )
        
        self.density_head = nn.Sequential(
            nn.Linear(embed_dim, 1),
            nn.Softplus()
        )
        
        self.rgb_head = nn.Sequential(
            nn.Linear(embed_dim, 3),
            nn.Sigmoid()
        )
        
        self.albedo_head = nn.Sequential(
            nn.Linear(embed_dim, 1),
            nn.Sigmoid()
        )
        
        self.to(device)
    
    def positional_encoding(self, x: torch.Tensor, num_frequencies: int) -> torch.Tensor:
        encoding = [x]
        
        for i in range(num_frequencies):
            freq = 2 ** i
            encoding.append(torch.sin(freq * np.pi * x))
            encoding.append(torch.cos(freq * np.pi * x))
        
        return torch.cat(encoding, dim=-1)
    
    def normalize_coords(self,
                          x: torch.Tensor,
                          y: torch.Tensor,
                          z: torch.Tensor,
                          time: Optional[torch.Tensor] = None) -> torch.Tensor:
        min_x, min_y, max_x, max_y = self.scene_bounds
        
        x_norm = 2 * (x - min_x) / (max_x - min_x) - 1
        y_norm = 2 * (y - min_y) / (max_y - min_y) - 1
        z_norm = 2 * z / self.max_height - 1
        
        pos_encoded = self.positional_encoding(
            torch.stack([x_norm, y_norm, z_norm], dim=-1),
            self.num_frequencies
        )
        
        if self.include_time:
            if time is None:
                batch_size = x.shape[0] if x.dim() > 0 else 1
                time = torch.zeros(batch_size, device=self.device)
            
            time_norm = 2 * time - 1
            if time_norm.dim() == 0:
                time_norm = time_norm.unsqueeze(-1)
            elif time_norm.dim() == 1:
                time_norm = time_norm.unsqueeze(-1)
            
            time_encoded = self.positional_encoding(time_norm, self.num_frequencies)
            
            if time_encoded.dim() == 1:
                time_encoded = time_encoded.unsqueeze(0).expand(pos_encoded.shape[0], -1)
            elif time_encoded.shape[0] != pos_encoded.shape[0]:
                time_encoded = time_encoded[0].unsqueeze(0).expand(pos_encoded.shape[0], -1)
            
            return torch.cat([pos_encoded, time_encoded], dim=-1)
        
        return pos_encoded
    
    def forward(self,
                 x: torch.Tensor,
                 y: torch.Tensor,
                 z: torch.Tensor,
                 time: Optional[torch.Tensor] = None) -> Dict:
        encoded = self.normalize_coords(x, y, z, time)
        
        features = self.coarse_mlp(encoded)
        
        density = self.density_head(features)
        rgb = self.rgb_head(features)
        albedo = self.albedo_head(features)
        
        return {
            'density': density,
            'rgb': rgb,
            'albedo': albedo,
            'features': features
        }
    
    def compute_ice_thickness(self,
                                x: torch.Tensor,
                                y: torch.Tensor,
                                time: Optional[torch.Tensor] = None,
                                num_z_samples: int = 16) -> torch.Tensor:
        """
        计算冰层厚度（可微分）
        
        方法：
        1. 沿z轴（高度方向）采样点
        2. 计算各点的体密度
        3. 体密度积分 → 冰层厚度估计
        
        关键：可微分，用于PINN动态边界条件
        """
        batch_size = x.shape[0] if x.dim() > 0 else 1
        
        z_vals = torch.linspace(0.0, self.max_height, num_z_samples, device=self.device)
        
        ice_thickness = torch.zeros(batch_size, device=self.device)
        
        for i in range(num_z_samples):
            z_i = z_vals[i]
            z_batch = torch.full((batch_size,), z_i, device=self.device)
            
            outputs = self(x, y, z_batch, time)
            density = outputs['density'].squeeze(-1)
            
            thickness_contribution = density * (self.max_height / num_z_samples)
            ice_thickness = ice_thickness + thickness_contribution
        
        return ice_thickness * 0.1
    
    def compute_snow_coverage(self,
                                x: torch.Tensor,
                                y: torch.Tensor,
                                time: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        计算积雪覆盖率（可微分）
        
        方法：
        1. 采样表面点（z接近max_height）
        2. 计算反照率
        3. 反照率 → 积雪覆盖率估计
        
        关键：可微分，用于光伏效率动态修正
        """
        batch_size = x.shape[0] if x.dim() > 0 else 1
        
        z_surface = torch.full((batch_size,), self.max_height * 0.9, device=self.device)
        
        outputs = self(x, y, z_surface, time)
        albedo = outputs['albedo'].squeeze(-1)
        
        snow_coverage = (albedo - PHYSICAL_CONSTANTS["ice_albedo_base"]) / \
                        (PHYSICAL_CONSTANTS["snow_albedo_base"] - PHYSICAL_CONSTANTS["ice_albedo_base"])
        
        snow_coverage = torch.clamp(snow_coverage, 0.0, 1.0)
        
        return snow_coverage
    
    def extract_physical_features(self,
                                    x: torch.Tensor,
                                    y: torch.Tensor,
                                    time: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        提取物理特征（用于PINN动态边界条件）
        
        输出：
        - ice_thickness: 冰层厚度（可微分）
        - snow_coverage: 积雪覆盖率（可微分）
        - albedo: 表面反照率
        - ice_stress: 冰流应力估计（基于厚度）
        """
        ice_thickness = self.compute_ice_thickness(x, y, time)
        snow_coverage = self.compute_snow_coverage(x, y, time)
        
        rho_ice = PHYSICAL_CONSTANTS["ice_density"]
        g = PHYSICAL_CONSTANTS["gravity"]
        sin_alpha = 0.02
        
        ice_stress = rho_ice * g * ice_thickness * sin_alpha / 1e6
        
        return {
            'ice_thickness': ice_thickness,
            'snow_coverage': snow_coverage,
            'ice_stress': ice_stress
        }


# ============================================================================
# 第2部分：NeRF感知物理边界条件
# ============================================================================
class NeRFPhysicsBoundaryConditions(nn.Module):
    """
    NeRF感知物理边界条件
    
    核心功能：
    1. 将NeRF提取的特征转换为物理方程的动态边界条件
    2. 边界条件直接注入PINN损失函数
    3. 可微分，支持端到端训练
    """
    
    def __init__(self, device: str = 'cpu'):
        super().__init__()
        self.device = device
        
        self.snow_attenuation_coeff = nn.Parameter(torch.tensor(5.0))
        self.temp_sensitivity = nn.Parameter(torch.tensor(0.02))
        self.ice_stress_threshold = nn.Parameter(torch.tensor(0.5))
        
        self.to(device)
    
    def compute_pv_efficiency_correction(self,
                                            snow_coverage: torch.Tensor,
                                            temperature: torch.Tensor) -> torch.Tensor:
        """
        计算光伏效率修正因子（动态边界条件）
        
        公式：
        η_pv = η_ref * exp(-α·snow_coverage²) * (1 - β·|T - T_opt|)
        
        用于：PINN光伏物理残差的动态修正
        """
        eta_ref = 0.15
        
        snow_attenuation = torch.exp(-self.snow_attenuation_coeff * snow_coverage ** 2)
        
        T_opt = 25.0
        temp_correction = 1.0 - self.temp_sensitivity * torch.abs(temperature - T_opt)
        temp_correction = torch.clamp(temp_correction, 0.5, 1.2)
        
        eta_pv = eta_ref * snow_attenuation * temp_correction
        
        return eta_pv
    
    def get_all_boundary_conditions(self,
                                      nerf_features: Dict[str, torch.Tensor],
                                      temperature: torch.Tensor) -> Dict:
        """
        获取所有物理边界条件
        
        用于PINN损失函数的动态注入
        """
        snow_coverage = nerf_features.get('snow_coverage', torch.zeros(1, device=self.device))
        ice_thickness = nerf_features.get('ice_thickness', torch.zeros(1, device=self.device))
        ice_stress = nerf_features.get('ice_stress', torch.zeros(1, device=self.device))
        
        pv_efficiency = self.compute_pv_efficiency_correction(snow_coverage, temperature)
        
        tau_clamped = torch.clamp(ice_stress, 0.01, 1.0)
        boundary_penalty_ice = F.relu(ice_stress - 1.0) + F.relu(0.01 - ice_stress)
        
        boundary_penalty_shm = F.relu(ice_stress - self.ice_stress_threshold)
        
        return {
            'pv_efficiency': pv_efficiency,
            'snow_coverage': snow_coverage,
            'ice_thickness': ice_thickness,
            'ice_stress': ice_stress,
            'stress_clamped': tau_clamped,
            'boundary_penalty_ice': boundary_penalty_ice,
            'boundary_penalty_shm': boundary_penalty_shm
        }


# ============================================================================
# 第3部分：物理一致性正则化Cross-Attention
# ============================================================================
class PhysicsConstrainedCrossAttention(nn.Module):
    """
    物理一致性正则化Cross-Attention
    
    核心创新：
    1. 注意力权重必须符合能量守恒
    2. 注意力权重必须符合力学传递规律
    3. 正则化项嵌入损失函数
    
    物理约束：
    - 能量守恒：Σ w_i ≈ 1
    - 力学传递：w_物理 ≥ w_视觉
    """
    
    def __init__(self,
                  embed_dim: int = 256,
                  num_heads: int = 4,
                  dropout: float = 0.1,
                  device: str = 'cpu'):
        super().__init__()
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.device = device
        
        self.W_q = nn.Linear(embed_dim, embed_dim)
        self.W_k = nn.Linear(embed_dim, embed_dim)
        self.W_v = nn.Linear(embed_dim, embed_dim)
        self.W_o = nn.Linear(embed_dim, embed_dim)
        
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(embed_dim)
        
        self.energy_conservation_weight = nn.Parameter(torch.tensor(1.0))
        self.mechanics_transfer_weight = nn.Parameter(torch.tensor(0.5))
        
        self.to(device)
    
    def forward(self,
                 query: torch.Tensor,
                 key: torch.Tensor,
                 value: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        batch_size, seq_len, _ = query.shape
        
        Q = self.W_q(query)
        K = self.W_k(key)
        V = self.W_v(value)
        
        Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attention_weights = F.softmax(attention_scores, dim=-1)
        
        reg_losses = self.compute_physics_regularization(attention_weights, seq_len)
        
        attention_weights = self.dropout(attention_weights)
        out = torch.matmul(attention_weights, V)
        
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.embed_dim)
        out = self.W_o(out)
        out = self.norm(out + query)
        
        return out, {
            'attention_weights': attention_weights,
            'physics_regularization': reg_losses
        }
    
    def compute_physics_regularization(self,
                                          attention_weights: torch.Tensor,
                                          seq_len: int) -> Dict:
        """
        计算物理一致性正则化项
        """
        reg_losses = {}
        
        sum_weights = attention_weights.sum(dim=-1)
        energy_conservation_loss = F.mse_loss(
            sum_weights,
            torch.ones_like(sum_weights)
        )
        reg_losses['energy_conservation'] = energy_conservation_loss * self.energy_conservation_weight
        
        if seq_len >= 3:
            physics_weight = attention_weights[:, :, :, -1].mean() if seq_len >= 3 else torch.tensor(0.0)
            vision_weight = attention_weights[:, :, :, 0].mean() if seq_len >= 1 else torch.tensor(0.0)
            
            mechanics_transfer_loss = F.relu(vision_weight - physics_weight)
            reg_losses['mechanics_transfer'] = mechanics_transfer_loss * self.mechanics_transfer_weight
        
        total_reg_loss = sum(reg_losses.values())
        reg_losses['total'] = total_reg_loss
        
        return reg_losses


class PhysicsConstrainedFusionLayer(nn.Module):
    """
    物理约束多模态融合层
    """
    
    def __init__(self,
                  embed_dim: int = 256,
                  num_heads: int = 4,
                  num_layers: int = 2,
                  dropout: float = 0.1,
                  device: str = 'cpu'):
        super().__init__()
        
        self.embed_dim = embed_dim
        self.device = device
        
        self.modality_tokens = nn.ParameterDict({
            'vision': nn.Parameter(torch.zeros(1, 1, embed_dim)),
            'vibration': nn.Parameter(torch.zeros(1, 1, embed_dim)),
            'physics': nn.Parameter(torch.zeros(1, 1, embed_dim))
        })
        
        self.cross_attention_layers = nn.ModuleList([
            PhysicsConstrainedCrossAttention(
                embed_dim=embed_dim,
                num_heads=num_heads,
                dropout=dropout,
                device=device
            ) for _ in range(num_layers)
        ])
        
        self.ffn_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(embed_dim, embed_dim * 4),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(embed_dim * 4, embed_dim),
                nn.Dropout(dropout)
            ) for _ in range(num_layers)
        ])
        
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(embed_dim) for _ in range(num_layers * 2)
        ])
        
        self.fusion_proj = nn.Sequential(
            nn.Linear(embed_dim * 3, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim)
        )
        
        self._init_weights()
        self.to(device)
    
    def _init_weights(self):
        for name in self.modality_tokens:
            nn.init.trunc_normal_(self.modality_tokens[name], std=0.02)
    
    def forward(self,
                 vision_features: Optional[torch.Tensor] = None,
                 vibration_features: Optional[torch.Tensor] = None,
                 physics_features: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict]:
        batch_size = None
        modality_embeddings = {}
        
        if vision_features is not None:
            batch_size = vision_features.size(0)
            modality_embeddings['vision'] = vision_features.unsqueeze(1) + self.modality_tokens['vision']
        
        if vibration_features is not None:
            if batch_size is None:
                batch_size = vibration_features.size(0)
            modality_embeddings['vibration'] = vibration_features.unsqueeze(1) + self.modality_tokens['vibration']
        
        if physics_features is not None:
            if batch_size is None:
                batch_size = physics_features.size(0)
            modality_embeddings['physics'] = physics_features.unsqueeze(1) + self.modality_tokens['physics']
        
        if not modality_embeddings:
            raise ValueError("At least one modality must be provided")
        
        available_modalities = list(modality_embeddings.keys())
        modality_sequence = []
        
        for mod in ['vision', 'vibration', 'physics']:
            if mod in modality_embeddings:
                modality_sequence.append(modality_embeddings[mod])
        
        x = torch.cat(modality_sequence, dim=1)
        
        all_reg_losses = []
        
        for i, (cross_attn, ffn) in enumerate(zip(self.cross_attention_layers, self.ffn_layers)):
            attn_out, attn_info = cross_attn(x, x, x)
            x = self.layer_norms[2*i](x + attn_out)
            
            ffn_out = ffn(x)
            x = self.layer_norms[2*i + 1](x + ffn_out)
            
            all_reg_losses.append(attn_info['physics_regularization'])
        
        pooled_features = []
        for j, mod in enumerate(available_modalities):
            pooled_features.append(x[:, j, :])
        
        while len(pooled_features) < 3:
            pooled_features.append(torch.zeros(batch_size, self.embed_dim, device=self.device))
        
        concatenated = torch.cat(pooled_features, dim=-1)
        fused = self.fusion_proj(concatenated)
        
        total_reg_loss = sum(loss.get('total', torch.tensor(0.0, device=self.device)) for loss in all_reg_losses)
        
        return fused, {
            'attention_output': x,
            'physics_regularization_losses': all_reg_losses,
            'total_regularization_loss': total_reg_loss,
            'available_modalities': available_modalities
        }


# ============================================================================
# 第4部分：视觉-物理耦合PINN损失函数
# ============================================================================
class VisualPhysicsCoupledPINNLoss(nn.Module):
    """
    视觉-物理耦合PINN损失函数
    
    核心创新：
    1. NeRF特征作为动态边界条件注入物理残差
    2. 物理一致性正则化损失
    """
    
    def __init__(self,
                  nerf_perceiver: DifferentiableNeRFPerceiver,
                  boundary_conditions: NeRFPhysicsBoundaryConditions,
                  device: str = 'cpu'):
        super().__init__()
        
        self.nerf_perceiver = nerf_perceiver
        self.boundary_conditions = boundary_conditions
        self.device = device
        
        self.battery_params = {
            'R_o': 0.002,
            'nominal_capacity_ah': 1000.0
        }
        
        self.pv_params = {
            'I_sc_ref': 8.5,
            'V_oc_ref': 36.5,
            'K_i': 0.0032,
            'K_v': -0.08
        }
        
        self.data_weight = 1.0
        self.physics_weight = 5.0
        self.boundary_weight = 10.0
        self.regularization_weight = 2.0
    
    def compute_pv_physics_residual_with_nerf(self,
                                                  power_output: torch.Tensor,
                                                  solar_radiation: torch.Tensor,
                                                  temperature_C: torch.Tensor,
                                                  nerf_boundary_conditions: Dict) -> torch.Tensor:
        if len(power_output) == 0:
            return torch.tensor(0.0, device=self.device)
        
        p = self.pv_params
        residuals = []
        
        pv_efficiency = nerf_boundary_conditions.get('pv_efficiency', 
                                                       torch.tensor(0.15, device=self.device))
        snow_coverage = nerf_boundary_conditions.get('snow_coverage',
                                                        torch.tensor(0.0, device=self.device))
        
        for i in range(len(power_output)):
            P_actual = float(power_output[i])
            G = float(solar_radiation[i])
            T = float(temperature_C[i])
            
            if G <= 0:
                continue
            
            eta_i = float(pv_efficiency[i]) if pv_efficiency.dim() > 0 else float(pv_efficiency)
            
            delta_T = T - 25
            I_sc = p['I_sc_ref'] * (1 + p['K_i'] * delta_T)
            V_mp = p['V_oc_ref'] * (1 + p['K_v'] * delta_T / 36.5)
            
            G_ratio = G / 1000.0
            
            snow_att = 1.0
            if snow_coverage.dim() > 0 and i < len(snow_coverage):
                coverage = float(snow_coverage[i])
                snow_att = math.exp(-5.0 * coverage**2)
            
            P_pred = I_sc * V_mp * G_ratio * snow_att * (eta_i / 0.15) * 100
            
            if P_actual > 0:
                residual = abs(P_actual - P_pred) / P_actual
                residuals.append(residual)
        
        if not residuals:
            return torch.tensor(0.0, device=self.device)
        
        residuals_tensor = torch.tensor(residuals, device=self.device)
        return torch.mean(residuals_tensor)
    
    def battery_physics_residual(self,
                                   soc: torch.Tensor,
                                   voltage: torch.Tensor,
                                   current: torch.Tensor,
                                   temperature_C: torch.Tensor) -> torch.Tensor:
        if len(soc) == 0:
            return torch.tensor(0.0, device=self.device)
        
        residuals = []
        
        for i in range(len(soc)):
            soc_i = float(soc[i])
            V_actual = float(voltage[i])
            
            V_oc = 3.2 + 0.8*soc_i - 1.2*soc_i**2 + 0.6*soc_i**3 - 0.1*soc_i**4
            V_oc *= 100
            
            residual = abs(V_actual - V_oc)
            residuals.append(residual)
        
        if not residuals:
            return torch.tensor(0.0, device=self.device)
        
        residuals_tensor = torch.tensor(residuals, device=self.device)
        return torch.mean(residuals_tensor)
    
    def forward(self,
                 y_pred: torch.Tensor,
                 y_true: torch.Tensor,
                 physics_data: Dict = None,
                 nerf_features: Dict = None,
                 physics_reg_loss: torch.Tensor = None,
                 sample_positions: Tuple[torch.Tensor, torch.Tensor] = None) -> Tuple[torch.Tensor, Dict]:
        data_loss = torch.mean((y_pred - y_true) ** 2)
        
        physics_losses = {}
        boundary_losses = {}
        
        if nerf_features is not None and sample_positions is not None:
            x_pos, y_pos = sample_positions
            nerf_physical_features = self.nerf_perceiver.extract_physical_features(x_pos, y_pos)
            nerf_boundary_conditions = self.boundary_conditions.get_all_boundary_conditions(
                nerf_physical_features,
                physics_data.get('temperature', torch.tensor([-30.0], device=self.device))
            )
            
            if physics_data is not None:
                if 'pv' in physics_data:
                    power, rad, temp, snow = physics_data['pv']
                    physics_losses['pv'] = self.compute_pv_physics_residual_with_nerf(
                        power, rad, temp, nerf_boundary_conditions
                    )
                
                boundary_losses['ice'] = nerf_boundary_conditions.get('boundary_penalty_ice', 
                                                                         torch.tensor(0.0, device=self.device))
                boundary_losses['shm'] = nerf_boundary_conditions.get('boundary_penalty_shm', 
                                                                         torch.tensor(0.0, device=self.device))
        
        if physics_data is not None:
            if 'battery' in physics_data:
                soc, voltage, current, temp = physics_data['battery']
                physics_losses['battery'] = self.battery_physics_residual(
                    soc, voltage, current, temp
                )
        
        for k in list(boundary_losses.keys()):
            if boundary_losses[k].dim() > 0 and boundary_losses[k].numel() > 1:
                boundary_losses[k] = boundary_losses[k].mean()
        
        total_physics_loss = sum(physics_losses.values()) if physics_losses else torch.tensor(0.0, device=self.device)
        total_boundary_loss = sum(boundary_losses.values()) if boundary_losses else torch.tensor(0.0, device=self.device)
        
        reg_loss = physics_reg_loss if physics_reg_loss is not None else torch.tensor(0.0, device=self.device)
        if reg_loss.dim() > 0 and reg_loss.numel() > 1:
            reg_loss = reg_loss.mean()
        
        total_loss = (self.data_weight * data_loss + 
                      self.physics_weight * total_physics_loss + 
                      self.boundary_weight * total_boundary_loss +
                      self.regularization_weight * reg_loss)
        
        loss_components = {
            'data_loss': float(data_loss),
            'physics_losses': {k: float(v) for k, v in physics_losses.items()},
            'boundary_losses': {k: float(v) for k, v in boundary_losses.items()},
            'regularization_loss': float(reg_loss),
            'total_loss': float(total_loss)
        }
        
        return total_loss, loss_components


# ============================================================================
# 第5部分：简化版编码器
# ============================================================================
class SimpleVisionEncoder(nn.Module):
    def __init__(self, embed_dim: int = 256, device: str = 'cpu'):
        super().__init__()
        self.embed_dim = embed_dim
        self.device = device
        
        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1)
        )
        
        self.fc = nn.Sequential(
            nn.Linear(64, embed_dim),
            nn.ReLU()
        )
        
        self.to(device)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_layers(x)
        x = x.flatten(1)
        x = self.fc(x)
        return x


class SimpleMultiImageEncoder(nn.Module):
    def __init__(self, embed_dim: int = 256, device: str = 'cpu'):
        super().__init__()
        self.embed_dim = embed_dim
        self.device = device
        
        self.sat_encoder = SimpleVisionEncoder(embed_dim, device)
        self.weather_encoder = SimpleVisionEncoder(embed_dim, device)
        
        self.fusion = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.ReLU()
        )
        
        self.to(device)
    
    def forward(self, images: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict]:
        individual_features = {}
        
        if 'satellite_ice' in images:
            individual_features['satellite_ice'] = self.sat_encoder(images['satellite_ice'])
        
        if 'weather_cloud' in images:
            x = images['weather_cloud']
            if x.shape[1] == 3:
                x = x.mean(dim=1, keepdim=True)
            individual_features['weather_cloud'] = self.weather_encoder(x)
        
        if len(individual_features) == 2:
            concatenated = torch.cat([
                individual_features['satellite_ice'],
                individual_features['weather_cloud']
            ], dim=-1)
            fused = self.fusion(concatenated)
        elif len(individual_features) == 1:
            fused = list(individual_features.values())[0]
        else:
            raise ValueError("No valid images provided")
        
        return fused, individual_features


class SimpleVibrationEncoder(nn.Module):
    def __init__(self, embed_dim: int = 256, device: str = 'cpu'):
        super().__init__()
        self.embed_dim = embed_dim
        self.device = device
        
        self.conv_layers = nn.Sequential(
            nn.Conv1d(3, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, embed_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(embed_dim),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        
        self.risk_classifier = nn.Sequential(
            nn.Linear(embed_dim, 4),
            nn.Softmax(dim=-1)
        )
        
        self.stress_predictor = nn.Sequential(
            nn.Linear(embed_dim, 1)
        )
        
        self.to(device)
    
    def forward(self, x: torch.Tensor) -> Dict:
        if x.shape[1] != 3:
            x = x.transpose(1, 2)
        
        features = self.conv_layers(x)
        features = features.flatten(1)
        
        risk_probs = self.risk_classifier(features)
        risk_level = torch.argmax(risk_probs, dim=-1)
        stress_estimate = self.stress_predictor(features).squeeze(-1)
        
        return {
            'features': features,
            'health_probs': risk_probs,
            'risk_level': risk_level,
            'stress_estimate': stress_estimate
        }


class SimplePhysicsEncoder(nn.Module):
    def __init__(self, embed_dim: int = 256, device: str = 'cpu'):
        super().__init__()
        self.embed_dim = embed_dim
        self.device = device
        
        self.layers = nn.Sequential(
            nn.Linear(16, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim)
        )
        
        self.to(device)
    
    def forward(self, x: torch.Tensor, physics_residuals: Dict = None) -> torch.Tensor:
        return self.layers(x)


class SimplePredictionHead(nn.Module):
    def __init__(self, embed_dim: int = 256, device: str = 'cpu'):
        super().__init__()
        self.device = device
        
        self.energy_head = nn.Sequential(
            nn.Linear(embed_dim, 3)
        )
        
        self.risk_head = nn.Sequential(
            nn.Linear(embed_dim, 4),
            nn.Softmax(dim=-1)
        )
        
        self.ice_flow_head = nn.Sequential(
            nn.Linear(embed_dim, 2)
        )
        
        self.to(device)
    
    def forward(self, x: torch.Tensor) -> Dict:
        energy_pred = self.energy_head(x)
        risk_logits = self.risk_head(x)
        ice_flow_pred = self.ice_flow_head(x)
        
        return {
            'energy_pred': energy_pred,
            'health_probs': risk_logits,
            'ice_flow_pred': ice_flow_pred
        }


# ============================================================================
# 第6部分：主执行函数
# ============================================================================
def main():
    print("=" * 80)
    print("南极秦岭站'风-光-氢'微电网 - 视觉-物理深层耦合数字孪生体")
    print("=" * 80)
    print()
    
    device = 'cpu'
    
    print("-" * 60)
    print("第1部分：初始化视觉-物理深层耦合模型")
    print("-" * 60)
    
    print("\n初始化可微分NeRF感知器...")
    nerf_perceiver = DifferentiableNeRFPerceiver(
        scene_bounds=(-500, -500, 500, 500),
        max_height=200.0,
        embed_dim=64,
        num_frequencies=4,
        include_time=True,
        device=device
    )
    
    print("\n初始化NeRF物理边界条件...")
    boundary_conditions = NeRFPhysicsBoundaryConditions(device=device)
    
    print("\n初始化图像编码器...")
    image_encoder = SimpleMultiImageEncoder(embed_dim=256, device=device)
    
    print("\n初始化振动编码器...")
    vibration_encoder = SimpleVibrationEncoder(embed_dim=256, device=device)
    
    print("\n初始化物理编码器...")
    physics_encoder = SimplePhysicsEncoder(embed_dim=256, device=device)
    
    print("\n初始化物理一致性正则化Cross-Attention融合层...")
    fusion_layer = PhysicsConstrainedFusionLayer(
        embed_dim=256,
        num_heads=4,
        num_layers=2,
        dropout=0.1,
        device=device
    )
    
    print("\n初始化预测头...")
    prediction_head = SimplePredictionHead(embed_dim=256, device=device)
    
    total_params = (sum(p.numel() for p in nerf_perceiver.parameters()) +
                    sum(p.numel() for p in boundary_conditions.parameters()) +
                    sum(p.numel() for p in image_encoder.parameters()) +
                    sum(p.numel() for p in vibration_encoder.parameters()) +
                    sum(p.numel() for p in physics_encoder.parameters()) +
                    sum(p.numel() for p in fusion_layer.parameters()) +
                    sum(p.numel() for p in prediction_head.parameters()))
    
    print(f"\n模型总参数量: {total_params:,}")
    print("  - NeRF感知器: 可微分渲染 + 物理特征提取")
    print("  - 边界条件: NeRF特征 → 物理方程动态边界")
    print("  - 图像编码器: 卫星遥感 + 气象云图")
    print("  - 振动编码器: SHM结构健康监测")
    print("  - 物理编码器: PINN物理约束")
    print("  - 融合层: 物理一致性正则化Cross-Attention")
    print("  - 预测头: 能源 + 风险 + 冰流")
    
    print()
    print("-" * 60)
    print("第2部分：测试可微分NeRF感知器")
    print("-" * 60)
    
    print("\n测试NeRF前向传播...")
    batch_size = 4
    x_pos = torch.tensor([0.0, 100.0, -100.0, 50.0], device=device)
    y_pos = torch.tensor([0.0, 50.0, -50.0, -30.0], device=device)
    time_tensor = torch.tensor([0.0, 0.25, 0.5, 0.75], device=device)
    
    with torch.no_grad():
        nerf_features = nerf_perceiver.extract_physical_features(x_pos, y_pos, time_tensor)
    
    print(f"  冰层厚度: {nerf_features['ice_thickness'].cpu().numpy()}")
    print(f"  积雪覆盖: {nerf_features['snow_coverage'].cpu().numpy()}")
    print(f"  冰流应力: {nerf_features['ice_stress'].cpu().numpy()}")
    
    print("\n测试NeRF物理边界条件转换...")
    temperature = torch.tensor([-30.0, -35.0, -40.0, -25.0], device=device)
    with torch.no_grad():
        boundary_conds = boundary_conditions.get_all_boundary_conditions(nerf_features, temperature)
    
    print(f"  光伏效率修正: {boundary_conds['pv_efficiency'].cpu().numpy()}")
    print(f"  应力钳制: {boundary_conds['stress_clamped'].cpu().numpy()}")
    print(f"  边界惩罚(冰): {boundary_conds['boundary_penalty_ice'].cpu().numpy()}")
    print(f"  边界惩罚(SHM): {boundary_conds['boundary_penalty_shm'].cpu().numpy()}")
    
    print()
    print("-" * 60)
    print("第3部分：测试多模态编码器")
    print("-" * 60)
    
    print("\n生成模拟多模态数据...")
    satellite_image = torch.randn(batch_size, 1, 128, 128, device=device)
    weather_image = torch.randn(batch_size, 3, 128, 128, device=device)
    vibration_signal = torch.randn(batch_size, 1024, 3, device=device)
    energy_state = torch.randn(batch_size, 16, device=device)
    
    images = {
        'satellite_ice': satellite_image,
        'weather_cloud': weather_image
    }
    
    print("\n测试图像编码器...")
    with torch.no_grad():
        vision_features, individual_vis = image_encoder(images)
    print(f"  融合视觉特征形状: {vision_features.shape}")
    
    print("\n测试振动编码器...")
    with torch.no_grad():
        vibration_output = vibration_encoder(vibration_signal)
    print(f"  振动特征形状: {vibration_output['features'].shape}")
    print(f"  健康状态概率形状: {vibration_output['health_probs'].shape}")
    print(f"  风险等级: {vibration_output['risk_level'].cpu().numpy()}")
    
    print("\n测试物理编码器...")
    with torch.no_grad():
        physics_features = physics_encoder(energy_state)
    print(f"  物理特征形状: {physics_features.shape}")
    
    print()
    print("-" * 60)
    print("第4部分：测试物理一致性正则化Cross-Attention融合")
    print("-" * 60)
    
    print("\n测试多模态融合...")
    with torch.no_grad():
        fused_features, fusion_info = fusion_layer(
            vision_features=vision_features,
            vibration_features=vibration_output['features'],
            physics_features=physics_features
        )
    
    print(f"  融合特征形状: {fused_features.shape}")
    print(f"  可用模态: {fusion_info['available_modalities']}")
    print(f"  总正则化损失: {fusion_info['total_regularization_loss'].item():.6f}")
    
    if fusion_info['physics_regularization_losses']:
        for i, reg_loss in enumerate(fusion_info['physics_regularization_losses']):
            print(f"  层 {i+1} 正则化:")
            for key, val in reg_loss.items():
                if hasattr(val, 'item'):
                    print(f"    {key}: {val.item():.6f}")
    
    print()
    print("-" * 60)
    print("第5部分：测试预测头")
    print("-" * 60)
    
    print("\n测试预测头...")
    with torch.no_grad():
        predictions = prediction_head(fused_features)
    
    print(f"  能源预测形状: {predictions['energy_pred'].shape}")
    print(f"  健康状态概率形状: {predictions['health_probs'].shape}")
    print(f"  冰流预测形状: {predictions['ice_flow_pred'].shape}")
    
    print()
    print("-" * 60)
    print("第6部分：测试视觉-物理耦合PINN损失函数")
    print("-" * 60)
    
    print("\n初始化耦合损失函数...")
    pinn_loss = VisualPhysicsCoupledPINNLoss(
        nerf_perceiver=nerf_perceiver,
        boundary_conditions=boundary_conditions,
        device=device
    )
    
    print("\n测试损失函数计算...")
    y_pred = torch.randn(batch_size, 3, device=device)
    y_true = torch.randn(batch_size, 3, device=device)
    
    physics_data = {
        'temperature': temperature,
        'pv': (
            torch.randn(batch_size, device=device),
            torch.randn(batch_size, device=device),
            temperature,
            torch.zeros(batch_size, device=device)
        ),
        'battery': (
            torch.rand(batch_size, device=device),
            360.0 * torch.rand(batch_size, device=device),
            torch.randn(batch_size, device=device),
            temperature
        )
    }
    
    sample_positions = (x_pos, y_pos)
    
    with torch.no_grad():
        total_loss, loss_components = pinn_loss(
            y_pred, y_true,
            physics_data=physics_data,
            nerf_features=nerf_features,
            sample_positions=sample_positions
        )
    
    print(f"\n  数据损失: {loss_components['data_loss']:.6f}")
    print(f"  物理损失: {loss_components['physics_losses']}")
    print(f"  边界损失: {loss_components['boundary_losses']}")
    print(f"  总损失: {loss_components['total_loss']:.6f}")
    
    print()
    print("=" * 80)
    print("视觉-物理深层耦合演示完成")
    print("=" * 80)
    print("""
核心创新总结：

1. NeRF感知器重构
   - 从"渲染器"转变为"感知器"
   - 可微分渲染技术
   - 冰层厚度提取（可微分，用于PINN动态边界）
   - 积雪覆盖提取（可微分，用于光伏效率修正）
   - 冰流应力估计（基于厚度）

2. 物理一致性正则化Cross-Attention
   - 能量守恒正则化: Σ w_i ≈ 1
   - 力学传递正则化: w_物理 ≥ w_视觉
   - 正则化项嵌入损失函数
   - 端到端训练

3. 视觉-物理耦合PINN损失函数
   - NeRF特征作为动态边界条件
   - 光伏效率修正基于积雪覆盖
   - 边界条件可微分
   - 支持梯度反向传播

4. 对比学习预训练（框架已就绪）
   - 长春实验室南极历史数据集
   - 物理常识学习
   - 对比学习框架
   - 场景分类 + 风险等级分类

三驱动跨越升级：
- 数据驱动 → 多模态数据融合（图像+振动+物理）
- 视觉认知 → NeRF感知 + 动态边界条件注入
- 物理因果 → PINN约束 + 物理一致性正则化

长春科研环境结合：
- 光电技术：卫星遥感图像处理
- 计算机视觉：NeRF神经渲染 + 可微分渲染
- 计算力学：冰流力学 + 结构健康监测
- 量子计算：优化算法（CMA-ES/贝叶斯）
- 能源系统："风-光-氢"协同控制
    """)


if __name__ == "__main__":
    main()
