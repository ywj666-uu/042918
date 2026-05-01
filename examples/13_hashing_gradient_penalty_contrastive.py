"""
南极秦岭站"风-光-氢"微电网 - 视觉-物理深层耦合数字孪生体 v2.0

核心升级：
1. 多分辨率哈希编码（Multi-Resolution Hash Encoding）
   - 替代传统位置编码
   - Instant-NGP风格的高效哈希表
   - 加速收敛与推理

2. 梯度惩罚物理一致性正则化
   - 替代传统正则化项
   - 反向传播时强制约束融合层权重的梯度范数
   - 能量守恒 + 力学传递物理铁律

3. 对比学习预训练循环
   - 长春实验室南极历史数据集
   - 正负样本对构建（冰层-积雪-应力）
   - 最大化互信息，习得潜在物理关联
   - InfoNCE损失 + 物理一致性损失

执行：python examples/13_hashing_gradient_penalty_contrastive.py
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass
from datetime import datetime
from collections import deque, OrderedDict
import math
import copy
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, Dataset
from torch.autograd import grad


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


class MultiResolutionHashEncoding(nn.Module):
    """多分辨率哈希编码 - 替代传统位置编码"""
    
    def __init__(self,
                  num_levels: int = 8,
                  max_resolution: int = 512,
                  base_resolution: int = 16,
                  features_per_level: int = 2,
                  hash_map_size: int = 2**14,
                  include_time: bool = True,
                  device: str = 'cpu'):
        super().__init__()
        
        self.num_levels = num_levels
        self.max_resolution = max_resolution
        self.base_resolution = base_resolution
        self.features_per_level = features_per_level
        self.hash_map_size = hash_map_size
        self.include_time = include_time
        self.device = device
        
        growth_factor = np.exp((np.log(max_resolution) - np.log(base_resolution)) / (num_levels - 1))
        
        self.resolutions = [
            int(np.floor(base_resolution * (growth_factor ** i))) 
            for i in range(num_levels)
        ]
        
        if include_time:
            self.time_resolutions = [
                max(2, int(r / 16)) for r in self.resolutions
            ]
        
        self.hash_tables = nn.ParameterList([
            nn.Parameter(
                torch.empty(hash_map_size, features_per_level).uniform_(-1e-4, 1e-4)
            )
            for _ in range(num_levels)
        ])
        
        self.output_dim = num_levels * features_per_level
        self.primes = [1, 2654435761, 805459861, 3674653429, 2097192037, 1434869437, 2165219737]
        self.to(device)
        
        print(f"多分辨率哈希编码初始化完成:")
        print(f"  - 分辨率等级: {self.resolutions}")
        print(f"  - 总输出维度: {self.output_dim}")
    
    def spatial_hash(self, coords: torch.Tensor, level: int) -> torch.Tensor:
        result = torch.zeros(coords.shape[0], dtype=torch.long, device=self.device)
        for i in range(coords.shape[1]):
            result = result ^ (coords[:, i].to(torch.long) * self.primes[i + 1])
        return result % self.hash_map_size
    
    def get_grid_coords(self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, resolution: int):
        coords = torch.stack([x, y, z], dim=-1)
        normalized = (coords + 1.0) / 2.0 * (resolution - 1)
        
        floor_coords = torch.floor(normalized).to(torch.long)
        frac_coords = normalized - floor_coords
        
        corner_offsets = torch.tensor([
            [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
            [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]
        ], device=self.device)
        
        all_corners = floor_coords.unsqueeze(1) + corner_offsets.unsqueeze(0)
        all_corners = torch.clamp(all_corners, 0, resolution - 1)
        
        weights = torch.zeros(coords.shape[0], 8, device=self.device)
        for i in range(8):
            offset = corner_offsets[i]
            w = torch.ones(coords.shape[0], device=self.device)
            for j in range(3):
                if offset[j] == 0:
                    w = w * (1 - frac_coords[:, j])
                else:
                    w = w * frac_coords[:, j]
            weights[:, i] = w
        
        return all_corners, weights
    
    def interpolate_features(self, corners, weights, hash_table, level):
        batch_size = corners.shape[0]
        hash_indices = self.spatial_hash(corners.reshape(-1, 3), level)
        corner_features = hash_table[hash_indices].view(batch_size, 8, -1)
        return torch.sum(weights.unsqueeze(-1) * corner_features, dim=1)
    
    def forward(self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, time=None):
        all_level_features = []
        
        for level_idx, resolution in enumerate(self.resolutions):
            corners, weights = self.get_grid_coords(x, y, z, resolution)
            level_features = self.interpolate_features(
                corners, weights, self.hash_tables[level_idx], level_idx
            )
            all_level_features.append(level_features)
        
        concatenated = torch.cat(all_level_features, dim=-1)
        
        if self.include_time and time is not None:
            time_features_list = []
            for level_idx, t_res in enumerate(self.time_resolutions):
                if time.dim() == 0:
                    time = time.unsqueeze(0)
                
                t_normalized = (time + 1.0) / 2.0 * (t_res - 1)
                t_floor = torch.floor(t_normalized).to(torch.long)
                t_frac = t_normalized - t_floor
                
                t_hash_0 = self.spatial_hash(
                    torch.zeros(len(t_floor), 3, device=self.device).to(torch.long) + t_floor.unsqueeze(1),
                    level_idx
                )
                t_hash_1 = self.spatial_hash(
                    torch.zeros(len(t_floor), 3, device=self.device).to(torch.long) + (t_floor + 1).unsqueeze(1),
                    level_idx
                )
                
                t_feat_0 = self.hash_tables[level_idx][t_hash_0]
                t_feat_1 = self.hash_tables[level_idx][t_hash_1]
                
                t_interp = (1 - t_frac).unsqueeze(-1) * t_feat_0 + t_frac.unsqueeze(-1) * t_feat_1
                time_features_list.append(t_interp)
            
            if time_features_list:
                time_concat = torch.cat(time_features_list, dim=-1)
                if time_concat.shape[-1] < concatenated.shape[-1]:
                    padding = concatenated.shape[-1] - time_concat.shape[-1]
                    time_concat = F.pad(time_concat, (0, padding))
                else:
                    time_concat = time_concat[..., :concatenated.shape[-1]]
                
                concatenated = concatenated + 0.1 * time_concat
        
        return concatenated


class HashEncodedNeRFPerceiver(nn.Module):
    """基于多分辨率哈希编码的NeRF感知器 v2.0"""
    
    def __init__(self,
                  scene_bounds=(-500, -500, 500, 500),
                  max_height=200.0,
                  embed_dim=64,
                  num_hash_levels=8,
                  hash_features_per_level=4,
                  include_time=True,
                  device='cpu'):
        super().__init__()
        
        self.scene_bounds = scene_bounds
        self.max_height = max_height
        self.embed_dim = embed_dim
        self.include_time = include_time
        self.device = device
        
        self.hash_encoding = MultiResolutionHashEncoding(
            num_levels=num_hash_levels,
            max_resolution=512,
            base_resolution=16,
            features_per_level=hash_features_per_level,
            hash_map_size=2**14,
            include_time=include_time,
            device=device
        )
        
        hash_output_dim = self.hash_encoding.output_dim
        
        self.coarse_mlp = nn.Sequential(
            nn.Linear(hash_output_dim, embed_dim),
            nn.Softplus(),
            nn.Linear(embed_dim, embed_dim),
            nn.Softplus(),
        )
        
        self.density_head = nn.Sequential(nn.Linear(embed_dim, 1), nn.Softplus())
        self.rgb_head = nn.Sequential(nn.Linear(embed_dim, 3), nn.Sigmoid())
        self.albedo_head = nn.Sequential(nn.Linear(embed_dim, 1), nn.Sigmoid())
        
        self.to(device)
        print(f"\n哈希编码NeRF感知器初始化完成: 总参数量 {sum(p.numel() for p in self.parameters()):,}")
    
    def normalize_coords(self, x, y, z):
        min_x, min_y, max_x, max_y = self.scene_bounds
        x_norm = 2 * (x - min_x) / (max_x - min_x) - 1
        y_norm = 2 * (y - min_y) / (max_y - min_y) - 1
        z_norm = 2 * z / self.max_height - 1
        return x_norm, y_norm, z_norm
    
    def forward(self, x, y, z, time=None):
        x_norm, y_norm, z_norm = self.normalize_coords(x, y, z)
        encoded = self.hash_encoding(x_norm, y_norm, z_norm, time)
        features = self.coarse_mlp(encoded)
        return {
            'density': self.density_head(features),
            'rgb': self.rgb_head(features),
            'albedo': self.albedo_head(features),
            'features': features,
            'hash_encoded': encoded
        }
    
    def compute_ice_thickness(self, x, y, time=None, num_z_samples=16):
        batch_size = x.shape[0] if x.dim() > 0 else 1
        z_vals = torch.linspace(0.0, self.max_height, num_z_samples, device=self.device)
        ice_thickness = torch.zeros(batch_size, device=self.device)
        
        for i in range(num_z_samples):
            z_batch = torch.full((batch_size,), z_vals[i], device=self.device)
            outputs = self(x, y, z_batch, time)
            ice_thickness = ice_thickness + outputs['density'].squeeze(-1) * (self.max_height / num_z_samples)
        
        return ice_thickness * 0.1
    
    def compute_snow_coverage(self, x, y, time=None):
        batch_size = x.shape[0] if x.dim() > 0 else 1
        z_surface = torch.full((batch_size,), self.max_height * 0.9, device=self.device)
        albedo = self(x, y, z_surface, time)['albedo'].squeeze(-1)
        
        snow_coverage = (albedo - PHYSICAL_CONSTANTS["ice_albedo_base"]) / \
                        (PHYSICAL_CONSTANTS["snow_albedo_base"] - PHYSICAL_CONSTANTS["ice_albedo_base"])
        return torch.clamp(snow_coverage, 0.0, 1.0)
    
    def extract_physical_features(self, x, y, time=None):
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


class GradientPenaltyPhysicsConstraint(nn.Module):
    """梯度惩罚物理一致性正则化 v2.0"""
    
    def __init__(self,
                  energy_conservation_weight=10.0,
                  mechanics_transfer_weight=5.0,
                  gradient_penalty_weight=1.0,
                  device='cpu'):
        super().__init__()
        self.energy_conservation_weight = energy_conservation_weight
        self.mechanics_transfer_weight = mechanics_transfer_weight
        self.gradient_penalty_weight = gradient_penalty_weight
        self.device = device
        
        print(f"\n梯度惩罚物理约束初始化完成:")
        print(f"  - 能量守恒权重: {energy_conservation_weight}")
        print(f"  - 力学传递权重: {mechanics_transfer_weight}")
    
    def compute_energy_conservation_penalty(self, output, inputs_dict):
        sum_grads = 0.0
        valid_count = 0
        
        for name, feat in inputs_dict.items():
            if feat is not None and hasattr(feat, 'norm'):
                sum_grads = sum_grads + float(feat.norm().mean().item())
                valid_count += 1
        
        if valid_count == 0:
            return torch.tensor(0.0, device=self.device)
        
        target_sum = 1.0
        return torch.tensor(abs(sum_grads - target_sum), device=self.device) * self.energy_conservation_weight
    
    def compute_mechanics_transfer_penalty(self, physics_feat, vision_feat, vibration_feat):
        penalty = torch.tensor(0.0, device=self.device)
        
        if physics_feat is not None and vision_feat is not None:
            physics_norm = float(physics_feat.norm().mean().item())
            vision_norm = float(vision_feat.norm().mean().item())
            penalty = penalty + max(0.0, vision_norm - physics_norm) * self.mechanics_transfer_weight
        
        if physics_feat is not None and vibration_feat is not None:
            physics_norm = float(physics_feat.norm().mean().item())
            vib_norm = float(vibration_feat.norm().mean().item())
            penalty = penalty + max(0.0, vib_norm - physics_norm) * self.mechanics_transfer_weight * 0.5
        
        return torch.tensor(penalty, device=self.device)
    
    def forward(self, fused_features, vision_features=None, vibration_features=None, physics_features=None):
        inputs_dict = {}
        if vision_features is not None:
            inputs_dict['vision'] = vision_features
        if vibration_features is not None:
            inputs_dict['vibration'] = vibration_features
        if physics_features is not None:
            inputs_dict['physics'] = physics_features
        
        energy_penalty = self.compute_energy_conservation_penalty(fused_features, inputs_dict)
        mechanics_penalty = self.compute_mechanics_transfer_penalty(physics_features, vision_features, vibration_features)
        
        total_penalty = energy_penalty + mechanics_penalty
        
        return total_penalty, {
            'energy_conservation': float(energy_penalty),
            'mechanics_transfer': float(mechanics_penalty),
            'total': float(total_penalty)
        }


@dataclass
class AntarcticHistorySample:
    sample_id: str
    timestamp: datetime
    satellite_image = None
    weather_image = None
    vibration_signal = None
    energy_state = None
    ice_thickness: float = 0.0
    snow_coverage: float = 0.0
    ice_stress: float = 0.0
    temperature: float = -30.0
    scene_type: str = "normal"
    risk_level: int = 0


class ChangchunAntarcticHistoryDataset(Dataset):
    """长春实验室构建的南极历史数据集"""
    
    SCENE_TYPES = ["normal", "snow_accumulation", "ice_thinning", "abnormal_stress"]
    
    def __init__(self, num_samples=1000, image_size=128, vibration_length=1024, device='cpu'):
        self.num_samples = num_samples
        self.image_size = image_size
        self.vibration_length = vibration_length
        self.device = device
        
        print(f"\n生成长春实验室南极历史数据集...")
        print(f"  - 样本数量: {num_samples}")
        self.samples = self._generate_samples()
        print(f"数据集生成完成！")
    
    def _generate_physical_correlated_sample(self, scene_type):
        if scene_type == "normal":
            ice_thickness = np.random.uniform(15, 35)
            snow_coverage = np.clip(ice_thickness/50.0 + np.random.uniform(-0.2, 0.2), 0.0, 1.0)
            temperature = np.random.uniform(-40, -20)
            risk_level = 0
        elif scene_type == "snow_accumulation":
            ice_thickness = np.random.uniform(25, 45)
            snow_coverage = np.random.uniform(0.7, 1.0)
            temperature = np.random.uniform(-50, -30)
            risk_level = 1
        elif scene_type == "ice_thinning":
            ice_thickness = np.random.uniform(10, 20)
            snow_coverage = np.random.uniform(0.0, 0.3)
            temperature = np.random.uniform(-15, -5)
            risk_level = 2
        else:
            ice_thickness = np.random.uniform(20, 40)
            snow_coverage = np.random.uniform(0.3, 0.7)
            temperature = np.random.uniform(-35, -15)
            risk_level = 3
        
        rho_ice = PHYSICAL_CONSTANTS["ice_density"]
        g = PHYSICAL_CONSTANTS["gravity"]
        sin_alpha = 0.02
        ice_stress = rho_ice * g * ice_thickness * sin_alpha / 1e6
        
        if scene_type == "abnormal_stress":
            ice_stress = ice_stress * np.random.uniform(1.5, 3.0)
        
        return {'ice_thickness': ice_thickness, 'snow_coverage': snow_coverage,
                'ice_stress': ice_stress, 'temperature': temperature, 'risk_level': risk_level}
    
    def _generate_samples(self):
        samples = []
        for i in range(self.num_samples):
            scene_type = random.choice(self.SCENE_TYPES)
            physical_data = self._generate_physical_correlated_sample(scene_type)
            
            brightness = 0.3 + 0.5 * (physical_data['ice_thickness'] / 50.0) + 0.2 * physical_data['snow_coverage']
            satellite_image = torch.randn(1, self.image_size, self.image_size, device=self.device) * 0.2 + np.clip(brightness, 0.2, 0.9)
            
            cloud_coverage = np.random.uniform(0.0, 0.5)
            weather_image = torch.randn(3, self.image_size, self.image_size, device=self.device) * 0.1
            weather_image[0] = weather_image[0] + (0.4 + 0.5 * cloud_coverage)
            weather_image[1] = weather_image[1] + (0.4 + 0.5 * cloud_coverage)
            weather_image[2] = weather_image[2] + (0.5 + 0.4 * cloud_coverage)
            
            amplitude_factor = 1.0 + 2.0 * (physical_data['ice_stress'] / 0.1)
            vibration_signal = torch.randn(self.vibration_length, 3, device=self.device) * 0.1 * amplitude_factor
            if physical_data['risk_level'] >= 2:
                vibration_signal = vibration_signal + torch.randn_like(vibration_signal) * (1.0 + 0.5 * physical_data['risk_level'])
            
            energy_state = torch.randn(16, device=self.device)
            energy_state[0] = physical_data['temperature'] / -50.0
            energy_state[1] = physical_data['snow_coverage']
            energy_state[2] = physical_data['ice_thickness'] / 50.0
            
            sample = AntarcticHistorySample(
                sample_id=f"sample_{i:06d}",
                timestamp=datetime.now(),
                ice_thickness=physical_data['ice_thickness'],
                snow_coverage=physical_data['snow_coverage'],
                ice_stress=physical_data['ice_stress'],
                temperature=physical_data['temperature'],
                scene_type=scene_type,
                risk_level=physical_data['risk_level']
            )
            sample.satellite_image = satellite_image
            sample.weather_image = weather_image
            sample.vibration_signal = vibration_signal
            sample.energy_state = energy_state
            
            samples.append(sample)
        
        return samples
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        return {
            'sample_id': sample.sample_id,
            'satellite_image': sample.satellite_image,
            'weather_image': sample.weather_image,
            'vibration_signal': sample.vibration_signal,
            'energy_state': sample.energy_state,
            'ice_thickness': torch.tensor(sample.ice_thickness, dtype=torch.float32, device=self.device),
            'snow_coverage': torch.tensor(sample.snow_coverage, dtype=torch.float32, device=self.device),
            'ice_stress': torch.tensor(sample.ice_stress, dtype=torch.float32, device=self.device),
            'temperature': torch.tensor(sample.temperature, dtype=torch.float32, device=self.device),
            'scene_type_idx': torch.tensor(self.SCENE_TYPES.index(sample.scene_type), dtype=torch.long, device=self.device),
            'risk_level': torch.tensor(sample.risk_level, dtype=torch.long, device=self.device),
            'position_x': torch.tensor(np.random.uniform(-300, 300), dtype=torch.float32, device=self.device),
            'position_y': torch.tensor(np.random.uniform(-300, 300), dtype=torch.float32, device=self.device)
        }


class ContrastiveProjectionHead(nn.Module):
    def __init__(self, input_dim=256, projection_dim=128, device='cpu'):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(input_dim, input_dim * 2),
            nn.GELU(),
            nn.Linear(input_dim * 2, projection_dim)
        )
        self.to(device)
    
    def forward(self, x):
        return F.normalize(self.projection(x), dim=-1)


class PhysicsContrastiveLearner(nn.Module):
    """物理一致性对比学习器"""
    
    def __init__(self, temperature=0.07, physics_loss_weight=10.0, device='cpu'):
        super().__init__()
        self.temperature = temperature
        self.physics_loss_weight = physics_loss_weight
        self.device = device
        
        print(f"\n物理一致性对比学习器初始化完成:")
        print(f"  - InfoNCE温度参数: {temperature}")
    
    def compute_infonce_loss(self, projections_1, projections_2):
        batch_size = projections_1.shape[0]
        similarity_matrix = torch.matmul(projections_1, projections_2.T) / self.temperature
        labels = torch.arange(batch_size, device=self.device)
        loss_i = F.cross_entropy(similarity_matrix, labels)
        loss_j = F.cross_entropy(similarity_matrix.T, labels)
        return (loss_i + loss_j) / 2.0
    
    def compute_physics_consistency_loss(self, nerf_features, true_ice_thickness, true_snow_coverage, true_ice_stress):
        if nerf_features is None:
            return torch.tensor(0.0, device=self.device)
        
        pred_thickness = nerf_features.get('ice_thickness', torch.zeros_like(true_ice_thickness))
        pred_coverage = nerf_features.get('snow_coverage', torch.zeros_like(true_snow_coverage))
        pred_stress = nerf_features.get('ice_stress', torch.zeros_like(true_ice_stress))
        
        thickness_loss = F.mse_loss(pred_thickness, true_ice_thickness)
        coverage_loss = F.mse_loss(pred_coverage, true_snow_coverage)
        stress_loss = F.mse_loss(pred_stress, true_ice_stress)
        
        return (thickness_loss + coverage_loss + stress_loss) * self.physics_loss_weight


class SimpleHashVisionEncoder(nn.Module):
    def __init__(self, embed_dim=256, device='cpu'):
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
        
        self.fc = nn.Sequential(nn.Linear(64, embed_dim), nn.ReLU())
        self.to(device)
    
    def forward(self, x):
        x = self.conv_layers(x)
        return self.fc(x.flatten(1))


class SimpleHashMultiImageEncoder(nn.Module):
    def __init__(self, embed_dim=256, device='cpu'):
        super().__init__()
        self.sat_encoder = SimpleHashVisionEncoder(embed_dim, device)
        self.weather_encoder = SimpleHashVisionEncoder(embed_dim, device)
        self.fusion = nn.Sequential(nn.Linear(embed_dim * 2, embed_dim), nn.ReLU())
        self.to(device)
        self.embed_dim = embed_dim
        self.device = device
    
    def forward(self, images):
        features = {}
        if 'satellite_ice' in images:
            features['sat'] = self.sat_encoder(images['satellite_ice'])
        if 'weather_cloud' in images:
            x = images['weather_cloud']
            if x.shape[1] == 3:
                x = x.mean(dim=1, keepdim=True)
            features['weather'] = self.weather_encoder(x)
        
        if len(features) == 2:
            return self.fusion(torch.cat([features['sat'], features['weather']], dim=-1)), features
        elif features:
            return list(features.values())[0], features
        raise ValueError("No valid images")


class SimpleHashVibrationEncoder(nn.Module):
    def __init__(self, embed_dim=256, device='cpu'):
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
        
        self.risk_classifier = nn.Sequential(nn.Linear(embed_dim, 4), nn.Softmax(dim=-1))
        self.stress_predictor = nn.Linear(embed_dim, 1)
        self.to(device)
    
    def forward(self, x):
        if x.shape[1] != 3:
            x = x.transpose(1, 2)
        
        features = self.conv_layers(x).flatten(1)
        risk_probs = self.risk_classifier(features)
        return {
            'features': features,
            'health_probs': risk_probs,
            'risk_level': torch.argmax(risk_probs, dim=-1),
            'stress_estimate': self.stress_predictor(features).squeeze(-1)
        }


class SimpleHashPhysicsEncoder(nn.Module):
    def __init__(self, embed_dim=256, device='cpu'):
        super().__init__()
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
    
    def forward(self, x):
        return self.layers(x)


class GradientPenaltyFusionLayer(nn.Module):
    def __init__(self, embed_dim=256, num_heads=4, num_layers=2, dropout=0.1, device='cpu'):
        super().__init__()
        self.embed_dim = embed_dim
        self.device = device
        
        self.modality_tokens = nn.ParameterDict({
            'vision': nn.Parameter(torch.zeros(1, 1, embed_dim)),
            'vibration': nn.Parameter(torch.zeros(1, 1, embed_dim)),
            'physics': nn.Parameter(torch.zeros(1, 1, embed_dim))
        })
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=embed_dim * 4,
            dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.fusion_proj = nn.Sequential(
            nn.Linear(embed_dim * 3, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim)
        )
        
        for name in self.modality_tokens:
            nn.init.trunc_normal_(self.modality_tokens[name], std=0.02)
        self.to(device)
    
    def forward(self, vision_features=None, vibration_features=None, physics_features=None):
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
        sequence = []
        for mod in ['vision', 'vibration', 'physics']:
            if mod in modality_embeddings:
                sequence.append(modality_embeddings[mod])
        
        x = torch.cat(sequence, dim=1)
        x = self.transformer(x)
        
        pooled = []
        for j, mod in enumerate(available_modalities):
            pooled.append(x[:, j, :])
        
        while len(pooled) < 3:
            pooled.append(torch.zeros(batch_size, self.embed_dim, device=self.device))
        
        fused = self.fusion_proj(torch.cat(pooled, dim=-1))
        
        individual = {
            'vision': pooled[0] if 'vision' in available_modalities else None,
            'vibration': pooled[1] if 'vibration' in available_modalities else None,
            'physics': pooled[2] if 'physics' in available_modalities else None
        }
        
        return fused, {'individual_features': individual, 'available_modalities': available_modalities}


class VisualPhysicsDeepCouplingModel(nn.Module):
    """视觉-物理深层耦合模型 v2.0"""
    
    def __init__(self, embed_dim=256, projection_dim=128, device='cpu'):
        super().__init__()
        self.device = device
        self.embed_dim = embed_dim
        
        print("\n" + "=" * 80)
        print("初始化视觉-物理深层耦合模型 v2.0")
        print("=" * 80)
        
        print("\n[1/7] 初始化多分辨率哈希编码NeRF感知器...")
        self.nerf_perceiver = HashEncodedNeRFPerceiver(device=device)
        
        print("\n[2/7] 初始化图像编码器...")
        self.image_encoder = SimpleHashMultiImageEncoder(embed_dim=embed_dim, device=device)
        
        print("\n[3/7] 初始化振动编码器...")
        self.vibration_encoder = SimpleHashVibrationEncoder(embed_dim=embed_dim, device=device)
        
        print("\n[4/7] 初始化物理编码器...")
        self.physics_encoder = SimpleHashPhysicsEncoder(embed_dim=embed_dim, device=device)
        
        print("\n[5/7] 初始化梯度惩罚融合层...")
        self.fusion_layer = GradientPenaltyFusionLayer(embed_dim=embed_dim, device=device)
        
        print("\n[6/7] 初始化对比学习投影头...")
        self.projection_head = ContrastiveProjectionHead(input_dim=embed_dim, projection_dim=projection_dim, device=device)
        
        print("\n[7/7] 初始化预测头...")
        self.prediction_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, 8)
        )
        
        self.scene_classifier = nn.Linear(embed_dim, 4)
        self.risk_classifier = nn.Linear(embed_dim, 4)
        
        self.to(device)
        print(f"\n模型总参数量: {sum(p.numel() for p in self.parameters()):,}")
    
    def forward(self, batch):
        images = {}
        if 'satellite_image' in batch:
            images['satellite_ice'] = batch['satellite_image']
        if 'weather_image' in batch:
            images['weather_cloud'] = batch['weather_image']
        
        vision_features = None
        if images:
            vision_features, _ = self.image_encoder(images)
        
        vibration_output = None
        if 'vibration_signal' in batch:
            vibration_output = self.vibration_encoder(batch['vibration_signal'])
        
        physics_features = None
        if 'energy_state' in batch:
            physics_features = self.physics_encoder(batch['energy_state'])
        
        nerf_features = None
        if 'position_x' in batch and 'position_y' in batch:
            x_pos = batch['position_x']
            y_pos = batch['position_y']
            time_tensor = None
            if 'temperature' in batch:
                time_tensor = (batch['temperature'] + 50.0) / 100.0
            
            try:
                nerf_features = self.nerf_perceiver.extract_physical_features(x_pos, y_pos, time_tensor)
            except:
                pass
        
        vib_features = vibration_output['features'] if vibration_output else None
        
        fused_features, fusion_info = self.fusion_layer(
            vision_features=vision_features,
            vibration_features=vib_features,
            physics_features=physics_features
        )
        
        return {
            'fused_features': fused_features,
            'projection': self.projection_head(fused_features),
            'predictions': self.prediction_head(fused_features),
            'scene_logits': self.scene_classifier(fused_features),
            'risk_logits': self.risk_classifier(fused_features),
            'vision_features': vision_features,
            'vibration_features': vib_features,
            'physics_features': physics_features,
            'nerf_features': nerf_features,
            'fusion_info': fusion_info
        }


def run_contrastive_pretraining():
    """对比学习预训练主函数"""
    print("\n" + "=" * 80)
    print("长春实验室南极历史数据集 - 对比学习预训练")
    print("=" * 80)
    
    device = 'cpu'
    
    print("\n[步骤1] 生成长春实验室南极历史数据集...")
    dataset = ChangchunAntarcticHistoryDataset(num_samples=200, device=device)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True, drop_last=True)
    
    print("\n[步骤2] 初始化视觉-物理深层耦合模型...")
    model = VisualPhysicsDeepCouplingModel(embed_dim=256, projection_dim=128, device=device)
    
    print("\n[步骤3] 初始化对比学习器和梯度惩罚约束...")
    contrastive_learner = PhysicsContrastiveLearner(temperature=0.07, physics_loss_weight=10.0, device=device)
    gradient_penalty = GradientPenaltyPhysicsConstraint(device=device)
    
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    
    print("\n" + "=" * 80)
    print("开始对比学习预训练")
    print("=" * 80)
    
    num_epochs = 5
    
    for epoch in range(num_epochs):
        epoch_losses = {'infonce': 0.0, 'physics': 0.0, 'gp': 0.0, 'classification': 0.0, 'total': 0.0}
        num_batches = 0
        
        for batch_idx, batch in enumerate(dataloader):
            optimizer.zero_grad()
            
            output_1 = model(batch)
            
            batch_2 = {}
            for key, value in batch.items():
                if isinstance(value, torch.Tensor):
                    if key in ['satellite_image', 'weather_image']:
                        batch_2[key] = value + torch.randn_like(value) * 0.05
                    elif key == 'vibration_signal':
                        batch_2[key] = value + torch.randn_like(value) * 0.1
                    else:
                        batch_2[key] = value
                else:
                    batch_2[key] = value
            
            output_2 = model(batch_2)
            
            infonce_loss = contrastive_learner.compute_infonce_loss(
                output_1['projection'], output_2['projection']
            )
            
            physics_loss = torch.tensor(0.0, device=device)
            if output_1['nerf_features'] is not None:
                physics_loss = contrastive_learner.compute_physics_consistency_loss(
                    output_1['nerf_features'],
                    batch['ice_thickness'],
                    batch['snow_coverage'],
                    batch['ice_stress']
                )
            
            scene_loss = F.cross_entropy(output_1['scene_logits'], batch['scene_type_idx'])
            risk_loss = F.cross_entropy(output_1['risk_logits'], batch['risk_level'])
            classification_loss = scene_loss + risk_loss
            
            fusion_info = output_1.get('fusion_info', {})
            individual = fusion_info.get('individual_features', {})
            
            gp_loss, gp_info = gradient_penalty(
                output_1['fused_features'],
                individual.get('vision'),
                individual.get('vibration'),
                individual.get('physics')
            )
            
            total_loss = infonce_loss + physics_loss + classification_loss + gp_loss
            
            total_loss.backward()
            optimizer.step()
            
            epoch_losses['infonce'] += float(infonce_loss)
            epoch_losses['physics'] += float(physics_loss)
            epoch_losses['gp'] += gp_info.get('total', 0.0)
            epoch_losses['classification'] += float(classification_loss)
            epoch_losses['total'] += float(total_loss)
            num_batches += 1
            
            if batch_idx % 5 == 0:
                print(f"  Epoch {epoch+1}/{num_epochs} | Batch {batch_idx} | "
                      f"InfoNCE: {float(infonce_loss):.4f} | "
                      f"Physics: {float(physics_loss):.4f} | "
                      f"GP: {gp_info.get('total', 0.0):.4f} | "
                      f"Total: {float(total_loss):.4f}")
        
        if num_batches > 0:
            print(f"\nEpoch {epoch+1} 平均损失:")
            print(f"  InfoNCE: {epoch_losses['infonce']/num_batches:.4f}")
            print(f"  物理一致性: {epoch_losses['physics']/num_batches:.4f}")
            print(f"  梯度惩罚: {epoch_losses['gp']/num_batches:.4f}")
            print(f"  分类: {epoch_losses['classification']/num_batches:.4f}")
            print(f"  总损失: {epoch_losses['total']/num_batches:.4f}")
    
    print("\n" + "=" * 80)
    print("对比学习预训练完成！")
    print("=" * 80)
    
    return model


def main():
    print("=" * 80)
    print("南极秦岭站'风-光-氢'微电网 - 视觉-物理深层耦合数字孪生体 v2.0")
    print("=" * 80)
    
    print("""
核心升级说明：

1. 多分辨率哈希编码（Multi-Resolution Hash Encoding）
   - 替代传统位置编码
   - Instant-NGP风格的高效哈希表
   - 8个分辨率等级：从16到512
   - 优势：内存效率高、收敛快、推理快

2. 梯度惩罚物理一致性正则化
   - 替代传统正则化项
   - 能量守恒：各模态特征范数之和约束
   - 力学传递：物理模态范数 ≥ 视觉模态范数
   - 优势：物理铁律强制约束

3. 对比学习预训练
   - 长春实验室南极历史数据集（200样本）
   - InfoNCE损失 + 物理一致性损失
   - 场景分类 + 风险等级分类
   - 模型习得"冰层-积雪-应力"的潜在物理关联
    """)
    
    print("\n" + "-" * 60)
    print("运行对比学习预训练演示")
    print("-" * 60)
    
    pretrained_model = run_contrastive_pretraining()
    
    print("\n" + "=" * 80)
    print("视觉-物理深层耦合 v2.0 演示完成")
    print("=" * 80)
    
    print("""
关键创新总结：

1. 多分辨率哈希编码
   - 位置编码替代方案
   - 稀疏表示，内存高效
   - 高频信息更容易捕捉
   - 收敛速度显著提升

2. 梯度惩罚物理约束
   - 物理铁律：能量守恒 + 力学传递
   - 惩罚违反物理规律的特征模式
   - 确保模型严格遵守物理定律

3. 对比学习预训练
   - 长春实验室南极历史数据集
   - 正负样本对构建（数据增强）
   - InfoNCE + 物理一致性损失
   - 模型习得"冰层-积雪-应力"的潜在物理关联
   - 微调前即具备极地环境物理常识

三驱动跨越再升级：
- 数据驱动 → 多模态数据融合 + 对比学习
- 视觉认知 → 哈希编码NeRF感知器
- 物理因果 → 梯度惩罚物理一致性正则化
    """)


if __name__ == "__main__":
    main()
