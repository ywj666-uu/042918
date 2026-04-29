"""
Actor-Critic网络 - 用于深度强化学习
基于PyTorch实现
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from dataclasses import dataclass
from typing import Optional, Tuple, Dict


@dataclass
class NetworkConfig:
    """网络配置"""
    state_dim: int = 16
    action_dim: int = 5
    hidden_dims: Tuple[int, int, int] = (256, 128, 64)
    lstm_hidden_size: int = 128
    lstm_num_layers: int = 2
    dropout: float = 0.2
    activation: str = 'relu'
    log_std_min: float = -20
    log_std_max: float = 2


class LSTMEncoder(nn.Module):
    """
    LSTM时序特征编码器
    用于处理历史气象和能耗数据的时序特征
    """
    
    def __init__(self, 
                 input_size: int,
                 hidden_size: int = 128,
                 num_layers: int = 2,
                 dropout: float = 0.2):
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=False
        )
        
        self.layer_norm = nn.LayerNorm(hidden_size)
        
        self._init_weights()

    def _init_weights(self):
        """初始化权重"""
        for name, param in self.lstm.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)

    def forward(self, 
                x: torch.Tensor,
                hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
                ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        前向传播
        
        参数:
            x: 输入序列 [batch, seq_len, input_size]
            hidden: 隐藏状态 (h0, c0)
            
        返回:
            output: LSTM输出
            hidden: 新的隐藏状态
        """
        batch_size = x.size(0)
        
        if hidden is None:
            h0 = x.new_zeros(self.num_layers, batch_size, self.hidden_size)
            c0 = x.new_zeros(self.num_layers, batch_size, self.hidden_size)
            hidden = (h0, c0)
        
        output, hidden = self.lstm(x, hidden)
        
        output = self.layer_norm(output)
        
        return output, hidden

    def get_initial_hidden(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """获取初始隐藏状态"""
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device)
        c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device)
        return (h0, c0)


class AttentionLayer(nn.Module):
    """
    注意力机制层
    用于加权组合时序特征
    """
    
    def __init__(self, hidden_size: int):
        super().__init__()
        
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1)
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        前向传播
        
        参数:
            x: 输入 [batch, seq_len, hidden_size]
            mask: 掩码 [batch, seq_len]
            
        返回:
            加权输出 [batch, hidden_size]
        """
        attn_weights = self.attention(x).squeeze(-1)
        
        if mask is not None:
            attn_weights = attn_weights.masked_fill(~mask, float('-inf'))
        
        attn_weights = F.softmax(attn_weights, dim=-1)
        
        weighted = torch.bmm(attn_weights.unsqueeze(1), x).squeeze(1)
        
        return weighted


class HybridLSTMModel(nn.Module):
    """
    混合LSTM模型
    结合LSTM时序编码器和注意力机制
    """
    
    def __init__(self,
                 input_size: int,
                 lstm_hidden_size: int = 128,
                 lstm_num_layers: int = 2,
                 output_size: int = 64,
                 dropout: float = 0.2):
        super().__init__()
        
        self.lstm_encoder = LSTMEncoder(
            input_size=input_size,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            dropout=dropout
        )
        
        self.attention = AttentionLayer(lstm_hidden_size)
        
        self.fc = nn.Sequential(
            nn.Linear(lstm_hidden_size, lstm_hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden_size, output_size)
        )
        
        self.output_size = output_size

    def forward(self, 
                x: torch.Tensor,
                hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
                ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        前向传播
        
        参数:
            x: 输入序列 [batch, seq_len, input_size]
            hidden: LSTM隐藏状态
            
        返回:
            output: 特征输出 [batch, output_size]
            hidden: 新的隐藏状态
        """
        lstm_output, hidden = self.lstm_encoder(x, hidden)
        
        attn_output = self.attention(lstm_output)
        
        output = self.fc(attn_output)
        
        return output, hidden


class ActorNetwork(nn.Module):
    """
    Actor网络 (策略网络)
    输出动作的高斯分布参数
    """
    
    def __init__(self,
                 state_dim: int,
                 action_dim: int,
                 hidden_dims: Tuple[int, int, int] = (256, 128, 64),
                 log_std_min: float = -20,
                 log_std_max: float = 2,
                 dropout: float = 0.2,
                 use_lstm: bool = True,
                 lstm_seq_len: int = 24):
        super().__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        self.use_lstm = use_lstm
        self.lstm_seq_len = lstm_seq_len
        
        if use_lstm:
            self.lstm_encoder = HybridLSTMModel(
                input_size=state_dim,
                lstm_hidden_size=128,
                lstm_num_layers=2,
                output_size=hidden_dims[0],
                dropout=dropout
            )
            input_dim = hidden_dims[0]
        else:
            input_dim = state_dim
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        self.shared_layers = nn.Sequential(*layers)
        
        self.mean_layer = nn.Linear(prev_dim, action_dim)
        self.log_std_layer = nn.Linear(prev_dim, action_dim)
        
        self._init_weights()

    def _init_weights(self):
        """初始化权重"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=0.01)
                nn.init.zeros_(module.bias)

    def forward(self, 
                state: torch.Tensor,
                lstm_hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
                ) -> Tuple[torch.Tensor, torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        前向传播
        
        参数:
            state: 状态 [batch, state_dim] 或 [batch, seq_len, state_dim]
            lstm_hidden: LSTM隐藏状态
            
        返回:
            mean: 动作均值
            log_std: 动作对数标准差
            lstm_hidden: 新的LSTM隐藏状态
        """
        new_lstm_hidden = None
        
        if self.use_lstm and state.dim() == 3:
            x, new_lstm_hidden = self.lstm_encoder(state, lstm_hidden)
        else:
            x = state
        
        x = self.shared_layers(x)
        
        mean = torch.tanh(self.mean_layer(x))
        
        log_std = self.log_std_layer(x)
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        
        return mean, log_std, new_lstm_hidden

    def sample(self, 
                state: torch.Tensor,
                lstm_hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                deterministic: bool = False
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        采样动作
        
        参数:
            state: 状态
            lstm_hidden: LSTM隐藏状态
            deterministic: 是否确定性采样
            
        返回:
            action: 动作
            log_prob: 对数概率
            entropy: 熵
            lstm_hidden: 新的隐藏状态
        """
        mean, log_std, new_lstm_hidden = self.forward(state, lstm_hidden)
        std = log_std.exp()
        
        normal = Normal(mean, std)
        
        if deterministic:
            action = mean
            log_prob = normal.log_prob(action).sum(dim=-1, keepdim=True)
        else:
            x_t = normal.rsample()
            action = torch.tanh(x_t)
            
            log_prob = normal.log_prob(x_t)
            log_prob -= torch.log(1 - action.pow(2) + 1e-6)
            log_prob = log_prob.sum(dim=-1, keepdim=True)
        
        entropy = normal.entropy().sum(dim=-1, keepdim=True)
        
        return action, log_prob, entropy, new_lstm_hidden


class CriticNetwork(nn.Module):
    """
    Critic网络 (价值网络)
    估计状态-动作对的价值
    """
    
    def __init__(self,
                 state_dim: int,
                 action_dim: int,
                 hidden_dims: Tuple[int, int, int] = (256, 128, 64),
                 dropout: float = 0.2,
                 use_lstm: bool = True):
        super().__init__()
        
        self.use_lstm = use_lstm
        
        if use_lstm:
            self.lstm_encoder = HybridLSTMModel(
                input_size=state_dim,
                lstm_hidden_size=128,
                lstm_num_layers=2,
                output_size=hidden_dims[0] // 2,
                dropout=dropout
            )
            state_input_dim = hidden_dims[0] // 2
        else:
            state_input_dim = state_dim
        
        input_dim = state_input_dim + action_dim
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, 1))
        
        self.q_network = nn.Sequential(*layers)
        
        self._init_weights()

    def _init_weights(self):
        """初始化权重"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=1.0)
                nn.init.zeros_(module.bias)

    def forward(self, 
                state: torch.Tensor,
                action: torch.Tensor,
                lstm_hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
                ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        前向传播
        
        参数:
            state: 状态
            action: 动作
            lstm_hidden: LSTM隐藏状态
            
        返回:
            q_value: Q值
            lstm_hidden: 新的隐藏状态
        """
        new_lstm_hidden = None
        
        if self.use_lstm and state.dim() == 3:
            state_features, new_lstm_hidden = self.lstm_encoder(state, lstm_hidden)
        else:
            state_features = state
        
        x = torch.cat([state_features, action], dim=-1)
        
        q_value = self.q_network(x)
        
        return q_value, new_lstm_hidden


class ActorCritic(nn.Module):
    """
    Actor-Critic整合模型
    """
    
    def __init__(self,
                 state_dim: int,
                 action_dim: int,
                 hidden_dims: Tuple[int, int, int] = (256, 128, 64),
                 log_std_min: float = -20,
                 log_std_max: float = 2,
                 dropout: float = 0.2,
                 use_lstm: bool = True):
        super().__init__()
        
        self.actor = ActorNetwork(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dims=hidden_dims,
            log_std_min=log_std_min,
            log_std_max=log_std_max,
            dropout=dropout,
            use_lstm=use_lstm
        )
        
        self.critic1 = CriticNetwork(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dims=hidden_dims,
            dropout=dropout,
            use_lstm=use_lstm
        )
        
        self.critic2 = CriticNetwork(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dims=hidden_dims,
            dropout=dropout,
            use_lstm=use_lstm
        )

    def get_action(self, 
                   state: torch.Tensor,
                   lstm_hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                   deterministic: bool = False
                   ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """获取动作"""
        with torch.no_grad():
            action, _, _, new_lstm_hidden = self.actor.sample(
                state, lstm_hidden, deterministic
            )
        return action, new_lstm_hidden

    def save_model(self, path: str):
        """保存模型"""
        torch.save({
            'actor_state_dict': self.actor.state_dict(),
            'critic1_state_dict': self.critic1.state_dict(),
            'critic2_state_dict': self.critic2.state_dict()
        }, path)

    def load_model(self, path: str, device: torch.device = None):
        """加载模型"""
        if device is None:
            device = torch.device('cpu')
        
        checkpoint = torch.load(path, map_location=device)
        self.actor.load_state_dict(checkpoint['actor_state_dict'])
        self.critic1.load_state_dict(checkpoint['critic1_state_dict'])
        self.critic2.load_state_dict(checkpoint['critic2_state_dict'])
