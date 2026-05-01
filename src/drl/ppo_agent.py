"""
PPO智能体 - Proximal Policy Optimization
基于PyTorch实现
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from dataclasses import dataclass
from typing import Optional, Dict, List, Tuple, Any
import numpy as np
from collections import deque

from .actor_critic import ActorCritic, NetworkConfig


@dataclass
class TrainingConfig:
    """PPO训练配置"""
    lr_actor: float = 3e-4
    lr_critic: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    clip_coef: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    n_epochs: int = 10
    batch_size: int = 64
    n_steps: int = 2048
    use_sde: bool = False
    normalize_advantage: bool = True
    target_kl: Optional[float] = 0.01
    learning_rate_decay: bool = True
    lr_decay_rate: float = 0.99


@dataclass
class Transition:
    """经验数据转换"""
    state: torch.Tensor
    action: torch.Tensor
    reward: torch.Tensor
    done: torch.Tensor
    value: torch.Tensor
    log_prob: torch.Tensor
    next_state: Optional[torch.Tensor] = None


class PPOBuffer:
    """
    PPO经验缓冲区
    存储轨迹数据用于训练
    """
    
    def __init__(self, 
                 buffer_size: int,
                 state_dim: int,
                 action_dim: int,
                 device: torch.device):
        self.buffer_size = buffer_size
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = device
        
        self.reset()

    def reset(self):
        """重置缓冲区"""
        self.states = torch.zeros((self.buffer_size, self.state_dim), 
                                   dtype=torch.float32, device=self.device)
        self.actions = torch.zeros((self.buffer_size, self.action_dim),
                                     dtype=torch.float32, device=self.device)
        self.rewards = torch.zeros((self.buffer_size, 1),
                                    dtype=torch.float32, device=self.device)
        self.dones = torch.zeros((self.buffer_size, 1),
                                   dtype=torch.float32, device=self.device)
        self.values = torch.zeros((self.buffer_size, 1),
                                    dtype=torch.float32, device=self.device)
        self.log_probs = torch.zeros((self.buffer_size, 1),
                                       dtype=torch.float32, device=self.device)
        
        self.advantages = torch.zeros((self.buffer_size, 1),
                                        dtype=torch.float32, device=self.device)
        self.returns = torch.zeros((self.buffer_size, 1),
                                     dtype=torch.float32, device=self.device)
        
        self.ptr = 0
        self.path_start_idx = 0

    def store(self,
              state: torch.Tensor,
              action: torch.Tensor,
              reward: float,
              done: bool,
              value: torch.Tensor,
              log_prob: torch.Tensor):
        """存储一步经验"""
        assert self.ptr < self.buffer_size
        
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.dones[self.ptr] = done
        self.values[self.ptr] = value
        self.log_probs[self.ptr] = log_prob
        
        self.ptr += 1

    def finish_path(self, 
                     last_value: torch.Tensor,
                     gamma: float,
                     gae_lambda: float):
        """
        完成一条轨迹，计算GAE优势和回报
        
        参数:
            last_value: 最后状态的价值估计
            gamma: 折扣因子
            gae_lambda: GAE lambda
        """
        path_slice = slice(self.path_start_idx, self.ptr)
        rewards = torch.cat([self.rewards[path_slice], last_value.unsqueeze(0)])
        values = torch.cat([self.values[path_slice], last_value.unsqueeze(0)])
        dones = torch.cat([self.dones[path_slice], 
                           torch.tensor([[0.0]], device=self.device)])
        
        deltas = rewards[:-1] + gamma * values[1:] * (1 - dones[1:]) - values[:-1]
        
        advantages = torch.zeros_like(deltas)
        last_advantage = 0.0
        
        for t in reversed(range(len(deltas))):
            advantages[t] = deltas[t] + gamma * gae_lambda * (1 - dones[t]) * last_advantage
            last_advantage = advantages[t]
        
        returns = advantages + values[:-1]
        
        self.advantages[path_slice] = advantages
        self.returns[path_slice] = returns
        
        self.path_start_idx = self.ptr

    def get(self, batch_size: int = 64) -> Dict[str, torch.Tensor]:
        """
        获取批量数据用于训练
        
        参数:
            batch_size: 批量大小
            
        返回:
            包含训练数据的字典
        """
        assert self.ptr == self.buffer_size
        
        indices = np.random.permutation(self.buffer_size)
        
        for start_idx in range(0, self.buffer_size, batch_size):
            end_idx = min(start_idx + batch_size, self.buffer_size)
            batch_indices = indices[start_idx:end_idx]
            
            yield {
                'states': self.states[batch_indices],
                'actions': self.actions[batch_indices],
                'old_values': self.values[batch_indices],
                'old_log_probs': self.log_probs[batch_indices],
                'advantages': self.advantages[batch_indices],
                'returns': self.returns[batch_indices]
            }

    def size(self) -> int:
        """获取当前存储的步数"""
        return self.ptr


class PPOAgent:
    """
    PPO智能体
    实现Proximal Policy Optimization算法
    """
    
    def __init__(self,
                 state_dim: int,
                 action_dim: int,
                 config: Optional[TrainingConfig] = None,
                 device: Optional[str] = None):
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.config = config or TrainingConfig()
        
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        self.actor_critic = ActorCritic(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dims=(256, 128, 64),
            use_lstm=False
        ).to(self.device)
        
        self.actor_optimizer = optim.Adam(
            self.actor_critic.actor.parameters(),
            lr=self.config.lr_actor,
            eps=1e-5
        )
        self.critic1_optimizer = optim.Adam(
            self.actor_critic.critic1.parameters(),
            lr=self.config.lr_critic,
            eps=1e-5
        )
        self.critic2_optimizer = optim.Adam(
            self.actor_critic.critic2.parameters(),
            lr=self.config.lr_critic,
            eps=1e-5
        )
        
        self.buffer = PPOBuffer(
            buffer_size=self.config.n_steps,
            state_dim=state_dim,
            action_dim=action_dim,
            device=self.device
        )
        
        self.total_steps = 0
        self.training_stats = {
            'actor_loss': [],
            'critic_loss': [],
            'entropy': [],
            'approx_kl': [],
            'clip_fraction': []
        }

    def select_action(self, 
                      state: np.ndarray,
                      deterministic: bool = False) -> Tuple[np.ndarray, Dict]:
        """
        选择动作
        
        参数:
            state: 状态数组
            deterministic: 是否确定性选择
            
        返回:
            动作和信息字典
        """
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            
            action, log_prob, entropy, _ = self.actor_critic.actor.sample(
                state_tensor, deterministic=deterministic
            )
            
            value1, _ = self.actor_critic.critic1(state_tensor, action)
            value2, _ = self.actor_critic.critic2(state_tensor, action)
            value = torch.min(value1, value2)
            
            action_np = action.cpu().numpy().flatten()
            
            info = {
                'log_prob': log_prob.item(),
                'value': value.item(),
                'entropy': entropy.item() if entropy is not None else 0
            }
            
            return action_np, info

    def store_transition(self,
                          state: np.ndarray,
                          action: np.ndarray,
                          reward: float,
                          done: bool,
                          info: Dict):
        """存储经验到缓冲区"""
        state_tensor = torch.FloatTensor(state).to(self.device)
        action_tensor = torch.FloatTensor(action).to(self.device)
        value_tensor = torch.FloatTensor([info['value']]).to(self.device)
        log_prob_tensor = torch.FloatTensor([info['log_prob']]).to(self.device)
        
        self.buffer.store(
            state=state_tensor,
            action=action_tensor,
            reward=reward,
            done=done,
            value=value_tensor,
            log_prob=log_prob_tensor
        )

    def finish_trajectory(self, last_state: np.ndarray, done: bool):
        """完成一条轨迹"""
        with torch.no_grad():
            last_state_tensor = torch.FloatTensor(last_state).unsqueeze(0).to(self.device)
            
            dummy_action = torch.zeros((1, self.action_dim), device=self.device)
            last_value1, _ = self.actor_critic.critic1(last_state_tensor, dummy_action)
            last_value2, _ = self.actor_critic.critic2(last_state_tensor, dummy_action)
            last_value = torch.min(last_value1, last_value2).squeeze(0)
        
        self.buffer.finish_path(
            last_value=last_value,
            gamma=self.config.gamma,
            gae_lambda=self.config.gae_lambda
        )

    def train(self) -> Dict[str, float]:
        """
        执行一次训练迭代
        
        返回:
            训练统计信息
        """
        epoch_stats = {
            'actor_loss': [],
            'critic_loss': [],
            'entropy': [],
            'approx_kl': [],
            'clip_fraction': []
        }
        
        for _ in range(self.config.n_epochs):
            for batch in self.buffer.get(batch_size=self.config.batch_size):
                states = batch['states']
                actions = batch['actions']
                old_values = batch['old_values']
                old_log_probs = batch['old_log_probs']
                advantages = batch['advantages']
                returns = batch['returns']
                
                if self.config.normalize_advantage:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
                
                mean, log_std, _ = self.actor_critic.actor(states)
                std = log_std.exp()
                
                normal = torch.distributions.Normal(mean, std)
                log_probs = normal.log_prob(actions).sum(dim=-1, keepdim=True)
                
                entropy = normal.entropy().sum(dim=-1, keepdim=True).mean()
                
                ratio = torch.exp(log_probs - old_log_probs)
                
                surr1 = ratio * advantages
                surr2 = torch.clamp(ratio, 1 - self.config.clip_epsilon, 
                                     1 + self.config.clip_epsilon) * advantages
                actor_loss = -torch.min(surr1, surr2).mean()
                
                approx_kl = ((log_probs - old_log_probs) ** 2).mean().item()
                
                clip_fraction = ((ratio - 1).abs() > self.config.clip_epsilon).float().mean().item()
                
                values1, _ = self.actor_critic.critic1(states, actions)
                values2, _ = self.actor_critic.critic2(states, actions)
                
                value_pred_clipped = old_values + torch.clamp(
                    values1 - old_values,
                    -self.config.clip_coef,
                    self.config.clip_coef
                )
                value_losses1 = (values1 - returns) ** 2
                value_losses_clipped = (value_pred_clipped - returns) ** 2
                critic1_loss = 0.5 * torch.max(value_losses1, value_losses_clipped).mean()
                
                critic2_loss = 0.5 * ((values2 - returns) ** 2).mean()
                
                total_actor_loss = actor_loss - self.config.entropy_coef * entropy
                total_critic_loss = self.config.value_coef * (critic1_loss + critic2_loss)
                
                self.actor_optimizer.zero_grad()
                total_actor_loss.backward(retain_graph=True)
                nn.utils.clip_grad_norm_(self.actor_critic.actor.parameters(), 
                                         self.config.max_grad_norm)
                self.actor_optimizer.step()
                
                self.critic1_optimizer.zero_grad()
                critic1_loss.backward(retain_graph=True)
                nn.utils.clip_grad_norm_(self.actor_critic.critic1.parameters(),
                                         self.config.max_grad_norm)
                self.critic1_optimizer.step()
                
                self.critic2_optimizer.zero_grad()
                critic2_loss.backward()
                nn.utils.clip_grad_norm_(self.actor_critic.critic2.parameters(),
                                         self.config.max_grad_norm)
                self.critic2_optimizer.step()
                
                epoch_stats['actor_loss'].append(actor_loss.item())
                epoch_stats['critic_loss'].append((critic1_loss.item() + critic2_loss.item()) / 2)
                epoch_stats['entropy'].append(entropy.item())
                epoch_stats['approx_kl'].append(approx_kl)
                epoch_stats['clip_fraction'].append(clip_fraction)
                
                if self.config.target_kl is not None and approx_kl > 1.5 * self.config.target_kl:
                    break
        
        for key in epoch_stats:
            self.training_stats[key].append(np.mean(epoch_stats[key]))
        
        self.buffer.reset()
        
        return {k: np.mean(v) for k, v in epoch_stats.items()}

    def update_learning_rate(self, decay_rate: Optional[float] = None):
        """更新学习率"""
        if decay_rate is None:
            decay_rate = self.config.lr_decay_rate
        
        for optimizer in [self.actor_optimizer, self.critic1_optimizer, self.critic2_optimizer]:
            for param_group in optimizer.param_groups:
                param_group['lr'] *= decay_rate

    def save(self, path: str):
        """保存模型"""
        self.actor_critic.save_model(path)
        
        torch.save({
            'actor_optimizer_state_dict': self.actor_optimizer.state_dict(),
            'critic1_optimizer_state_dict': self.critic1_optimizer.state_dict(),
            'critic2_optimizer_state_dict': self.critic2_optimizer.state_dict(),
            'total_steps': self.total_steps,
            'training_stats': self.training_stats
        }, path + '_optimizers.pth')

    def load(self, path: str):
        """加载模型"""
        self.actor_critic.load_model(path, self.device)
        
        optimizer_path = path + '_optimizers.pth'
        if os.path.exists(optimizer_path):
            import os
            checkpoint = torch.load(optimizer_path, map_location=self.device)
            self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer_state_dict'])
            self.critic1_optimizer.load_state_dict(checkpoint['critic1_optimizer_state_dict'])
            self.critic2_optimizer.load_state_dict(checkpoint['critic2_optimizer_state_dict'])
            self.total_steps = checkpoint.get('total_steps', 0)
            self.training_stats = checkpoint.get('training_stats', {})

    def get_statistics(self) -> Dict:
        """获取训练统计"""
        return {
            'total_steps': self.total_steps,
            **{k: v[-1] if v else 0 for k, v in self.training_stats.items()}
        }
