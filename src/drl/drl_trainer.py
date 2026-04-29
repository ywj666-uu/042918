"""
DRL训练器 - 用于训练微电网控制智能体
"""

import torch
import numpy as np
from dataclasses import dataclass
from typing import Optional, Dict, List, Tuple, Any
from datetime import datetime
import os
from collections import deque

from .microgrid_env import MicrogridEnv
from .ppo_agent import PPOAgent, TrainingConfig


@dataclass
class TrainerConfig:
    """训练器配置"""
    total_timesteps: int = 1_000_000
    eval_interval: int = 10000
    eval_episodes: int = 5
    save_interval: int = 50000
    log_interval: int = 1000
    tensorboard_log: bool = True
    verbose: int = 1
    
    early_stopping_patience: int = 20
    early_stopping_min_delta: float = 0.01
    
    max_episode_steps: int = 8760


class DRLTrainer:
    """
    深度强化学习训练器
    用于训练微电网控制智能体
    """
    
    def __init__(self,
                 env: MicrogridEnv,
                 agent: PPOAgent,
                 config: Optional[TrainerConfig] = None,
                 log_dir: str = "./logs",
                 model_dir: str = "./models"):
        
        self.env = env
        self.agent = agent
        self.config = config or TrainerConfig()
        
        self.log_dir = log_dir
        self.model_dir = model_dir
        
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(model_dir, exist_ok=True)
        
        self.total_timesteps = 0
        self.num_episodes = 0
        
        self.episode_rewards = []
        self.episode_lengths = []
        self.eval_rewards = []
        
        self.best_eval_reward = -float('inf')
        self.patience_counter = 0
        
        self.training_history = {
            'timesteps': [],
            'episode_reward': [],
            'eval_reward': [],
            'actor_loss': [],
            'critic_loss': [],
            'entropy': []
        }

    def _log(self, message: str, level: int = 1):
        """日志记录"""
        if self.config.verbose >= level:
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            print(f"[{timestamp}] {message}")

    def train(self) -> Dict:
        """
        执行完整训练流程
        
        返回:
            训练统计信息
        """
        self._log("=" * 60)
        self._log("开始训练微电网DRL智能体")
        self._log("=" * 60)
        
        self._log(f"环境: 状态维度={self.env.observation_space.shape}, "
                  f"动作维度={self.env.action_space.shape}")
        self._log(f"训练配置: 总步数={self.config.total_timesteps}, "
                  f"评估间隔={self.config.eval_interval}")
        self._log(f"设备: {self.agent.device}")
        
        state, _ = self.env.reset()
        episode_reward = 0.0
        episode_step = 0
        
        while self.total_timesteps < self.config.total_timesteps:
            action, info = self.agent.select_action(state)
            
            next_state, reward, terminated, truncated, step_info = self.env.step(action)
            done = terminated or truncated
            
            self.agent.store_transition(
                state=state,
                action=action,
                reward=reward,
                done=done,
                info=info
            )
            
            state = next_state
            episode_reward += reward
            episode_step += 1
            self.total_timesteps += 1
            
            if self.total_timesteps % self.config.log_interval == 0:
                self._log(f"步骤 {self.total_timesteps}: "
                         f"累计奖励={self.agent.training_stats.get('actor_loss', [0])[-1] if self.agent.training_stats['actor_loss'] else 0:.4f}")
            
            if self.agent.buffer.size() >= self.agent.config.n_steps:
                self.agent.finish_trajectory(next_state, done)
                train_stats = self.agent.train()
                
                self.training_history['timesteps'].append(self.total_timesteps)
                self.training_history['actor_loss'].append(train_stats['actor_loss'])
                self.training_history['critic_loss'].append(train_stats['critic_loss'])
                self.training_history['entropy'].append(train_stats['entropy'])
                
                self._log(f"训练更新 @ 步骤 {self.total_timesteps}: "
                         f"Actor Loss={train_stats['actor_loss']:.4f}, "
                         f"Critic Loss={train_stats['critic_loss']:.4f}, "
                         f"Entropy={train_stats['entropy']:.4f}")
            
            if self.total_timesteps % self.config.eval_interval == 0:
                eval_stats = self.evaluate()
                self.eval_rewards.append(eval_stats['avg_reward'])
                self.training_history['eval_reward'].append(eval_stats['avg_reward'])
                
                self._log(f"\n{'='*40}")
                self._log(f"评估结果 @ 步骤 {self.total_timesteps}")
                self._log(f"{'='*40}")
                self._log(f"  平均奖励: {eval_stats['avg_reward']:.2f}")
                self._log(f"  标准差: {eval_stats['std_reward']:.2f}")
                self._log(f"  平均效率: {eval_stats['avg_efficiency']:.2%}")
                self._log(f"  停电次数: {eval_stats['avg_outages']:.1f}")
                self._log(f"  极端事件处理: {eval_stats['avg_extreme_survival']:.2%}")
                
                if eval_stats['avg_reward'] > self.best_eval_reward + self.config.early_stopping_min_delta:
                    self.best_eval_reward = eval_stats['avg_reward']
                    self.patience_counter = 0
                    self._log(f"  [新纪录] 保存最优模型...")
                    self.agent.save(os.path.join(self.model_dir, "best_model.pth"))
                else:
                    self.patience_counter += 1
                    self._log(f"  早停耐心: {self.patience_counter}/{self.config.early_stopping_patience}")
                
                if self.patience_counter >= self.config.early_stopping_patience:
                    self._log(f"\n早停触发! 最佳评估奖励: {self.best_eval_reward:.2f}")
                    break
                
                self._log(f"{'='*40}\n")
            
            if self.total_timesteps % self.config.save_interval == 0:
                model_path = os.path.join(self.model_dir, f"model_{self.total_timesteps}.pth")
                self.agent.save(model_path)
                self._log(f"模型已保存: {model_path}")
            
            if done:
                self.num_episodes += 1
                self.episode_rewards.append(episode_reward)
                self.episode_lengths.append(episode_step)
                self.training_history['episode_reward'].append(episode_reward)
                
                self._log(f"回合 {self.num_episodes} 结束: "
                         f"奖励={episode_reward:.2f}, 步数={episode_step}")
                
                state, _ = self.env.reset()
                episode_reward = 0.0
                episode_step = 0
        
        self._log("\n" + "=" * 60)
        self._log("训练完成!")
        self._log(f"总训练步数: {self.total_timesteps}")
        self._log(f"总回合数: {self.num_episodes}")
        self._log(f"最佳评估奖励: {self.best_eval_reward:.2f}")
        self._log("=" * 60)
        
        final_stats = self.get_statistics()
        
        return final_stats

    def evaluate(self, num_episodes: Optional[int] = None) -> Dict:
        """
        评估智能体性能
        
        参数:
            num_episodes: 评估回合数
            
        返回:
            评估统计信息
        """
        if num_episodes is None:
            num_episodes = self.config.eval_episodes
        
        episode_rewards = []
        episode_efficiencies = []
        episode_outages = []
        episode_extreme_survival = []
        
        for _ in range(num_episodes):
            state, _ = self.env.reset()
            done = False
            episode_reward = 0.0
            episode_info = {'efficiencies': [], 'outages': 0, 'extreme_events': 0, 'extreme_survived': 0}
            
            while not done:
                action, _ = self.agent.select_action(state, deterministic=True)
                next_state, reward, terminated, truncated, step_info = self.env.step(action)
                done = terminated or truncated
                
                episode_reward += reward
                
                if 'energy_efficiency' in step_info:
                    episode_info['efficiencies'].append(step_info['energy_efficiency'])
                
                if step_info.get('unmet_demand', 0) > 0.1:
                    episode_info['outages'] += 1
                
                if step_info.get('environment', {}).get('current_environment') != 'normal':
                    episode_info['extreme_events'] += 1
                    if step_info.get('unmet_demand', 0) < 5:
                        episode_info['extreme_survived'] += 1
                
                state = next_state
            
            episode_rewards.append(episode_reward)
            
            if episode_info['efficiencies']:
                episode_efficiencies.append(np.mean(episode_info['efficiencies']))
            
            episode_outages.append(episode_info['outages'])
            
            if episode_info['extreme_events'] > 0:
                episode_extreme_survival.append(
                    episode_info['extreme_survived'] / episode_info['extreme_events']
                )
        
        return {
            'avg_reward': np.mean(episode_rewards),
            'std_reward': np.std(episode_rewards),
            'min_reward': np.min(episode_rewards),
            'max_reward': np.max(episode_rewards),
            'avg_efficiency': np.mean(episode_efficiencies) if episode_efficiencies else 0,
            'avg_outages': np.mean(episode_outages),
            'avg_extreme_survival': np.mean(episode_extreme_survival) if episode_extreme_survival else 1.0,
            'num_episodes': num_episodes
        }

    def test_agent(self, 
                    env: Optional[MicrogridEnv] = None,
                    num_episodes: int = 1,
                    deterministic: bool = True,
                    render: bool = False) -> Dict:
        """
        测试训练好的智能体
        
        参数:
            env: 测试环境
            num_episodes: 测试回合数
            deterministic: 是否确定性策略
            render: 是否渲染
            
        返回:
            测试统计信息
        """
        if env is None:
            env = self.env
        
        all_rewards = []
        all_history = []
        
        for episode in range(num_episodes):
            state, _ = env.reset()
            done = False
            episode_reward = 0.0
            episode_history = []
            
            while not done:
                action, info = self.agent.select_action(state, deterministic=deterministic)
                next_state, reward, terminated, truncated, step_info = env.step(action)
                done = terminated or truncated
                
                episode_reward += reward
                
                episode_history.append({
                    'state': state.copy(),
                    'action': action.copy(),
                    'reward': reward,
                    'info': step_info
                })
                
                if render:
                    env.render()
                
                state = next_state
            
            all_rewards.append(episode_reward)
            all_history.append(episode_history)
            
            self._log(f"测试回合 {episode + 1}: 奖励={episode_reward:.2f}")
        
        return {
            'avg_reward': np.mean(all_rewards),
            'std_reward': np.std(all_rewards),
            'all_rewards': all_rewards,
            'histories': all_history
        }

    def get_statistics(self) -> Dict:
        """获取训练统计"""
        return {
            'total_timesteps': self.total_timesteps,
            'num_episodes': self.num_episodes,
            'best_eval_reward': self.best_eval_reward,
            'episode_rewards': self.episode_rewards,
            'eval_rewards': self.eval_rewards,
            'training_history': self.training_history,
            'agent_stats': self.agent.get_statistics()
        }

    def load_best_model(self):
        """加载最优模型"""
        best_model_path = os.path.join(self.model_dir, "best_model.pth")
        if os.path.exists(best_model_path):
            self.agent.load(best_model_path)
            self._log(f"已加载最优模型: {best_model_path}")
        else:
            self._log(f"未找到最优模型: {best_model_path}")
