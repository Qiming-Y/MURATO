"""
多智能体近端策略优化 (MAPPO)
- 在策略：使用轨迹缓冲区，每次更新后清空
- GAE（广义优势估计）计算优势值
- 截断代理目标
- 中心化价值函数（输入所有智能体的观测）
- 样本效率低于离策略方法（设计如此）
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Beta
import config as cfg

from models import Clonable

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class PPOActor(nn.Module):
    """离散Actor，用于轨迹方向选择。"""

    def __init__(self, n_inputs, n_outputs, n_hidden):
        super().__init__()
        self.n_inputs = n_inputs
        self.n_outputs = n_outputs
        self.lin1 = nn.Linear(n_inputs, n_hidden)
        self.lin2 = nn.Linear(n_hidden, n_hidden)
        self.lin3 = nn.Linear(n_hidden, n_outputs)

    def forward(self, x):
        x = torch.tanh(self.lin1(x))
        x = torch.tanh(self.lin2(x))
        return self.lin3(x)

    def get_dist(self, obs):
        logits = self.forward(obs)
        return Categorical(logits=logits)

    def select_action(self, obs, explore=False):
        """返回soft one-hot动作（兼容MADDPG接口）。"""
        logits = self.forward(obs)
        probs = F.softmax(logits, dim=-1)
        if explore:
            dist = Categorical(logits=logits)
            idx = dist.sample()
            # 转换为one-hot以兼容接口
            action = torch.zeros_like(probs)
            if len(action.shape) == 1:
                action[idx] = 1.0
            else:
                action.scatter_(1, idx.unsqueeze(1), 1.0)
            return action
        else:
            return probs


class PPOSpeedActor(nn.Module):
    """Beta policy for bounded stochastic speed; no post-sample clipping."""

    def __init__(self, n_inputs, n_hidden, action_dim=1):
        super().__init__()
        self.n_inputs = n_inputs
        self.action_dim = action_dim
        self.lin1 = nn.Linear(n_inputs, n_hidden)
        self.lin2 = nn.Linear(n_hidden, n_hidden)
        self.mean_layer = nn.Linear(n_hidden, action_dim)
        self.log_std_layer = nn.Linear(n_hidden, action_dim)

    def forward(self, x):
        x = torch.tanh(self.lin1(x))
        x = torch.tanh(self.lin2(x))
        mean = torch.sigmoid(self.mean_layer(x))
        log_std = torch.clamp(self.log_std_layer(x), -10.0, 0.0)
        return mean, log_std

    def get_dist(self, obs):
        mean, log_std = self.forward(obs)
        concentration = F.softplus(log_std) + 2.0
        return Beta(mean.clamp(1e-4, 1 - 1e-4) * concentration,
                    (1.0 - mean.clamp(1e-4, 1 - 1e-4)) * concentration)

    def select_action(self, obs, explore=False):
        dist = self.get_dist(obs)
        if explore:
            action = dist.sample()
        else:
            action = dist.mean
        return action


class CentralizedValueNet(nn.Module):
    """中心化价值函数 V(s_1, ..., s_n)。"""

    def __init__(self, n_inputs, n_hidden):
        super().__init__()
        self.lin1 = nn.Linear(n_inputs, n_hidden)
        self.lin2 = nn.Linear(n_hidden, n_hidden)
        self.lin3 = nn.Linear(n_hidden, 1)

    def forward(self, all_observations):
        x = torch.cat(all_observations, dim=-1)
        x = torch.tanh(self.lin1(x))
        x = torch.tanh(self.lin2(x))
        return self.lin3(x)


class TrajectoryBuffer:
    """在策略数据收集的简单缓冲区。"""

    def __init__(self):
        self.clear()

    def clear(self):
        self.observations = []      # 当前智能体的观测列表
        self.all_observations = []  # 所有智能体的观测列表
        self.actions = []            # 每个智能体的动作列表
        self.rewards = []            # 奖励列表
        self.dones = []              # 终止标志列表
        self.tra_log_probs = []      # 轨迹动作对数概率
        self.speed_log_probs = []    # 速度动作对数概率
        self.off_log_probs = []      # 卸载动作对数概率
        self.values = []             # 价值估计列表

    def add(self, obs, all_obs, action, reward, done, tra_log_prob, speed_log_prob, off_log_prob, value):
        self.observations.append(obs)
        self.all_observations.append(all_obs)
        self.actions.append(action)
        self.rewards.append(reward)
        self.dones.append(done)
        self.tra_log_probs.append(tra_log_prob)
        self.speed_log_probs.append(speed_log_prob)
        self.off_log_probs.append(off_log_prob)
        self.values.append(value)

    def __len__(self):
        return len(self.rewards)


class MAPPOAgent:
    def __init__(self, index, name, env, tra_actor, speed_actor, off_actor, value_net, params):
        self.index = index
        self.name = name
        self.env = env
        self.num_agents = env.n_agents

        # Actor
        self.actor = tra_actor.to(DEVICE)
        self.speed_actor = speed_actor.to(DEVICE)
        self.off_actor = off_actor.to(DEVICE)
        self.actor_optim = torch.optim.Adam(
            list(self.actor.parameters()) + list(self.speed_actor.parameters()) + list(self.off_actor.parameters()),
            lr=params.lr_actor)

        # 中心化价值网络
        self.value_net = value_net.to(DEVICE)
        self.value_optim = torch.optim.Adam(self.value_net.parameters(), lr=params.lr_critic)

        # PPO参数
        self.clip_eps = 0.2
        self.gae_lambda = 0.95
        self.gamma = params.gamma
        self.ppo_epochs = 4
        self.mini_batch_size = 64

        # 缓冲区
        self.buffer = TrajectoryBuffer()

        # 兼容train.py的memory检查的虚拟对象
        self.memory = type('obj', (object,), {'last_episode': 0, 'buffers': {}})()
        self._episode_count = 0

    def act(self, obs, explore=True):
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=DEVICE).detach()

        # 轨迹动作
        tra_action = self.actor.select_action(obs_t, explore=explore).detach()
        # 速度动作
        speed_action = self.speed_actor.select_action(obs_t, explore=explore).detach()
        # 卸载动作
        off_action = self.off_actor.select_action(obs_t, explore=explore).detach()

        return tra_action.cpu(), speed_action.cpu(), off_action.cpu()

    def compute_value(self, all_obs):
        """计算中心化价值。"""
        obs_tensors = [torch.tensor(o, dtype=torch.float32, device=DEVICE).unsqueeze(0) for o in all_obs]
        with torch.no_grad():
            value = self.value_net(obs_tensors)
        return value.item()

    def store_transition(self, obs, action, reward, done, all_obs):
        """存储转移数据，包含对数概率和价值。"""
        obs_t = torch.tensor(obs, dtype=torch.float32, device=DEVICE)

        # 计算对数概率
        with torch.no_grad():
            tra_dist = self.actor.get_dist(obs_t)
            action_t = torch.tensor(action[:12], dtype=torch.float32, device=DEVICE)
            tra_idx = torch.argmax(action_t)
            tra_log_prob = tra_dist.log_prob(tra_idx).item()

            speed_dist = self.speed_actor.get_dist(obs_t)
            speed_t = torch.tensor(action[12:13], dtype=torch.float32, device=DEVICE)
            speed_log_prob = speed_dist.log_prob(speed_t).sum().item()

            off_dist = self.off_actor.get_dist(obs_t)
            off_t = torch.tensor(action[13:], dtype=torch.float32, device=DEVICE)
            off_idx = torch.argmax(off_t)
            off_log_prob = off_dist.log_prob(off_idx).item()

        value = self.compute_value(all_obs)

        self.buffer.add(obs, all_obs, action, reward, done, tra_log_prob, speed_log_prob, off_log_prob, value)

    def experience(self, episode_count, obs, action, reward, new_obs, done):
        """兼容接口 -- 实际存储通过store_transition完成。"""
        self._episode_count = episode_count

    def get_combined_target_action(self, obs):
        tra = self.actor.select_action(obs).detach()
        spd = self.speed_actor.select_action(obs).detach()
        off = self.off_actor.select_action(obs).detach()
        
        return torch.cat([tra, spd, off], dim=-1)

    def update(self, agents):
        """使用收集的轨迹执行PPO更新。"""
        if len(self.buffer) == 0:
            return (torch.tensor(0.0), torch.tensor(0.0)), torch.tensor(0.0), None, None

        # 计算GAE
        advantages, returns = self._compute_gae()

        # 转换为张量
        obs_t = torch.tensor(np.array(self.buffer.observations), dtype=torch.float32, device=DEVICE)
        # all_obs: (T, n_agents, obs_dim) -> 展平为 (T, n_agents*obs_dim) 用于价值网络
        all_obs_arr = np.array(self.buffer.all_observations)  # (T, n_agents, obs_dim)
        all_obs_flat = all_obs_arr.reshape(len(self.buffer), -1)  # (T, n_agents*obs_dim)
        all_obs_t = torch.tensor(all_obs_flat, dtype=torch.float32, device=DEVICE)
        actions_t = torch.tensor(np.array(self.buffer.actions), dtype=torch.float32, device=DEVICE)
        old_tra_lp = torch.tensor(self.buffer.tra_log_probs, dtype=torch.float32, device=DEVICE)
        old_speed_lp = torch.tensor(self.buffer.speed_log_probs, dtype=torch.float32, device=DEVICE)
        old_off_lp = torch.tensor(self.buffer.off_log_probs, dtype=torch.float32, device=DEVICE)

        advantages_t = torch.tensor(advantages, dtype=torch.float32, device=DEVICE)
        returns_t = torch.tensor(returns, dtype=torch.float32, device=DEVICE)

        # 优势标准化
        advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std(unbiased=False) + 1e-8)

        total_actor_loss = 0.0
        total_critic_loss = 0.0
        n_updates = 0

        for _ in range(self.ppo_epochs):
            # 随机小批量
            indices = np.random.permutation(len(self.buffer))
            for start in range(0, len(indices), self.mini_batch_size):
                end = min(start + self.mini_batch_size, len(indices))
                mb_idx = indices[start:end]

                mb_obs = obs_t[mb_idx]
                mb_all_obs = all_obs_t[mb_idx]  # (batch, n_agents*obs_dim)
                mb_actions = actions_t[mb_idx]
                mb_old_tra_lp = old_tra_lp[mb_idx]
                mb_old_speed_lp = old_speed_lp[mb_idx]
                mb_old_off_lp = old_off_lp[mb_idx]

                mb_advantages = advantages_t[mb_idx]
                mb_returns = returns_t[mb_idx]

                # 新的对数概率
                tra_dist = self.actor.get_dist(mb_obs)
                tra_idx = torch.argmax(mb_actions[:, :12], dim=-1)
                new_tra_lp = tra_dist.log_prob(tra_idx)

                speed_dist = self.speed_actor.get_dist(mb_obs)
                new_speed_lp = speed_dist.log_prob(mb_actions[:, 12:13]).sum(dim=-1)

                off_dist = self.off_actor.get_dist(mb_obs)
                off_idx = torch.argmax(mb_actions[:, 13:], dim=-1)
                new_off_lp = off_dist.log_prob(off_idx)

                # PPO比率
                tra_ratio = torch.exp(new_tra_lp - mb_old_tra_lp)
                speed_ratio = torch.exp(new_speed_lp - mb_old_speed_lp)
                off_ratio = torch.exp(new_off_lp - mb_old_off_lp)
                
                ratio = tra_ratio * speed_ratio * off_ratio

                # 截断代理目标
                surr1 = ratio * mb_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * mb_advantages
                actor_loss = -torch.min(surr1, surr2).mean()

                # 熵奖励（鼓励探索）
                tra_entropy = tra_dist.entropy().mean()
                speed_entropy = speed_dist.entropy().mean()
                off_entropy = off_dist.entropy().mean()
                
                entropy_loss = -0.01 * (tra_entropy + speed_entropy + off_entropy)

                # 价值损失（中心化：使用所有智能体的观测）
                mb_values = self.value_net([mb_all_obs]).squeeze(-1)
                value_loss = F.mse_loss(mb_values, mb_returns)

                # 总损失
                loss = actor_loss + entropy_loss + 0.5 * value_loss

                self.actor_optim.zero_grad()
                self.value_optim.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
                torch.nn.utils.clip_grad_norm_(self.speed_actor.parameters(), 0.5)
                torch.nn.utils.clip_grad_norm_(self.off_actor.parameters(), 0.5)
                torch.nn.utils.clip_grad_norm_(self.value_net.parameters(), 0.5)
                self.actor_optim.step()
                self.value_optim.step()

                total_actor_loss += actor_loss.item()
                total_critic_loss += value_loss.item()
                n_updates += 1

        # 更新后清空缓冲区
        self.buffer.clear()

        avg_a = total_actor_loss / max(n_updates, 1)
        avg_c = total_critic_loss / max(n_updates, 1)
        return (torch.tensor(avg_a), torch.tensor(avg_a)), torch.tensor(avg_c), None, None

    def _compute_gae(self):
        """计算广义优势估计(GAE)。"""
        rewards = self.buffer.rewards
        values = self.buffer.values
        dones = self.buffer.dones
        T = len(rewards)

        advantages = np.zeros(T)
        last_gae = 0.0

        for t in reversed(range(T)):
            if t == T - 1:
                next_value = 0.0
            else:
                next_value = values[t + 1]

            delta = rewards[t] + self.gamma * next_value * (1 - dones[t]) - values[t]
            last_gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * last_gae
            advantages[t] = last_gae

        returns = advantages + np.array(values)
        return advantages, returns

    def get_state(self):
        state_dict = {
            'actor': self.actor.state_dict(),
            'speed_actor': self.speed_actor.state_dict(),
            'off_actor': self.off_actor.state_dict(),
            'value_net': self.value_net.state_dict(),
            'actor_optim': self.actor_optim.state_dict(),
            'value_optim': self.value_optim.state_dict(),
        }
        return state_dict, None

    def load_state(self, state):
        for key, value in state.get('state_dicts', state).items():
            getattr(self, key).load_state_dict(value)
