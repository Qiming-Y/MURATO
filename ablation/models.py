import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import RelaxedOneHotCategorical, Normal, Beta

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Clonable:
    def clone(self, requires_grad=False):
        clone = copy.deepcopy(self)
        for param in clone.parameters():
            param.requires_grad = requires_grad
        return clone


class Actor(nn.Module, Clonable):
    @classmethod
    def from_actor(cls, actor):
        return cls(actor.n_inputs, actor.action_split, actor.n_hidden)

    def __init__(self, n_inputs, action_split, n_hidden):
        super().__init__()
        self.action_split = tuple(action_split)
        self.n_inputs = n_inputs
        self.n_hidden = n_hidden
        self.n_outputs = int(sum(action_split))
        self.lin_1 = nn.Linear(n_inputs, n_hidden)
        self.lin_2 = nn.Linear(n_hidden, n_hidden)
        self.lin_3 = nn.Linear(n_hidden, self.n_outputs)

    def forward(self, x):
        x = F.relu(self.lin_1(x))
        x = F.relu(self.lin_2(x))
        logits = self.lin_3(x)
        return logits

    def prob_dists(self, obs, temperature=1.0):
        logits = self.forward(obs)
        split_logits = torch.split(logits, self.action_split, dim=-1)
        temperature = torch.tensor(temperature).to(DEVICE)
        return [RelaxedOneHotCategorical(temperature, logits=l) for l in split_logits]

    def select_action(self, obs, explore=False, temp=1.0):
        distributions = self.prob_dists(obs, temp)
        if explore:
            actions = [d.rsample() for d in distributions]
        else:
            actions = [d.probs for d in distributions]
        return torch.cat(actions, dim=-1)

class ContinuousActor(nn.Module, Clonable):
    @classmethod
    def from_speed_actor(cls, speed_actor):
        return cls(speed_actor.n_inputs, speed_actor.n_hidden, speed_actor.action_dim)

    def __init__(self, n_inputs, n_hidden, action_dim=1):
        super().__init__()
        self.n_inputs = n_inputs
        self.n_hidden = n_hidden
        self.action_dim = action_dim  # 连续动作维度，默认1维（对应单个速度值）

        # 连续动作网络层（与原有Actor保持一致的隐藏层结构，保证训练稳定性）
        self.lin_1 = nn.Linear(n_inputs, n_hidden)
        self.lin_2 = nn.Linear(n_hidden, n_hidden)

        # 正态分布参数输出层：输出均值（mean）和对数标准差（log_std，保证标准差非负）
        self.mean_layer = nn.Linear(n_hidden, self.action_dim)
        self.log_std_layer = nn.Linear(n_hidden, self.action_dim)

        # 对数标准差约束（避免标准差过大/过小，提升训练稳定性）
        self.min_log_std = -10.0
        self.max_log_std = 2.0

    def forward(self, x):
        """前向传播，输出连续动作的正态分布参数（mean, log_std）"""
        x = F.relu(self.lin_1(x))
        x = F.relu(self.lin_2(x))

        # 输出动作均值（后续将映射到[0,1]区间，再适配环境速度范围）
        mean = torch.sigmoid(self.mean_layer(x))  # sigmoid约束均值在[0,1]
        # 输出对数标准差并约束在[min_log_std, max_log_std]
        log_std = self.log_std_layer(x)
        log_std = torch.clamp(log_std, self.min_log_std, self.max_log_std)

        return mean, log_std

    def prob_dist(self, obs):
        """获取连续动作的正态分布（Normal Distribution）"""
        mean, log_std = self.forward(obs)
        std = torch.exp(log_std)  # 对数标准差转换为标准差（非负）
        return Normal(mean, std)

    def bounded_prob_dist(self, obs):
        mean, log_std = self.forward(obs)
        concentration = F.softplus(log_std) + 2.0
        return Beta(mean.clamp(1e-4, 1 - 1e-4) * concentration,
                    (1.0 - mean.clamp(1e-4, 1 - 1e-4)) * concentration)

    def select_action(self, obs, explore=False):
        """
        选择连续动作
        :param obs: 观测值
        :param explore: 是否探索（True=带噪声的随机动作，False=确定性动作）
        :return: 连续动作值（维度：[batch_size, action_dim]，值范围[0,1]）
        """
        dist = self.prob_dist(obs)
        if explore:
            # 探索模式：从正态分布中重参数化采样（保证可导）
            action = dist.rsample()
        else:
            # 评估模式：直接使用分布均值（确定性动作，无噪声）
            action = dist.mean

        # 裁剪动作值到[0,1]区间（避免采样噪声导致超出范围）
        action = torch.clamp(action, 0.0, 1.0)
        return action


class Critic(nn.Module, Clonable):
    def __init__(self, n_inputs, n_hidden):
        super().__init__()
        self.n_inputs = n_inputs
        self.lin_1 = nn.Linear(n_inputs, n_hidden)
        self.lin_2 = nn.Linear(n_hidden, n_hidden)
        self.lin_3 = nn.Linear(n_hidden, 1)

    def forward(self, observations, actions):

        x = torch.cat([*observations, *actions], dim=-1)
        x = F.relu(self.lin_1(x))
        x = F.relu(self.lin_2(x))
        return self.lin_3(x)


class NatureActor(nn.Module, Clonable):
    """ Similar to Q function, input obs and actions, output scalar """

    def __init__(self, n_inputs, n_hidden):
        super().__init__()
        self.n_inputs = n_inputs
        self.lin_1 = nn.Linear(n_inputs, n_hidden)
        self.lin_2 = nn.Linear(n_hidden, n_hidden)
        self.lin_3 = nn.Linear(n_hidden, 1)

    def forward(self, observations, actions):
        x = torch.cat([*observations, *actions], dim=-1)
        x = F.relu(self.lin_1(x))
        x = F.relu(self.lin_2(x))
        return self.lin_3(x)
