import itertools as it

import numpy as np
import torch
import torch.nn.functional as F
from memory import ReplayMemory
from models import Actor
import distributions  # Register the relaxed categorical KL function.
from torch.distributions import RelaxedOneHotCategorical
import config as cfg

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# print('Device used is %s' % DEVICE)

class Agent:
    def act(self, obs, **kwargs):
        raise NotImplementedError

    def experience(self, episode_count, obs, action, reward, new_obs, done):
        pass

    def update(self, agents):
        pass


class SpreadScriptedAgent(Agent):
    def __init__(self, index, name, env):
        self.env = env
        self.index = index
        self.name = name

    @staticmethod
    def length(a):
        return np.sqrt(np.sum(a**2))

    @staticmethod
    def acc2action(acc):
        action = np.zeros(5)
        for i, a in enumerate(acc):
            if a >= 0:
                action[1+i*2] = a
            else:
                action[2+i*2] = -a
        if abs(np.sum(action)) > 0:
            action = action / np.sum(action)
        return action

    def get_target(self, agents, landmarks):
        matchings = [list(zip(agents, p)) for p in it.permutations(landmarks)]
        dists = [sum(self.length(l - a) for a, l in m) for m in matchings]
        best_matching = matchings[np.argmin(dists)]
        return best_matching[self.index][1]

    def act(self, obs, **kwargs):
        # vel = obs[:2]
        l1 = obs[2:4]
        l2 = obs[4:6]
        l3 = obs[6:8]
        a1 = obs[8:10]
        a2 = obs[10:12]
        # target = self.get_target([l1, l2, l3], [a1, a2])
        landmarks = [l1, l2, l3]
        agents = [a1, a2]
        agents.insert(self.index, [0, 0])
        target = self.get_target(agents, landmarks)
        return self.acc2action(target)


class RandomAgent(Agent):
    def __init__(self, index, name, env):
        self.env = env
        self.index = index
        self.name = name
        self.num_actions = self.env.action_space[self.index].n

    def act(self, obs, **kwargs):
        logits = np.random.sample(self.num_actions)
        return logits / np.sum(logits)


class MADDPGAgent(Agent):
    def __init__(self, index, name, env, tra_actor, off_actor, speed_actor, critic, params, policy_name, nature_actor=None):
        self.index = index
        self.name = name
        self.env = env
        self.num_agents = env.n_agents
        try:
            self.num_adversaries = len(env.world.adversaries)
        except:
            self.num_adversaries = 0

        self.local = policy_name == 'ddpg'
        self.robust = policy_name == 'rmaddpg'
        self.perturb_action = policy_name == 'm3ddpg'
        self.rm3ddpg = policy_name == 'rm3ddpg'

        self.actor = tra_actor.to(DEVICE)
        self.actor_target = tra_actor.clone().to(DEVICE)
        self.actor_optim = torch.optim.Adam(self.actor.parameters(), lr=params.lr_actor)
        
        self.off_actor = off_actor.to(DEVICE)
        self.off_actor_target = off_actor.clone().to(DEVICE)
        self.off_actor_optim = torch.optim.Adam(self.off_actor.parameters(), lr=params.lr_actor)
        

        self.speed_actor = speed_actor.to(DEVICE)
        self.speed_actor_target = speed_actor.clone().to(DEVICE)
        self.speed_actor_optim = torch.optim.Adam(self.speed_actor.parameters(), lr=params.lr_actor)

        self.critic = critic.to(DEVICE)
        self.critic_target = critic.clone().to(DEVICE)
        self.critic_optim = torch.optim.Adam(self.critic.parameters(), lr=params.lr_critic)

        if self.robust or self.rm3ddpg:
            assert nature_actor is not None, 'RMADDPG needs to define nature actor'
            self.nature_actor = nature_actor.to(DEVICE)
            self.nature_actor_target = nature_actor.clone().to(DEVICE)
            self.nature_actor_optim = torch.optim.Adam(self.nature_actor.parameters(), lr=params.lr_nature)

        # perturb action
        self.adv_eps = params.adv_eps
        self.adv_eps_s = params.adv_eps_s

        self.memory = ReplayMemory(params.memory_size, params.max_episode_len,
                                   cfg.COMBINED_ACTION_DIM, self.actor.n_inputs)
        self.mse = torch.nn.MSELoss()

        # params
        self.batch_size = params.batch_size
        self.tau = params.tau      # for soft update of target networks
        self.gamma = params.gamma  # discount

        # agent modeling
        self.use_agent_models = params.use_agent_models
        self.agent_models = {}
        self.model_optims = {}
        self.model_lr = params.modeling_lr
        self.entropy_weight = 1e-3
        self.max_past = params.max_past
        self.modeling_train_steps = params.modeling_train_steps
        self.modeling_batch_size = params.modeling_batch_size
        self.model_class = Actor

        # action and observation noise
        self.obfuscate_others = (params.sigma_noise is not None) or (params.temp_noise is not None)
        self.sigma_noise = params.sigma_noise
        self.temp_noise = params.temp_noise

    def init_agent_models(self, agents):
        for agent in agents:
            if agent is self:
                continue
            agent_model = self.model_class.from_actor(agent.actor).to(DEVICE)
            self.agent_models[agent.index] = agent_model
            optim = torch.optim.Adam(agent_model.parameters(), lr=self.model_lr)
            self.model_optims[agent.index] = optim

    def update_params(self, target, source):
        zipped = zip(target.parameters(), source.parameters())
        for target_param, source_param in zipped:
            updated_param = target_param.data * (1.0 - self.tau) + \
                source_param.data * self.tau
            target_param.data.copy_(updated_param)

    def act(self, obs, explore=True):
        obs = torch.as_tensor(obs, dtype=torch.float32, device=DEVICE).detach()

        # 2. 三个 actor 分别生成动作（独立推理，保留 explore 开关）
        tra_action = self.actor.select_action(obs, explore=explore).detach()
        off_action = self.off_actor.select_action(obs, explore=explore).detach()
        speed_action = self.speed_actor.select_action(obs, explore=explore).detach()
        #actions = self.actor.select_action(obs, explore=explore).detach()
        # 3. 转换为 CPU 上的 numpy 数组，组合动作（按需调整组合格式）

        # 4. 组合动作（两种格式可选，根据后续环境要求选择）
        # 格式1：按列表组合（保持与你之前的 actions 格式一致）

        return tra_action.cpu().detach(), speed_action.cpu().detach(), off_action.cpu().detach()



    def experience(self, episode_count, obs, action, reward, new_obs, done):
        self.memory.add(episode_count, obs, action, reward, new_obs, float(done))

    def perturb_rate(self):
        if self.index < self.num_adversaries:
            adv_rate = [self.adv_eps_s * (i < self.num_adversaries) + self.adv_eps * (i >= self.num_adversaries)
                        for i in range(self.num_agents)]
        else:
            adv_rate = [self.adv_eps_s * (i >= self.num_adversaries) + self.adv_eps * (i < self.num_adversaries)
                        for i in range(self.num_agents)]
        return adv_rate

    @staticmethod
    def _project_combined_action(action):
        """Project a critic-side perturbed action onto the valid hybrid action set."""
        def simplex(x):
            # Euclidean projection: unlike clamp-and-normalize this preserves
            # the non-ascent first-order property of projected -Q gradients.
            ordered = x.sort(dim=-1, descending=True).values
            shifted_sum = ordered.cumsum(dim=-1) - 1.0
            rank = torch.arange(1, x.shape[-1] + 1, device=x.device, dtype=x.dtype)
            active = ordered - shifted_sum / rank > 0
            rho = active.sum(dim=-1, keepdim=True).clamp_min(1)
            threshold = shifted_sum.gather(-1, rho - 1) / rho.to(x.dtype)
            return (x - threshold).clamp_min(0.0)
        return torch.cat([simplex(action[..., :12]),
                          action[..., 12:13].clamp(0.0, 1.0),
                          simplex(action[..., 13:])], dim=-1)

    # 新增：实现三个 actor_target 的组合目标动作方法
    def get_combined_target_action(self, obs):
        """
        生成当前 agent 的三个 actor_target 组合动作（用于多智能体 critic 目标评估）
        """
        # 1. 三个 actor_target 分别生成目标动作（detach() 切断梯度，仅用于评估）
        tra_action_target = self.actor_target.select_action(obs).detach()
        off_action_target = self.off_actor_target.select_action(obs).detach()
        speed_action_target = self.speed_actor_target.select_action(obs).detach()

        # 2. 组合动作（与 act 方法格式对齐，推荐使用 torch.cat 拼接为一维张量，方便 critic 处理）
        # 注意：若 act 方法返回列表，此处也需返回列表，保持格式一致
        combined_target_action = torch.cat(
            [tra_action_target, speed_action_target, off_action_target],
            dim=-1  # 按动作维度拼接（最后一维）
        )

        return combined_target_action

    def train_actor(self, batch):
        """
        修复后逻辑：
        1. 让三个 Actor 分别输出子动作，拼接为完整的17维动作
        2. 用完整动作输入 Critic 计算 Q 值
        3. 基于 Q 值的梯度，分别更新三个 Actor 的参数
        """
        # ========== 第一步：生成完整的拼接动作 ==========
        # 1. 三个 Actor 分别输出子动作（保留梯度，用于后续反向传播）
        tra_pred = self.actor.select_action(batch.observations[self.index])  # 轨迹动作：12维
        off_pred = self.off_actor.select_action(batch.observations[self.index])  # 卸载动作：n维
        speed_pred = self.speed_actor.select_action(batch.observations[self.index])  # 速度动作：1维

        # 2. 拼接为完整的17维动作（这才是传给Critic的完整动作）
        full_pred_actions = torch.cat([tra_pred, speed_pred, off_pred], dim=-1)  # [batch_size, 13+n]

        # ========== 第二步：准备 Critic 输入 ==========
        actions = list(batch.actions)  # 原始批量动作列表（3个智能体，每个17维）
        q_obs = [batch.observations[self.index]] if self.local else batch.observations  # 观测列表

        # 替换当前智能体的动作为拼接后的完整动作
        if self.perturb_action or self.rm3ddpg:
            q_actions = [torch.clone(a) for a in actions]
            q_actions[self.index] = full_pred_actions.detach()  # 用完整动作替换
            q_actions = [a.requires_grad_() for a in q_actions]

            # Critic 输入完整动作，计算Q值
            pred_q = self.critic(q_obs, q_actions)
            pg_loss = -pred_q.mean()
            pg_loss.backward()

            # 动作扰动（原有逻辑保留）
            adv_rate = self.perturb_rate()
            perturb = [r * F.normalize(a.grad, dim=1).detach() for r, a in zip(adv_rate, q_actions)]
            perturbed_q_actions = [self._project_combined_action(perturb[i] + actions[i])
                                   if i != self.index else self._project_combined_action(full_pred_actions)
                                   for i in range(self.num_agents)]
            pred_q = self.critic(q_obs, perturbed_q_actions)
        else:
            # 核心修复：用完整拼接动作替换，而非单个Actor的输出
            actions[self.index] = full_pred_actions
            q_actions = [actions[self.index]] if self.local else actions

            # Critic 输入完整的17维动作，计算Q值
            pred_q = self.critic(q_obs, q_actions)

        # ========== 第三步：分别更新三个 Actor ==========
        # 1. 清零所有Actor的梯度（一次性清零，避免多次操作）
        self.actor_optim.zero_grad()  # 轨迹Actor优化器
        self.off_actor_optim.zero_grad()  # 卸载Actor优化器
        self.speed_actor_optim.zero_grad()  # 速度Actor优化器

        # 2. 计算「共享的总损失」（三个Actor共用同一个策略损失，仅正则项各自独立）
        # 核心策略损失：基于完整动作的Q值（所有Actor共享这个核心损失）
        policy_loss = -pred_q.mean()

        # 各Actor的L2正则项（防止过拟合，各自计算但汇总到总损失）
        #tra_reg = 1e-3 * torch.mean(self.actor(batch.observations[self.index]) ** 2)
        #off_reg = 1e-3 * torch.mean(self.off_actor(batch.observations[self.index]) ** 2)
        #speed_reg = 1e-3 * torch.mean(self.speed_actor(batch.observations[self.index])[0] ** 2)

        # 总损失 = 共享策略损失 + 三个Actor的正则项（梯度会自动分配给对应Actor）
        total_loss = policy_loss #+ tra_reg  + speed_reg

        # 3. 单次反向传播（梯度会同时流向三个Actor，无需多次backward）
        # 仅在有扰动逻辑时保留计算图，否则直接释放
        total_loss.backward()

        # 4. 梯度裁剪（分别裁剪各Actor的梯度，避免梯度爆炸）
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
        torch.nn.utils.clip_grad_norm_(self.off_actor.parameters(), 0.5)
        torch.nn.utils.clip_grad_norm_(self.speed_actor.parameters(), 0.5)

        # 5. 更新所有Actor的参数（一次性更新）
        self.actor_optim.step()
        self.off_actor_optim.step()
        self.speed_actor_optim.step()

        # 6. 拆分损失用于日志/返回（仅为了监控，实际训练只用total_loss）
        tra_loss = policy_loss
        off_loss = policy_loss
        speed_loss = policy_loss

        # ========== 第四步：Nature Actor 训练（原有逻辑保留） ==========

        if self.robust or self.rm3ddpg:
            mse_weight = 1.0
            pred_rewards = self.nature_actor(batch.observations, batch.actions)
            perturbed_rewards = batch.rewards[self.index]
            nature_loss = pred_rewards.mean() + mse_weight * self.mse(pred_rewards, perturbed_rewards)

            self.nature_actor_optim.zero_grad()
            nature_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.nature_actor.parameters(), 0.5)
            self.nature_actor_optim.step()
            return (tra_loss, speed_loss, off_loss, nature_loss) 
        else:
            return (tra_loss, speed_loss, off_loss)

    def train_critic(self, batch, agents):
        """Train critic with TD-target."""
        ### forward pass ###
        # (a_1', ..., a_n') = (mu'_1(o_1'), ..., mu'_n(o_n'))
        self_obs = batch.next_observations[self.index]

        #self_action = self.actor_target.select_action(self_obs).detach()

        self_action_tra = self.actor_target.select_action(self_obs).detach()
        self_action_off = self.off_actor_target.select_action(self_obs).detach()
        self_action_speed = self.speed_actor_target.select_action(self_obs).detach()

        self_action = torch.cat([self_action_tra, self_action_speed, self_action_off], dim=1)

        if self.local:
            pred_next_actions = [self_action]
        elif self.use_agent_models:
            pred_next_actions = [m.select_action(batch.next_observations[idx]).detach()
                                 for idx, m in self.agent_models.items()]
            pred_next_actions.insert(self.index, self_action)
        else:
            pred_next_actions = [a.get_combined_target_action(o).detach()
                                 for o, a in zip(batch.next_observations, agents)]

        q_next_obs = [batch.next_observations[self.index]] if self.local else batch.next_observations

        if self.perturb_action or self.rm3ddpg:

            # will use to compute dQ'/da'
            pred_next_actions = [a.requires_grad_() for a in pred_next_actions]
            q_next = self.critic_target(q_next_obs, pred_next_actions)
            pg_loss = -q_next.mean()
            pg_loss.backward()

            adv_rate = self.perturb_rate()
            perturb = [r * F.normalize(a.grad, dim=1).detach() for r, a in zip(adv_rate, pred_next_actions)]
            perturbed_pred_next_actions = [self._project_combined_action(perturb[i] + pred_next_actions[i].detach())
                                           if i != self.index else self._project_combined_action(pred_next_actions[i].detach())
                                           for i in range(self.num_agents)]
            q_next = self.critic_target(q_next_obs, perturbed_pred_next_actions)
        else:
            q_next = self.critic_target(q_next_obs, pred_next_actions)

        reward = batch.rewards[self.index]
        done = batch.dones[self.index]

        # y = r + (1-done) * gamma * Q'(o_1, ..., o_n, a_1', ..., a_n')
        if self.robust or self.rm3ddpg:
            reward = self.nature_actor_target(batch.observations, batch.actions)
        q_target = reward + (1.0 - done) * self.gamma * q_next

        ### backward pass ###
        # loss(params) = mse(y, Q(o_1, ..., o_n, a_1, ..., a_n))
        q_obs = [batch.observations[self.index]] if self.local else batch.observations
        q_actions = [batch.actions[self.index]] if self.local else batch.actions
        loss = self.mse(self.critic(q_obs, q_actions), q_target.detach())

        self.critic_optim.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
        self.critic_optim.step()
        return loss

    def train_models(self, batch, agents):

        train_model_losses = []
        for idx, model in self.agent_models.items():
            obs = batch.observations[idx]
            actions = batch.actions[idx]
            distributions = model.prob_dists(obs)
            split_actions = torch.split(actions, agents[idx].actor.action_split, dim=-1)
            self.model_optims[idx].zero_grad()
            losses = torch.zeros(len(distributions), device=DEVICE)
            for i, (actions, dist) in enumerate(zip(split_actions, distributions)):
                entropy = dist.base_dist._categorical.entropy()
                loss = (dist.log_prob(actions).mean() + self.entropy_weight * entropy).mean()
                losses[i] = loss
            loss = -torch.mean(losses)
            loss.backward()
            self.model_optims[idx].step()
            train_model_losses.append(loss.item())
        return train_model_losses

    def compare_models(self, agents, batch):
        kls = []
        for idx, model in self.agent_models.items():
            kls.append([])
            obs = batch.observations[idx]
            modelled_distributions = model.prob_dists(obs)
            agent_distributions = agents[idx].actor.prob_dists(obs)
            for model_dist, agent_dist in zip(modelled_distributions, agent_distributions):
                kl_div = torch.distributions.kl.kl_divergence(agent_dist, model_dist).data
                kls[-1].append(kl_div.mean())
        return zip(self.agent_models.keys(), kls)

    def add_noise_(self, batch):
        for i in range(len(batch.actions)):
            if i == self.index:
                continue
            # get observations and actions for agent i
            obs = batch.observations[i]
            actions = batch.actions[i]
            # create noise tensors, same shape and on same device
            if self.sigma_noise is not None:
                obs = obs + torch.randn_like(obs) * self.sigma_noise
            if self.temp_noise is not None:
                temp = torch.tensor(self.temp_noise, dtype=torch.float, device=actions.device)
                # avoid zero probs which lead to nan samples
                probs = actions + 1e-45
                actions = RelaxedOneHotCategorical(temp, probs=probs).sample()
            # add noise
            batch.observations[i] = obs
            batch.actions[i] = actions

    def update(self, agents):
        # collect transition memories form all agents
        memories = [a.memory for a in agents]

        # train model networks
        if self.use_agent_models:
            model_losses = []
            for _ in range(self.modeling_train_steps):
                batch = self.memory.sample_transitions_from(memories,
                                                            self.modeling_batch_size,
                                                            max_past=self.max_past)
                if self.obfuscate_others:
                    self.add_noise_(batch)
                model_losses.append(self.train_models(batch, agents))
            model_loss = np.mean(model_losses)
            model_kls = self.compare_models(agents, batch)
        else:
            model_loss = None
            model_kls = None

        # sample minibatch
        batch = self.memory.sample_transitions_from(memories, self.batch_size)
        if self.obfuscate_others:
            self.add_noise_(batch)
        # train actor and critic network
        critic_loss = self.train_critic(batch, agents)
        actor_loss = self.train_actor(batch)

        # update target network params
        self.update_params(self.actor_target, self.actor)
        # 更新 off_actor_target
        self.update_params(self.off_actor_target, self.off_actor)
        # 更新 speed_actor_target
        self.update_params(self.speed_actor_target, self.speed_actor)
        self.update_params(self.critic_target, self.critic)
        if self.robust or self.rm3ddpg:
            self.update_params(self.nature_actor_target, self.nature_actor)

        return actor_loss, critic_loss, model_loss, model_kls

    def get_state(self):
        if self.agent_models:
            models = {i: m.state_dict() for i, m in self.agent_models.items()}
            optims = {i: o.state_dict() for i, o in self.model_optims.items()}
            model_pair = (models, optims)
        else:
            model_pair = None

        # 扩展：包含三个 actor 的所有状态
        state_dict = {
            'actor': self.actor.state_dict(),
            'actor_target': self.actor_target.state_dict(),
            'actor_optim': self.actor_optim.state_dict(),
            'speed_actor': self.speed_actor.state_dict(),
            'speed_actor_target': self.speed_actor_target.state_dict(),
            'speed_actor_optim': self.speed_actor_optim.state_dict(),
            'off_actor': self.off_actor.state_dict(),
            'off_actor_target': self.off_actor_target.state_dict(),
            'off_actor_optim': self.off_actor_optim.state_dict(),
            'critic': self.critic.state_dict(),
            'critic_target': self.critic_target.state_dict(),
            'critic_optim': self.critic_optim.state_dict(),
        }

        # 补充 nature_actor 状态（若有）
        if self.robust or self.rm3ddpg:
            state_dict.update({
                'nature_actor': self.nature_actor.state_dict(),
                'nature_actor_target': self.nature_actor_target.state_dict(),
                'nature_actor_optim': self.nature_actor_optim.state_dict(),
            })
        return state_dict, model_pair  # TODO: also nature actor if available

    def load_state(self, state):
        for key, value in state.get('state_dicts', state).items():
            if key != 'models':
                getattr(self, key).load_state_dict(value)
        if state.get('models') is not None:
            models, optims = state['models']
            for i, m in models.items():
                self.agent_models[i].load_state_dict(m)
            for i, o in optims.items():
                self.model_optims[i].load_state_dict(o)
