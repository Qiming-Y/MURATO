"""
UAV-MEC 多智能体强化学习 - 主训练脚本
用法: python train.py --policy-name ALGORITHM
  algorithm: maddpg (默认), m3ddpg, rmaddpg, rm3ddpg, mappo
"""
import sys
import argparse
import os
import logging
import random
import json
import subprocess
import platform
import hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import warnings
from types import SimpleNamespace

warnings.filterwarnings('ignore')


from agents import MADDPGAgent
from models import Actor, ContinuousActor, Critic, NatureActor
from mappo_agent import MAPPOAgent, PPOActor, PPOSpeedActor, CentralizedValueNet
from UAVMECEnv import UAVMECEnv
from env_factory import make_env
from dataclasses import asdict
import config as cfg

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# 探索策略
def get_explore(episode):
    if episode < cfg.EXPLORE_WARMUP:
        return True
    elif episode < cfg.EXPLORE_DECAY_END:
        prob = 1.0 - 0.9 * (episode - cfg.EXPLORE_WARMUP) / (cfg.EXPLORE_DECAY_END - cfg.EXPLORE_WARMUP)
        return np.random.random() < prob
    else:
        return np.random.random() < cfg.EXPLORE_MIN


# 构建训练参数
def make_params():
    params = SimpleNamespace()
    params.lr_actor = cfg.LR_ACTOR
    params.lr_critic = cfg.LR_CRITIC
    params.lr_nature = 1e-3
    params.batch_size = cfg.BATCH_SIZE
    params.gamma = cfg.GAMMA
    params.tau = cfg.TAU
    params.memory_size = cfg.MEMORY_SIZE
    params.max_episode_len = cfg.MAX_STEPS
    params.adv_eps = 1e-3
    params.adv_eps_s = 1e-5
    params.use_agent_models = False
    params.max_past = 5000
    params.modeling_train_steps = 20
    params.modeling_batch_size = 64
    params.modeling_lr = 1e-4
    params.sigma_noise = None
    params.temp_noise = None
    return params


# 根据算法名称创建智能体
def create_agents(env, params, policy_name='maddpg'):
    """根据算法名称创建智能体列表。"""
    agents = []
    critic_input_dim = cfg.N_AGENTS * (cfg.OBS_DIM + cfg.COMBINED_ACTION_DIM)  # 99

    if policy_name == 'maddpg' or policy_name == 'rmaddpg' or policy_name == 'rm3ddpg' or policy_name == 'm3ddpg':
        for i in range(cfg.N_AGENTS):
            tra_actor = Actor(cfg.OBS_DIM, [cfg.TRA_ACTION_DIM], cfg.N_HIDDEN)
            speed_actor = ContinuousActor(cfg.OBS_DIM, cfg.N_HIDDEN, action_dim=cfg.SPEED_ACTION_DIM)
            off_actor = Actor(cfg.OBS_DIM, [cfg.OFFLOAD_ACTION_DIM], cfg.N_HIDDEN)

            if policy_name == 'rmaddpg' or policy_name == 'rm3ddpg':
                n_nature_actor_inputs = cfg.N_AGENTS * (cfg.OBS_DIM + cfg.COMBINED_ACTION_DIM)
                nature_actor = NatureActor(n_nature_actor_inputs, cfg.N_HIDDEN)
            else:
                nature_actor = None

            critic = Critic(critic_input_dim, cfg.N_HIDDEN)
            agent = MADDPGAgent(
                index=i, name=f'agent_{i}', env=env,
                tra_actor=tra_actor, off_actor=off_actor, speed_actor=speed_actor,
                critic=critic, params=params, policy_name=policy_name,
                nature_actor=nature_actor,
            )
            agents.append(agent)

    elif policy_name == 'mappo':
        value_input_dim = cfg.N_AGENTS * cfg.OBS_DIM  # 60
        for i in range(cfg.N_AGENTS):
            tra_actor = PPOActor(cfg.OBS_DIM, cfg.TRA_ACTION_DIM, cfg.N_HIDDEN)
            speed_actor = PPOSpeedActor(cfg.OBS_DIM, cfg.N_HIDDEN, action_dim=cfg.SPEED_ACTION_DIM)
            off_actor = PPOActor(cfg.OBS_DIM, cfg.OFFLOAD_ACTION_DIM, cfg.N_HIDDEN)
            value_net = CentralizedValueNet(value_input_dim, cfg.N_HIDDEN)
            agent = MAPPOAgent(
                index=i, name=f'agent_{i}', env=env,
                tra_actor=tra_actor, speed_actor=speed_actor, off_actor=off_actor,
                value_net=value_net, params=params,
            )
            agents.append(agent)

    else:
        raise ValueError(f'Unknown algorithm: {policy_name}')

    return agents


# 配置日志
def setup_logger(logs_dir, name='train'):
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()

    fh = logging.FileHandler(os.path.join(logs_dir, f'{name}.log'))
    fh.setLevel(logging.INFO)
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)

    fmt = logging.Formatter('%(asctime)s | %(message)s', datefmt='%H:%M:%S')
    fh.setFormatter(fmt)
    ch.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


# 数据平滑
def smooth(data, window=50):
    if len(data) < window:
        return data
    return np.convolve(data, np.ones(window) / window, mode='valid')


def _save_single_plot(plots_dir, prefix, filename, plot_fn):
    """保存单张图表。"""
    fig, ax = plt.subplots(figsize=(8, 5))
    plot_fn(ax)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(plots_dir, f'{prefix}{filename}')
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def save_plots(metrics, plots_dir, prefix=''):
    """将各指标保存为独立的PNG图表。"""
    paths = []

    # 回合奖励
    def plot_reward(ax):
        r = metrics['episode_rewards']
        ax.plot(r, alpha=0.3, color='#1f77b4', linewidth=0.5)
        if len(r) > 50:
            ax.plot(range(49, len(r)), smooth(r), color='#1f77b4', linewidth=2)
        ax.set_xlabel('Episode')
        ax.set_ylabel('Mean Reward')
        ax.set_title('Episode Reward')
    paths.append(_save_single_plot(plots_dir, prefix, 'reward.png', plot_reward))

    # 任务完成率
    def plot_completion(ax):
        c = metrics['completion_rates']
        ax.plot(c, alpha=0.3, color='#2ca02c', linewidth=0.5)
        if len(c) > 50:
            ax.plot(range(49, len(c)), smooth(c), color='#2ca02c', linewidth=2)
        ax.set_xlabel('Episode')
        ax.set_ylabel('Completion Rate')
        ax.set_title('Task Completion Rate')
    paths.append(_save_single_plot(plots_dir, prefix, 'completion_rate.png', plot_completion))

    # 任务卸载（转发 + 高优先级）
    def plot_offloading(ax):
        fw = metrics['forward_counts']
        hp = metrics['high_prio_offloaded']
        if len(fw) > 50:
            ax.plot(range(49, len(fw)), smooth(fw), color='#9467bd', linewidth=2, label='Forwarded')
            ax.plot(range(49, len(hp)), smooth(hp), color='#e377c2', linewidth=2, label='High-Prio')
        else:
            ax.plot(fw, color='#9467bd', label='Forwarded')
            ax.plot(hp, color='#e377c2', label='High-Prio')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Count')
        ax.set_title('Task Offloading')
        ax.legend()
    paths.append(_save_single_plot(plots_dir, prefix, 'offloading.png', plot_offloading))

    # 高优先级完成率
    def plot_hp_completion(ax):
        hp = metrics['hp_completion']
        ax.plot(hp, alpha=0.3, color='#d62728', linewidth=0.5)
        if len(hp) > 50:
            ax.plot(range(49, len(hp)), smooth(hp), color='#d62728', linewidth=2)
        ax.set_xlabel('Episode')
        ax.set_ylabel('HP Completion Rate')
        ax.set_title('High Priority Task Completion Rate')
    paths.append(_save_single_plot(plots_dir, prefix, 'hp_completion.png', plot_hp_completion))

    # 平均延迟
    def plot_avg_delay(ax):
        d = metrics['avg_delay']
        ax.plot(d, alpha=0.3, color='#ff7f0e', linewidth=0.5)
        if len(d) > 50:
            ax.plot(range(49, len(d)), smooth(d), color='#ff7f0e', linewidth=2)
        ax.set_xlabel('Episode')
        ax.set_ylabel('Avg Delay (steps)')
        ax.set_title('Average Task Delay')
    paths.append(_save_single_plot(plots_dir, prefix, 'avg_delay.png', plot_avg_delay))

    # 平均能耗
    def plot_avg_energy(ax):
        e = metrics['avg_energy']
        ax.plot(e, alpha=0.3, color='#17becf', linewidth=0.5)
        if len(e) > 50:
            ax.plot(range(49, len(e)), smooth(e), color='#17becf', linewidth=2)
        ax.set_xlabel('Episode')
        ax.set_ylabel('Avg Energy Consumed')
        ax.set_title('Average Energy Consumption')
    paths.append(_save_single_plot(plots_dir, prefix, 'avg_energy.png', plot_avg_energy))

    # 负载均衡
    def plot_load_balance(ax):
        lb = metrics['load_balance']
        ax.plot(lb, alpha=0.3, color='#bcbd22', linewidth=0.5)
        if len(lb) > 50:
            ax.plot(range(49, len(lb)), smooth(lb), color='#bcbd22', linewidth=2)
        ax.set_xlabel('Episode')
        ax.set_ylabel('Load Balance (Jain Index)')
        ax.set_title('UAV Load Balance')
    paths.append(_save_single_plot(plots_dir, prefix, 'load_balance.png', plot_load_balance))

    return paths


# 训练主循环
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def train(policy_name='maddpg', max_episodes=None, noise_std=0.0, seed=0, env_seed=None):
    if max_episodes is None:
        max_episodes = cfg.MAX_EPISODES

    if max_episodes <= 0 or cfg.MAX_STEPS <= 0:
        raise ValueError('episodes and steps must be positive')
    seed_everything(seed)
    env_seed = seed if env_seed is None else env_seed
    is_mappo = (policy_name == 'mappo')

    dirs = cfg.create_run_dir(policy_name)
    logger = setup_logger(dirs['logs_dir'], name=policy_name)
    logger.info(f'Device: {DEVICE}')
    logger.info(f'Algorithm: {policy_name}')
    logger.info(f'Episodes: {max_episodes}, Steps: {cfg.MAX_STEPS}')
    logger.info(f'Run dir: {dirs["run_dir"]}')
    logger.info(f'Noise std: {noise_std}')

    env = make_env(cfg.N_AGENTS,cfg.N_USERS,cfg.MAX_STEPS,noise_std,env_seed,cfg.ENV_MODEL,cfg.PHYSICAL_CONFIG,cfg.FIXED_TARGETS,cfg.DISABLE_FORWARDING)
    params = make_params()
    agents = create_agents(env, params, policy_name)

    metrics = {
        'episode_rewards': [],
        'completion_rates': [],
        'actor_losses': [],
        'critic_losses': [],
        'forward_counts': [],
        'episode_lengths': [],
        'high_prio_offloaded': [],
        'hp_completion': [],
        'avg_delay': [],
        'avg_energy': [],
        'load_balance': [],
    }

    try:
        revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=cfg.PROJECT_ROOT, text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=cfg.PROJECT_ROOT, text=True))
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = os.environ.get('MURATO_SOURCE_COMMIT', 'unknown'), None
    source_hash = hashlib.sha256()
    for source in sorted(Path(cfg.PROJECT_ROOT).rglob('*.py')):
        source_hash.update(source.relative_to(cfg.PROJECT_ROOT).as_posix().encode())
        source_hash.update(source.read_bytes())
    metadata = {'source_sha256': source_hash.hexdigest(), 'schema': 't05-v1', 'policy': policy_name, 'seed': seed, 'env_seed': env_seed,
                'episodes': max_episodes, 'noise_std': noise_std, 'git_commit': revision,
                'git_dirty': dirty, 'python': platform.python_version(), 'torch': torch.__version__,
                'device': str(DEVICE), 'config': {k: v for k, v in vars(cfg).items() if k.isupper()}}
    metadata['environment_model'] = cfg.ENV_MODEL
    metadata['physical_config'] = asdict(env.physical) if hasattr(env,'physical') else None
    with open(os.path.join(dirs['run_dir'], 'run_config.json'), 'w', encoding='utf-8') as stream:
        json.dump(metadata, stream, indent=2)

    service_keys = ('arrived_work','completed_work','backlog_work','overdue_backlog_work','late_completed_work',
                    'deadline_violation_fraction','throughput_units_per_second','uav_energy_flight_j',
                    'uav_energy_comm_j','uav_energy_compute_j','user_tx_energy_j','system_energy_j','avg_waiting_seconds','avg_upload_seconds',
                    'avg_relay_seconds','avg_compute_seconds','matured_work','deadline_violation_fraction_matured')
    if hasattr(env,'physical'):
        for key in service_keys:metrics[key]=[]
    total_steps = 0
    best_completion = 0.0

    for episode in range(max_episodes):
        obs = env.reset()
        episode_reward = np.zeros(cfg.N_AGENTS)
        explore = True if policy_name == 'mappo' else get_explore(episode)
        episode_forwarded = 0.0
        episode_hp_processed = 0.0
        actor_losses_ep = [[] for _ in range(cfg.N_AGENTS)]
        critic_losses_ep = [[] for _ in range(cfg.N_AGENTS)]

        for step in range(cfg.MAX_STEPS):
            total_steps += 1

            stored_actions = []
            exec_actions = []
            for j in range(cfg.N_AGENTS):
                tra, spd, off = agents[j].act(
                    torch.tensor(obs[j], dtype=torch.float32), explore=explore)
                stored_actions.append(torch.cat([tra, spd, off], dim=-1))
                exec_actions.append([torch.argmax(tra).item(), spd.item(), torch.argmax(off).item()])

            next_obs, rewards, done, info = env.step(exec_actions)
            episode_reward += rewards
            episode_forwarded += info['forward_count']
            episode_hp_processed += info['high_prio_offloaded']

            # 存储经验
            for j in range(cfg.N_AGENTS):
                action_np = stored_actions[j].detach().cpu().numpy()

                if is_mappo:
                    # MAPPO: 存储完整转移及对数概率
                    agents[j].store_transition(
                        obs[j], action_np, float(rewards[j]), float(done), obs)
                else:
                    # 离策略: 存入经验回放池
                    agents[j].experience(
                        episode, obs[j], action_np,
                        float(rewards[j]), next_obs[j], float(done))

            # 离策略更新 (MADDPG, M3DDPG, RMADDPG, HA-RM3DDPG)
            if not is_mappo:
                if len(agents[0].memory) >= max(cfg.MIN_MEMORY_SIZE, cfg.BATCH_SIZE) and total_steps % cfg.UPDATE_FREQUENCY == 0:
                    for j in range(cfg.N_AGENTS):
                        result = agents[j].update(agents)
                        actor_loss, critic_loss, _, _ = result
                        if isinstance(actor_loss, tuple):
                            al = np.mean([l.item() if hasattr(l, 'item') else float(l) for l in actor_loss])
                        elif hasattr(actor_loss, 'item'):
                            al = actor_loss.item()
                        else:
                            al = 0.0
                        cl = critic_loss.item() if hasattr(critic_loss, 'item') else float(critic_loss)
                        actor_losses_ep[j].append(al)
                        critic_losses_ep[j].append(cl)

            obs = next_obs
            if done:
                break

        # MAPPO: 回合结束后在策略更新
        if is_mappo:
            for j in range(cfg.N_AGENTS):
                result = agents[j].update(agents)
                actor_loss, critic_loss, _, _ = result
                al = actor_loss[0].item() if hasattr(actor_loss[0], 'item') else float(actor_loss[0])
                cl = critic_loss.item() if hasattr(critic_loss, 'item') else float(critic_loss)
                actor_losses_ep[j].append(al)
                critic_losses_ep[j].append(cl)

        # 记录指标
        mean_reward = np.mean(episode_reward)
        completion = info.get('global_completion_rate', 0.0)
        metrics['episode_rewards'].append(mean_reward)
        metrics['completion_rates'].append(completion)
        metrics['forward_counts'].append(episode_forwarded)
        metrics['episode_lengths'].append(step + 1)
        metrics['high_prio_offloaded'].append(episode_hp_processed)
        metrics['hp_completion'].append(info.get('hp_completion', 0.0))
        metrics['avg_delay'].append(info.get('avg_delay', 0.0))
        metrics['avg_energy'].append(info.get('avg_energy', 0.0))
        metrics['load_balance'].append(info.get('load_balance', 1.0))
        for key in service_keys:
            if key in info:metrics[key].append(info[key])
        metrics['actor_losses'].append([np.mean(al) if al else 0.0 for al in actor_losses_ep])
        metrics['critic_losses'].append([np.mean(cl) if cl else 0.0 for cl in critic_losses_ep])

        if completion > best_completion:
            best_completion = completion

        if (episode + 1) % cfg.LOG_EVERY == 0:
            recent_r = np.mean(metrics['episode_rewards'][-cfg.LOG_EVERY:])
            recent_c = np.mean(metrics['completion_rates'][-cfg.LOG_EVERY:])
            logger.info(f'Ep {episode+1}/{max_episodes} | R: {recent_r:.2f} | '
                        f'C: {recent_c:.3f} | Steps: {step+1} | Explore: {explore}')

        if (episode + 1) % cfg.SAVE_EVERY == 0:
            for j, agent in enumerate(agents):
                state_dict, _ = agent.get_state()
                torch.save(state_dict, os.path.join(dirs['models_dir'], f'agent_{j}_ep{episode+1}.pt'))
            logger.info(f'  Model saved at episode {episode+1}')

    # 最终保存
    for j, agent in enumerate(agents):
        state_dict, _ = agent.get_state()
        torch.save(state_dict, os.path.join(dirs['models_dir'], f'agent_{j}_final.pt'))

    np.save(os.path.join(dirs['logs_dir'], 'metrics.npy'), metrics)
    plot_paths = save_plots(metrics, dirs['plots_dir'])
    logger.info(f'Training complete. Best completion: {best_completion:.3f}')
    logger.info(f'Plots saved to: {dirs["plots_dir"]}')
    for p in plot_paths:
        logger.info(f'  - {os.path.basename(p)}')

    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()
    return agents, metrics, dirs


if __name__ == '__main__':
    #algo = sys.argv[1] if len(sys.argv) > 1 else 'maddpg'

    parser = argparse.ArgumentParser(description='Run UAV MEC Comparison with Uncertainty')
    parser.add_argument('--noise-std', type=float, default=0.0, help='{0.0, 1.0, 2.0, 3.0, ...}, uncertainty level')
    parser.add_argument('--policy-name', type=str, default='maddpg', help='policy name')

    parser.add_argument('--env-model',choices=['physical-v1','legacy-t04'],default=cfg.ENV_MODEL)
    parser.add_argument('--physical-config',type=str,default=None,help='JSON file overriding PhysicalConfig')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--env-seed', type=int, default=None)
    parser.add_argument('--episodes', type=int, default=cfg.MAX_EPISODES)
    parser.add_argument('--steps', type=int, default=cfg.MAX_STEPS)
    parser.add_argument('--output-dir', type=str, default=None)
    args = parser.parse_args()
    cfg.MAX_STEPS = args.steps
    cfg.ENV_MODEL = args.env_model
    if args.physical_config:
        with open(args.physical_config,encoding='utf-8') as stream:cfg.PHYSICAL_CONFIG=json.load(stream)
    if args.output_dir:
        cfg.OUTPUTS_DIR = os.path.abspath(args.output_dir)
    
    train(policy_name=args.policy_name, noise_std=args.noise_std, max_episodes=args.episodes, seed=args.seed, env_seed=args.env_seed)
