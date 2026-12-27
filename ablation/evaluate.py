"""Evaluate frozen T05-format agents; no learning or exploration."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import config as cfg
from train import create_agents, make_params, seed_everything, DEVICE
from UAVMECEnv import UAVMECEnv
from env_factory import make_env

def evaluate(run_dir, episodes=10, env_seed=10000):
    if episodes <= 0:
        raise ValueError('episodes must be positive')
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / 'run_config.json').read_text())
    if meta['schema'] != 't05-v1':
        raise ValueError('unsupported checkpoint schema')
    for key, value in meta['config'].items():
        if key not in ('PROJECT_ROOT', 'OUTPUTS_DIR'):
            setattr(cfg, key, value)
    seed_everything(0)
    env = make_env(cfg.N_AGENTS,cfg.N_USERS,cfg.MAX_STEPS,meta['noise_std'],env_seed,meta['environment_model'],meta['physical_config'],meta['config'].get('FIXED_TARGETS',False),meta['config'].get('DISABLE_FORWARDING',False))
    agents = create_agents(env, make_params(), meta['policy'])
    for j, agent in enumerate(agents):
        agent.load_state(torch.load(run_dir / 'models' / f'agent_{j}_final.pt', map_location=DEVICE, weights_only=True))
        for value in vars(agent).values():
            if isinstance(value, torch.nn.Module):
                value.eval()
    results = []
    with torch.no_grad():
        for episode in range(episodes):
            obs = env.reset()
            reward = 0.0
            for step in range(cfg.MAX_STEPS):
                actions = []
                for i, agent in enumerate(agents):
                    tra, speed, off = agent.act(obs[i], explore=False)
                    actions.append([int(tra.argmax()), float(speed.item()), int(off.argmax())])
                obs, rewards, done, info = env.step(actions)
                reward += float(np.mean(rewards))
                if done:
                    break
            results.append({k: float(info[k]) for k in ('global_completion_rate','hp_completion','avg_delay','avg_energy','load_balance',
                           'arrived_work','completed_work','backlog_work','overdue_backlog_work','late_completed_work',
                           'deadline_violation_fraction','throughput_units_per_second','uav_energy_flight_j','uav_energy_comm_j',
                           'uav_energy_compute_j','user_tx_energy_j','system_energy_j','avg_waiting_seconds','avg_upload_seconds',
                    'avg_relay_seconds','avg_compute_seconds','matured_work','deadline_violation_fraction_matured') if k in info}
                           | {'episode_return': reward, 'steps': step + 1})
    return {'schema':'t05-evaluation-v1', 'source_run':str(run_dir), 'env_seed':env_seed,
            'episodes': results, 'mean':{k:float(np.mean([r[k] for r in results])) for k in results[0]}}

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run_dir')
    parser.add_argument('--episodes',type=int,default=10)
    parser.add_argument('--env-seed',type=int,default=10000)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=evaluate(args.run_dir,args.episodes,args.env_seed)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf-8') as stream:
        json.dump(result,stream,indent=2)
    print(json.dumps(result['mean']))
