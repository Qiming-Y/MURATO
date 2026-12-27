"""Run one independent experiment with explicit device and thread controls."""
import argparse
import json
import os
from pathlib import Path
import sys
parser=argparse.ArgumentParser()
parser.add_argument('--policy',choices=['maddpg','m3ddpg','rmaddpg','rm3ddpg','mappo'],required=True)
parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
parser.add_argument('--threads',type=int,default=1)
parser.add_argument('--episodes',type=int,required=True)
parser.add_argument('--steps',type=int,default=100)
parser.add_argument('--seed',type=int,required=True)
parser.add_argument('--env-seed',type=int,required=True)
parser.add_argument('--noise-std',type=float,default=3)
parser.add_argument('--physical-config',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--training-config',type=Path,default=None)
parser.add_argument('--check-only',action='store_true')
parser.add_argument('--diagnostics',action='store_true')
parser.add_argument('--n-agents',type=int,default=3)
parser.add_argument('--n-users',type=int,default=50)
parser.add_argument('--fixed-targets',action='store_true')
parser.add_argument('--disable-forwarding',action='store_true')
args=parser.parse_args()
if min(args.threads,args.episodes,args.steps,args.n_agents,args.n_users)<=0:raise ValueError('positive limits required')
if args.device=='cpu':os.environ['CUDA_VISIBLE_DEVICES']=''
# Torch thread count is explicit; BLAS/OpenMP limits are pinned by run_container.sh.
import torch
torch.set_num_threads(args.threads)
torch.set_num_interop_threads(1)
if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA is unavailable')
import config as cfg
from train import train
cfg.N_AGENTS=args.n_agents
cfg.N_USERS=args.n_users
cfg.OFFLOAD_ACTION_DIM=args.n_agents
cfg.COMBINED_ACTION_DIM=cfg.TRA_ACTION_DIM+cfg.SPEED_ACTION_DIM+cfg.OFFLOAD_ACTION_DIM
cfg.FIXED_TARGETS=args.fixed_targets
cfg.DISABLE_FORWARDING=args.disable_forwarding
cfg.MAX_STEPS=args.steps
cfg.OUTPUTS_DIR=str(args.output)
cfg.ENV_MODEL='physical-v1'
cfg.PHYSICAL_CONFIG=json.loads(args.physical_config.read_text())
if args.training_config:
    overrides=json.loads(args.training_config.read_text())
    if set(overrides)-{'LR_ACTOR','LR_CRITIC'}:raise ValueError('only registered learning rates may be overridden')
    for key,value in overrides.items():
        if not isinstance(value,(int,float)) or not 0<value<=1:raise ValueError('invalid learning rate')
        setattr(cfg,key,value)
if args.check_only:
    from physical_env import PhysicalConfig
    PhysicalConfig(**cfg.PHYSICAL_CONFIG)
    print(json.dumps({'check_only':True,'policy':args.policy,'LR_ACTOR':cfg.LR_ACTOR,'LR_CRITIC':cfg.LR_CRITIC,'episodes':args.episodes,'steps':cfg.MAX_STEPS}))
    raise SystemExit(0)
args.output.mkdir(parents=True,exist_ok=False)
(args.output/'job_request.json').write_text(json.dumps(vars(args),default=str,indent=2))
session=None
if args.diagnostics:
    import train as training
    from pilot_diagnostics import Diagnostics
    session=Diagnostics(training,args.output)
try:
    agents,metrics,dirs=train(args.policy,args.episodes,args.noise_std,args.seed,args.env_seed)
    if session:session.finish(metrics)
except Exception as error:
    if session:session.write('failed',{'error':repr(error)})
    raise
