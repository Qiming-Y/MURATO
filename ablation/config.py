"""
UAV-MEC 多智能体强化学习 - 配置文件
"""
import os
from datetime import datetime


# 环境参数
N_AGENTS = 3
N_USERS = 50
ENV_MODEL = 'physical-v1'
FIXED_TARGETS = False  # T10: keep reset-time centers and UAV assignments
DISABLE_FORWARDING = False  # T10: disable inter-UAV execution, keep action heads
PHYSICAL_CONFIG = {}  # validated PhysicalConfig defaults; frozen in run_config.json
MAX_STEPS = 100          # 每回合步数

# 网络参数
OBS_DIM = 20
TRA_ACTION_DIM = 12
SPEED_ACTION_DIM = 1
OFFLOAD_ACTION_DIM = N_AGENTS
COMBINED_ACTION_DIM = TRA_ACTION_DIM + SPEED_ACTION_DIM + OFFLOAD_ACTION_DIM  # 13+n
N_HIDDEN = 128

# 训练参数
MAX_EPISODES = 5000
UPDATE_FREQUENCY = 4     # 每N步更新一次网络
MIN_MEMORY_SIZE = 500    # 首次更新前的预热转移数
BATCH_SIZE = 256
GAMMA = 0.95
TAU = 0.01
LR_ACTOR = 1e-3
LR_CRITIC = 1e-2
MEMORY_SIZE = 50000      # transitions per agent (float32)

# 探索参数
EXPLORE_WARMUP = 200     # 纯探索回合数
EXPLORE_DECAY_END = 2000 # 探索概率衰减至最小值的回合
EXPLORE_MIN = 0.1        # 最低探索概率

# 日志参数
LOG_EVERY = 50           # 每N回合打印指标
SAVE_EVERY = 500         # 每N回合保存模型

# 路径
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUTS_DIR = os.environ.get('MURATO_OUTPUTS_DIR', os.path.join(PROJECT_ROOT, 'outputs'))


def create_run_dir(algorithm_name='maddpg'):
    """创建带时间戳的运行目录，包含logs/plots/models子文件夹。"""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    run_name = f'{algorithm_name}_{timestamp}'
    run_dir = os.path.join(OUTPUTS_DIR, run_name)
    logs_dir = os.path.join(run_dir, 'logs')
    plots_dir = os.path.join(run_dir, 'plots')
    models_dir = os.path.join(run_dir, 'models')

    os.makedirs(logs_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    return {
        'run_dir': run_dir,
        'logs_dir': logs_dir,
        'plots_dir': plots_dir,
        'models_dir': models_dir,
        'run_name': run_name,
    }
