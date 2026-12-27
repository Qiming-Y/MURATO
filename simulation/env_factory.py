from UAVMECEnv import UAVMECEnv
from physical_env import PhysicalUAVMECEnv

def make_env(n_agents,n_users,max_steps,noise_std,seed,model='physical-v1',physical_config=None):
    if model=='legacy-t04':return UAVMECEnv(n_agents,n_users,max_steps,noise_std,seed)
    if model=='physical-v1':return PhysicalUAVMECEnv(n_agents,n_users,max_steps,noise_std,seed,physical_config)
    raise ValueError('unknown environment model')
