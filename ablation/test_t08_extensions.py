"""T08 development gates for genuine ablations and variable scene dimensions."""
import sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from collections import deque
import numpy as np
import config as cfg
from physical_env import PhysicalUAVMECEnv
from train import train
from evaluate import evaluate

class ExtensionTests(unittest.TestCase):
    def test_fixed_targets_survive_arrivals_and_recluster_events(self):
        env=PhysicalUAVMECEnv(3,20,12,seed=7201,physical_config={'arrival_mode':'hotspot','arrival_units_per_user_slot':1},fixed_targets=True)
        env.reset();centers=env.cluster_centers.copy();assignment=env.uav_cluster_assignment.copy()
        with patch.object(env,'_compute_clusters',wraps=env._compute_clusters) as clusters:
            for _ in range(12):
                env.step([[0,0,i] for i in range(3)])
                np.testing.assert_array_equal(env.cluster_centers,centers)
                self.assertEqual(env.uav_cluster_assignment,assignment)
            self.assertEqual(clusters.call_count,0)
        env.reset();self.assertEqual(env.cluster_centers.shape,(3,2))

    def test_disabling_forwarding_changes_executor_not_action_head(self):
        completed=[]
        for disabled in (False,True):
            env=PhysicalUAVMECEnv(2,1,2,seed=7201,physical_config={'arrival_mode':'initial','shadow_std_db':0,'link_drop_probability':0},disable_forwarding=disabled)
            env.reset();env.user_positions[:]=[[500,500]];env.uav_states[:,:2]=[[500,500],[650,500]]
            env.task_queue[:]=40;env.arrived_by_user[:]=40;env.original_task_queue[:]=40
            env.cohorts=[deque([[0.,40.]])];env.task_prio[:]=2;env.total_hp_tasks=40
            _,_,_,info=env.step([[0,0,1],[0,0,1]])
            completed.append(info['completed_work'])
            if disabled:
                self.assertEqual(info['forward_count'],0)
                self.assertTrue(all(x['stage']=='local' for x in env.last_allocation_ledger))
                self.assertAlmostEqual(info['completed_work'],15)
        self.assertGreater(completed[0],completed[1])

    def test_explicit_false_switches_match_default_trajectories(self):
        a=PhysicalUAVMECEnv(3,10,12,seed=7202)
        b=PhysicalUAVMECEnv(3,10,12,seed=7202,fixed_targets=False,disable_forwarding=False)
        np.testing.assert_array_equal(a.reset(),b.reset())
        for _ in range(12):
            x=a.step([[1,.2,1],[4,.3,2],[7,.4,0]])
            y=b.step([[1,.2,1],[4,.3,2],[7,.4,0]])
            np.testing.assert_array_equal(x[0],y[0]);np.testing.assert_array_equal(x[1],y[1]);self.assertEqual(x[2],y[2])
            np.testing.assert_array_equal(a.task_queue,b.task_queue)

    def test_scaled_five_policies_update_save_and_load(self):
        changes={'N_AGENTS':5,'N_USERS':100,'OFFLOAD_ACTION_DIM':5,'COMBINED_ACTION_DIM':18,'MAX_STEPS':8,'MIN_MEMORY_SIZE':4,'BATCH_SIZE':4,'MEMORY_SIZE':32,'N_HIDDEN':16,'ENV_MODEL':'physical-v1','PHYSICAL_CONFIG':{'arrival_mode':'poisson'},'FIXED_TARGETS':False,'DISABLE_FORWARDING':False}
        with tempfile.TemporaryDirectory() as tmp,patch.multiple(cfg,**(changes|{'OUTPUTS_DIR':tmp})):
            for policy in ('maddpg','m3ddpg','rmaddpg','rm3ddpg','mappo'):
                with self.subTest(policy=policy):
                    agents,metrics,dirs=train(policy,2,seed=7101,env_seed=7201)
                    self.assertEqual(len(agents),5)
                    self.assertTrue(np.isfinite(np.asarray(metrics['actor_losses'])).all())
                    self.assertTrue(np.any(np.asarray(metrics['critic_losses'])!=0))
                    result=evaluate(dirs['run_dir'],1,env_seed=7202)
                    self.assertEqual(len(result['episodes']),1)
                    self.assertTrue(np.isfinite(result['mean']['global_completion_rate']))

if __name__=='__main__':unittest.main()
