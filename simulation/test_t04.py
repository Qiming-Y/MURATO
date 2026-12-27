import sys
from pathlib import Path
import unittest
import numpy as np
from scheduler import schedule_workload
from UAVMECEnv import UAVMECEnv

class SchedulerTests(unittest.TestCase):
    def schedule(self,queue,priorities,coverage,recipients,step=0,reachable=None,positions=None,caps=None):
        n=len(recipients);m=len(queue)
        return schedule_workload(queue,priorities,coverage,
            np.zeros((n,2)) if positions is None else positions,np.zeros((m,2)),
            recipients,np.ones((n,n),bool) if reachable is None else reachable,
            np.full(n,15.) if caps is None else caps,step)

    def test_overlapping_coverage_no_duplicate_processing(self):
        remaining,load,ledger=self.schedule([20],[2],[[1],[1],[1]],[0,1,2])
        self.assertEqual(sum(x['amount'] for x in ledger),20)
        self.assertEqual(sum(x['amount'] for x in ledger if x['priority']==2),20)
        np.testing.assert_array_equal(remaining,[0])
        self.assertTrue((load<=15).all())

    def test_high_priority_forwarding_beats_lower_index_sender(self):
        remaining,load,ledger=self.schedule([40,40],[0,2],[[1,0],[0,1],[0,0]],[2,2,2])
        forwarded=[x for x in ledger if x['stage']=='forward']
        self.assertEqual([(x['collector'],x['user'],x['amount']) for x in forwarded],[(1,1,15)])
        np.testing.assert_array_equal(remaining,[25,10])
        np.testing.assert_array_equal(load,[15,15,15])

    def test_local_stage_precedes_all_forwarding(self):
        remaining,load,ledger=self.schedule([40,15],[2,0],[[1,0],[0,1]],[1,1])
        self.assertTrue(all(x['stage']=='local' for x in ledger))
        np.testing.assert_array_equal(remaining,[25,0])

    def test_invalid_routes_and_zero_work(self):
        for recipients,reachable,coverage,queue in [
            ([0,1],np.ones((2,2)),[[1],[0]],[30]),
            ([1,1],np.eye(2),[[1],[0]],[30]),
            ([1,0],np.ones((2,2)),[[0],[0]],[30]),
            ([1,0],np.ones((2,2)),[[1],[1]],[0])]:
            remaining,load,ledger=self.schedule(queue,[0],coverage,recipients,reachable=reachable)
            self.assertFalse(any(x['stage']=='forward' for x in ledger))
        with self.assertRaises(ValueError):self.schedule([10],[0],[[1],[0]],[2,1])
        with self.assertRaises(ValueError):self.schedule([-1],[0],[[1],[0]],[0,1])

    def test_workload_order_and_rotating_exact_ties(self):
        rem,_,ledger=self.schedule([20,30],[1,1],[[1,1]],[0])
        self.assertEqual(ledger[0]['user'],1)
        winners=[]
        for step in [0,1]:
            _,_,ledger=self.schedule([5],[1],[[1],[1]],[0,1],step=step)
            winners.append(ledger[0]['collector'])
        self.assertEqual(winners,[0,1])

    def test_uav_permutation_with_distinct_distances(self):
        positions=np.array([[20,0],[5,0],[50,0]],float)
        a=self.schedule([20],[1],[[1],[1],[1]],[0,1,2],positions=positions)
        perm=np.array([2,0,1])
        b=self.schedule([20],[1],[[1],[1],[1]],[0,1,2],positions=positions[perm])
        np.testing.assert_array_equal(a[0],b[0])
        np.testing.assert_array_equal(a[1][perm],b[1])

    def test_random_fractional_workload_conservation_and_feasibility(self):
        rng=np.random.default_rng(42)
        for _ in range(150):
            n=int(rng.integers(1,9));m=int(rng.integers(1,31))
            queue=rng.uniform(0,60,m);priorities=rng.integers(0,3,m)
            coverage=rng.random((n,m))<.45;reachable=rng.random((n,n))<.6
            caps=rng.uniform(0,25,n);recipients=rng.integers(0,n,n)
            original=queue.copy();capacities=caps.copy()
            rem,load,ledger=self.schedule(queue,priorities,coverage,recipients,reachable=reachable,caps=caps)
            per_user=np.zeros(m);per_target=np.zeros(n)
            for x in ledger:
                per_user[x['user']]+=x['amount'];per_target[x['executor']]+=x['amount']
                self.assertTrue(coverage[x['collector'],x['user']])
                if x['stage']=='forward':
                    self.assertEqual(x['executor'],recipients[x['collector']])
                    self.assertTrue(reachable[x['collector'],x['executor']])
                    self.assertNotEqual(x['collector'],x['executor'])
                else:self.assertEqual(x['collector'],x['executor'])
            np.testing.assert_allclose(queue-rem,per_user,atol=1e-8)
            np.testing.assert_allclose(load,per_target,atol=1e-8)
            self.assertTrue((rem>=-1e-8).all());self.assertTrue((load<=caps+1e-8).all())
            np.testing.assert_array_equal(queue,original);np.testing.assert_array_equal(caps,capacities)
            for stage in ['local','forward']:
                prio=[x['priority'] for x in ledger if x['stage']==stage]
                self.assertEqual(prio,sorted(prio,reverse=True))

    def test_environment_accounts_once_and_exposes_detached_ledger(self):
        env=UAVMECEnv(n_agents=3,n_users=2,seed=5);env.reset()
        env.user_positions[:]=[[50,50],[350,50]]
        env.uav_states[:,:2]=[[50,50],[350,50],[200,50]]
        env.task_queue[:]=[40,40];env.original_task_queue=env.task_queue.copy();env.task_prio[:]=[0,2]
        env.total_hp_tasks=40;env._compute_clusters();env._assign_clusters_to_uavs()
        _,_,_,info=env.step([[0,0,2],[0,0,2],[0,0,2]])
        np.testing.assert_array_equal(env.task_queue,[25,10])
        np.testing.assert_array_equal(info['uav_executed'],[15,15,15])
        np.testing.assert_array_equal(info['uav_offloaded'],[15,30,0])
        self.assertEqual(env.total_tasks_completed,45);self.assertEqual(env.total_delay,45)
        self.assertEqual(env.completed_hp_tasks,30);self.assertEqual(info['forward_count'],15)
        self.assertEqual(info['high_prio_offloaded'],30)
        info['allocation_ledger'][0]['amount']=999
        self.assertNotEqual(env.last_allocation_ledger[0]['amount'],999)
        _,_,_,info=env.step([[0,0,2],[0,0,2],[0,0,2]])
        self.assertEqual(env.total_tasks_completed,80);self.assertEqual(env.total_delay,115)
        self.assertEqual(env.completed_hp_tasks,40)
        self.assertAlmostEqual(env.uav_total_executed.sum(),80)
        env.reset();self.assertEqual(env.last_allocation_ledger,[])

    def test_bad_actions_fail_before_any_environment_mutation(self):
        env=UAVMECEnv(seed=0);env.reset()
        before=env.uav_states.copy();queue=env.task_queue.copy()
        for bad in [[[0,0,0]],[[0,0,0],[0,float('nan'),1],[0,0,2]],
                    [[0,0,0],[0,1.1,1],[0,0,2]],[[0,0,0],[0,0,3],[0,0,2]],
                    [[0,0,0],[0.5,0,1],[0,0,2]]]:
            with self.assertRaises(ValueError):env.step(bad)
            np.testing.assert_array_equal(env.uav_states,before)
            np.testing.assert_array_equal(env.task_queue,queue)
            self.assertEqual(env.step_counter,0)

if __name__=='__main__':unittest.main(verbosity=2)
