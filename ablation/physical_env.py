"""Unit-explicit slotted MEC environment. Defaults are illustrative, not calibrated."""
from collections import deque
from dataclasses import dataclass, asdict
import numpy as np
from UAVMECEnv import UAVMECEnv
from scheduler import schedule_workload

@dataclass(frozen=True)
class PhysicalConfig:
    slot_seconds: float = 1.0
    upload_fraction: float = 0.3
    relay_fraction: float = 0.2
    unit_bits: float = 100000.0
    cycles_per_bit: float = 1000.0
    cpu_hz: float = 3e9
    uplink_bandwidth_hz: float = 3e6  # divided across UAVs
    relay_bandwidth_hz: float = 3e6  # single global TDMA channel
    user_tx_w: float = 0.1
    relay_tx_w: float = 1.0
    receiver_w: float = 0.1
    noise_w_per_hz: float = 4e-21
    gain_at_1m: float = 1e-5
    pathloss_exponent: float = 2.2
    shadow_std_db: float = 3.0
    link_drop_probability: float = 0.05
    capacitance: float = 1e-28
    battery_j: float = 40000.0
    hover_w: float = 150.0
    speed_w_per_mps2: float = 0.2
    arrival_mode: str = 'poisson'  # initial, poisson, hotspot
    arrival_units_per_user_slot: float = 0.15
    hotspot_multiplier: float = 4.0
    deadline_seconds: float = 30.0
    def __post_init__(self):
        positive=['slot_seconds','unit_bits','cycles_per_bit','cpu_hz','uplink_bandwidth_hz',
                  'relay_bandwidth_hz','user_tx_w','relay_tx_w','noise_w_per_hz','gain_at_1m',
                  'pathloss_exponent','battery_j','hover_w','deadline_seconds','hotspot_multiplier']
        nonnegative=['receiver_w','shadow_std_db','capacitance','speed_w_per_mps2','arrival_units_per_user_slot']
        if any(not np.isfinite(getattr(self,k)) or getattr(self,k)<=0 for k in positive):
            raise ValueError('physical parameters must be finite and positive')
        if any(not np.isfinite(getattr(self,k)) or getattr(self,k)<0 for k in nonnegative):
            raise ValueError('negative/nonfinite physical parameter')
        if not (0 < self.upload_fraction < 1 and 0 < self.relay_fraction < 1 and self.upload_fraction+self.relay_fraction<1):
            raise ValueError('slot fractions must leave positive compute time')
        if not (0<=self.link_drop_probability<=1) or self.arrival_mode not in ('initial','poisson','hotspot'):
            raise ValueError('invalid drop probability or arrival mode')

def shannon_rate(distance, bandwidth, power, cfg, shadow_db=0.0):
    distance=np.maximum(np.asarray(distance,dtype=float),1.0)
    gain=cfg.gain_at_1m * distance**(-cfg.pathloss_exponent) * 10.0**(np.asarray(shadow_db)/10.0)
    return bandwidth*np.log2(1+power*gain/(cfg.noise_w_per_hz*bandwidth))

class SlotResources:
    """Shared upload/user airtime, global relay airtime, CPU and UAV energy ledgers."""
    def __init__(self,cfg,upload_rates,relay_rates,energy):
        self.cfg=cfg;self.upload_rates=upload_rates;self.relay_rates=relay_rates
        n,m=upload_rates.shape
        self.upload_left=np.full(n,cfg.slot_seconds*cfg.upload_fraction)
        self.user_left=np.full(m,cfg.slot_seconds*cfg.upload_fraction)
        self.relay_left=cfg.slot_seconds*cfg.relay_fraction
        self.compute_used=np.zeros(n)
        self.energy=np.asarray(energy,dtype=float).copy()
        self.initial_energy=self.energy.copy()
        self.comm_energy=np.zeros(n);self.compute_energy=np.zeros(n);self.user_energy=0.0
    def costs(self,user,source,target,stage):
        c=self.cfg
        ru=self.upload_rates[source,user]
        rr=self.relay_rates[source,target] if stage=='forward' else np.inf
        if ru<=0 or rr<=0:return None
        up=c.unit_bits/ru;relay=0.0 if stage=='local' else c.unit_bits/rr
        cpu=c.unit_bits*c.cycles_per_bit/c.cpu_hz
        energy=np.zeros(len(self.energy));energy[source]+=c.receiver_w*up
        if stage=='forward':
            energy[source]+=c.relay_tx_w*relay;energy[target]+=c.receiver_w*relay
        energy[target]+=c.capacitance*c.cpu_hz**2*c.unit_bits*c.cycles_per_bit
        return up,relay,cpu,energy
    def limit(self,user,source,target,stage):
        costs=self.costs(user,source,target,stage)
        if costs is None:return 0.0
        up,relay,cpu,energy=costs
        limits=[self.upload_left[source]/up,self.user_left[user]/up,
                (self.cfg.slot_seconds*(1-self.cfg.upload_fraction-self.cfg.relay_fraction)-self.compute_used[target])/cpu]
        if relay>0:limits.append(self.relay_left/relay)
        limits.extend(self.energy[i]/cost for i,cost in enumerate(energy) if cost>0)
        return max(0.0,min(limits))
    def consume(self,user,source,target,stage,amount):
        up,relay,cpu,energy=self.costs(user,source,target,stage)
        self.upload_left[source]-=up*amount;self.user_left[user]-=up*amount
        self.relay_left-=relay*amount;self.compute_used[target]+=cpu*amount
        compute=self.cfg.capacitance*self.cfg.cpu_hz**2*self.cfg.unit_bits*self.cfg.cycles_per_bit*amount
        self.compute_energy[target]+=compute
        comm=energy*amount;comm[target]-=compute
        self.comm_energy+=comm;self.energy-=energy*amount
        self.user_energy+=self.cfg.user_tx_w*up*amount
        return {'upload_seconds':up*amount,'relay_seconds':relay*amount,'compute_seconds':cpu*amount,
                'completion_offset_seconds':self.cfg.slot_seconds*(self.cfg.upload_fraction+self.cfg.relay_fraction)+self.compute_used[target]}

class PhysicalUAVMECEnv(UAVMECEnv):
    def __init__(self,n_agents=3,n_users=50,max_steps=100,noise_std=0.0,seed=0,physical_config=None,fixed_targets=False,disable_forwarding=False):
        if n_agents<=0 or n_users<=0 or max_steps<=0:raise ValueError('positive scene dimensions required')
        self.physical=PhysicalConfig(**(physical_config or {}))
        super().__init__(n_agents,n_users,max_steps,noise_std,seed,fixed_targets,disable_forwarding)
        if n_agents<=0 or n_users<=0 or max_steps<=0:raise ValueError('positive scene dimensions required')
        self.slot_seconds=self.physical.slot_seconds
        c=self.physical
        self.max_battery=c.battery_j
        self.max_comp=c.cpu_hz*c.slot_seconds*(1-c.upload_fraction-c.relay_fraction)/(c.unit_bits*c.cycles_per_bit)
        self.continuous_arrivals=c.arrival_mode!='initial'
        streams=np.random.SeedSequence(seed).spawn(6)
        self.arrival_rng=np.random.default_rng(streams[3]);self.channel_rng=np.random.default_rng(streams[4])
        self.drop_rng=np.random.default_rng(streams[5])
    def _init_tasks(self):
        super()._init_tasks()
        self.cohorts=[deque([[0.0,float(q)]]) for q in self.task_queue]
        self.arrived_by_user=self.task_queue.copy()
        rates=np.full((self.max_steps,self.n_users),self.physical.arrival_units_per_user_slot,dtype=float)
        if self.physical.arrival_mode=='initial':rates[:]=0
        if self.physical.arrival_mode=='hotspot':
            for t in range(self.max_steps):
                target=np.array([250.0 if t<self.max_steps//2 else 750.0,500.0])
                nearest=np.argsort(np.linalg.norm(self.user_positions-target,axis=1))[:max(1,self.n_users//4)]
                rates[t,nearest]*=self.physical.hotspot_multiplier
        self.arrival_plan=self.arrival_rng.poisson(rates).astype(float)
        self.arrival_plan[0]=0 # reset observation includes all arrivals at time zero
    def reset(self):
        obs=super().reset()
        self.energy_flight=np.zeros(self.n_agents);self.energy_comm=np.zeros(self.n_agents)
        self.energy_compute=np.zeros(self.n_agents);self.user_tx_energy=0.0
        self.delay_components={k:0.0 for k in ('waiting','upload','relay','compute')}
        self.late_completed=0.0;self.elapsed_seconds=0.0
        self.arrival_history=[(0.0,float(self.arrived_by_user.sum()))]
        self.upload_rates=np.zeros((self.n_agents,self.n_users));self.relay_rates=np.zeros((self.n_agents,self.n_agents))
        self.last_resources=None
        return obs
    def _resolve_speed(self,index,speed):
        c=self.physical;energy=self.uav_states[index,2]
        if energy<c.hover_w*c.slot_seconds:return 0.0
        if c.speed_w_per_mps2==0:return speed
        return min(speed,float(np.sqrt(max(0,energy/c.slot_seconds-c.hover_w)/c.speed_w_per_mps2)))
    def _consume_mobility(self,index,speed):
        c=self.physical;cost=min(self.uav_states[index,2],(c.hover_w+c.speed_w_per_mps2*speed**2)*c.slot_seconds)
        self.uav_states[index,2]-=cost;self.energy_flight[index]+=cost
    def _sample_channels(self):
        c=self.physical
        horizontal=np.linalg.norm(self.uav_states[:,None,:2]-self.user_positions[None,:,:],axis=-1)
        d=np.sqrt(horizontal**2+self.uav_height**2)
        self.upload_rates=shannon_rate(d,c.uplink_bandwidth_hz/self.n_agents,c.user_tx_w,c,
                                     self.channel_rng.normal(0,c.shadow_std_db,d.shape))
        self.upload_rates*=horizontal<=self.signal_range
        distance=np.linalg.norm(self.uav_states[:,None,:2]-self.uav_states[None,:,:2],axis=-1)
        rates=shannon_rate(distance,c.relay_bandwidth_hz,c.relay_tx_w,c,
                           self.channel_rng.normal(0,c.shadow_std_db,distance.shape))
        # One reciprocal availability draw per undirected link, independent of shadowing.
        draws=self.drop_rng.random((self.n_agents,self.n_agents))
        up=np.triu(draws>=c.link_drop_probability,1);up=up|up.T
        self.relay_rates=np.where((distance<=self.comm_range)&up,rates,0.0)
    def _schedule_tasks(self,recipients):
        if self.disable_forwarding:recipients=np.arange(self.n_agents)
        self._sample_channels()
        c=self.physical
        resources=SlotResources(c,self.upload_rates,self.relay_rates,self.uav_states[:,2])
        rem,executed,ledger=schedule_workload(self.task_queue,self.task_prio,self.upload_rates>0,
            self.uav_states[:,:2],self.user_positions,recipients,self.relay_rates>0,
            np.full(self.n_agents,self.max_comp),step=self.step_counter-1,resources=resources)
        if (resources.energy < -1e-7).any():raise RuntimeError('energy over-allocation')
        stats=np.zeros((self.n_agents,3));start=(self.step_counter-1)*self.slot_seconds
        for item in ledger:
            user=item['user'];amount=item['amount'];source=item['collector']
            stats[source,0 if item['stage']=='local' else 1]+=amount
            if self.task_prio[user]==2:stats[source,2]+=amount;self.completed_hp_tasks+=amount
            left=amount;completion=start+item['completion_offset_seconds']
            while left>1e-9:
                if not self.cohorts[user]:raise RuntimeError('missing arrival cohort')
                arrival,available=self.cohorts[user][0];part=min(left,available)
                delay=completion-arrival
                active=(item['upload_seconds']+item['relay_seconds']+item['compute_seconds'])/amount
                self.total_delay+=part*delay
                self.delay_components['waiting']+=part*(delay-active)
                for field,key in [('upload_seconds','upload'),('relay_seconds','relay'),('compute_seconds','compute')]:
                    self.delay_components[key]+=part*item[field]/amount
                if delay>c.deadline_seconds:self.late_completed+=part
                left-=part;available-=part
                if available<=1e-9:self.cohorts[user].popleft()
                else:self.cohorts[user][0][1]=available
        self.task_queue=rem;self.uav_comp_load=executed;self.last_allocation_ledger=ledger
        self.total_tasks_completed+=executed.sum();self.uav_step_offloaded=stats[:,:2].sum(axis=1)
        self.uav_total_offloaded+=self.uav_step_offloaded;self.uav_total_executed+=executed
        self.uav_states[:,2]=np.maximum(resources.energy,0)
        self.energy_comm+=resources.comm_energy;self.energy_compute+=resources.compute_energy
        self.user_tx_energy+=resources.user_energy;self.last_resources=resources
        if not np.isclose(self.arrived_by_user.sum(),self.total_tasks_completed+self.task_queue.sum(),atol=1e-6):
            raise RuntimeError('arrived work is not conserved')
        return stats
    def _get_cluster_completion(self,cluster_id):
        if cluster_id>=len(self.cluster_user_lists):return 1.0
        users=self.cluster_user_lists[cluster_id]
        total=self.arrived_by_user[users].sum()
        return float(1-self.task_queue[users].sum()/total) if total>0 else 1.0
    def step(self,actions):
        actions=self._validate_actions(actions)
        if self.steps_remaining<=0:raise RuntimeError('episode ended; call reset')
        index=self.step_counter;now=index*self.slot_seconds
        arrivals=self.arrival_plan[index]
        for user in np.flatnonzero(arrivals>0):self.cohorts[user].append([now,float(arrivals[user])])
        if arrivals.sum()>0:self.arrival_history.append((now,float(arrivals.sum())))
        self.task_queue+=arrivals;self.arrived_by_user+=arrivals
        self.original_task_queue=self.arrived_by_user.copy()
        self.total_hp_tasks+=arrivals[self.task_prio==2].sum()
        # Completion reward uses newly executed work; arrivals cannot create a negative progress reward.
        self.global_completion_rate=1-self.task_queue.sum()/max(self.arrived_by_user.sum(),1)
        if arrivals.any() and not self.fixed_targets:self._compute_clusters();self._assign_clusters_to_uavs()
        obs,rewards,done,info=super().step(actions)
        self.elapsed_seconds=self.step_counter*self.slot_seconds
        overdue=sum(q for cohorts in self.cohorts for arrival,q in cohorts if self.elapsed_seconds-arrival>self.physical.deadline_seconds)
        arrived=float(self.arrived_by_user.sum())
        info['avg_delay']=float(self.total_delay/max(self.total_tasks_completed,1e-12))
        info['hp_completion']=float(self.completed_hp_tasks/max(self.total_hp_tasks,1e-12))
        matured=sum(amount for arrival,amount in self.arrival_history if self.elapsed_seconds-arrival>self.physical.deadline_seconds)
        info.update({'arrived_work':arrived,'completed_work':float(self.total_tasks_completed),
            'backlog_work':float(self.task_queue.sum()),'overdue_backlog_work':float(overdue),
            'late_completed_work':float(self.late_completed),
            'deadline_violation_fraction':float((self.late_completed+overdue)/max(arrived,1e-12)),
            'matured_work':float(matured),
            'deadline_violation_fraction_matured':float((self.late_completed+overdue)/max(matured,1e-12)),
            'throughput_units_per_second':float(self.total_tasks_completed/self.elapsed_seconds),
            'uav_energy_flight_j':float(self.energy_flight.sum()),'uav_energy_comm_j':float(self.energy_comm.sum()),
            'uav_energy_compute_j':float(self.energy_compute.sum()),'user_tx_energy_j':float(self.user_tx_energy),
            'system_energy_j':float(self.energy_flight.sum()+self.energy_comm.sum()+self.energy_compute.sum()+self.user_tx_energy),
            'physical_units':{'delay':'seconds','energy':'joules','workload_bits_per_unit':self.physical.unit_bits},
            'delay_components_seconds':{k:float(v/max(self.total_tasks_completed,1e-12)) for k,v in self.delay_components.items()}})
        for key,value in info['delay_components_seconds'].items():
            info['avg_'+key+'_seconds']=value
        return obs,rewards,done,info
