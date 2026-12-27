"""Observation-only development diagnostics; no reward/optimizer changes."""
import json,time,traceback
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from UAVMECEnv import UAVMECEnv

class Diagnostics:
 def __init__(self,training,output):
  self.output=Path(output);self.start=time.time();self.steps=0;self.forwarded=0.;self.covered_steps=0;self.reachable_steps=0
  self.speeds=[];self.violations=[];self.initial=[];self.agents=[];self.last_obs=None
  self.projection_stats=[];self.scene={};self.fixed_target_steps_checked=0
  self.original_create=training.create_agents;self.original_step=UAVMECEnv.step
  def capture(*a,**kw):
   self.agents=self.original_create(*a,**kw)
   env=a[0];self.scene={'n_agents':env.n_agents,'n_users':env.n_users,'fixed_targets':env.fixed_targets,'disable_forwarding':env.disable_forwarding}
   self.initial=[{key:next(getattr(agent,key).parameters()).detach().cpu().clone() for key in ['actor','speed_actor','off_actor']} for agent in self.agents]
   for agent in self.agents:
    stats={'calls':0,'sampled_checks':0,'nonfinite':False,'box_violation':False,'trajectory_simplex_error':0.,'offload_simplex_error':0.}
    self.projection_stats.append(stats)
    if getattr(agent,'perturb_action',False) or getattr(agent,'rm3ddpg',False):
     original=agent._project_combined_action
     def observed_projection(x,original=original,stats=stats):
      y=original(x);stats['calls']+=1
      if stats['calls']%128==1:
       z=y.detach();stats['sampled_checks']+=1
       stats['nonfinite'] |= not bool(torch.isfinite(z).all())
       stats['box_violation'] |= bool((z < -1e-7).any() or (z > 1+1e-7).any())
       stats['trajectory_simplex_error']=max(stats['trajectory_simplex_error'],float((z[...,:12].sum(-1)-1).abs().max()))
       stats['offload_simplex_error']=max(stats['offload_simplex_error'],float((z[...,13:].sum(-1)-1).abs().max()))
      return y
     agent._project_combined_action=observed_projection
   return self.agents
  def step(env,actions):
   if env.fixed_targets:centers=env.cluster_centers.copy();assignment=dict(env.uav_cluster_assignment)
   result=self.original_step(env,actions);self.steps+=1;self.last_obs=result[0]
   if env.fixed_targets:
    self.fixed_target_steps_checked+=1
    if not np.array_equal(centers,env.cluster_centers) or assignment!=env.uav_cluster_assignment:self.violations.append({'step':self.steps,'resource':'fixed_targets_changed'})
   if env.disable_forwarding and any(x['stage']=='forward' for x in env.last_allocation_ledger):self.violations.append({'step':self.steps,'resource':'disabled_forwarding_executed'})
   info=result[3];self.forwarded+=float(info['forward_count']);self.speeds.extend(float(a[1]) for a in actions)
   self.covered_steps+=int(any(len(env._get_covered_users(i)) for i in range(env.n_agents)))
   self.reachable_steps+=int(any(env._is_comm_reachable(i,j) for i in range(env.n_agents) for j in range(i+1,env.n_agents)))
   if hasattr(env,'last_resources'):
    r=env.last_resources
    checks={'upload':float(r.upload_left.min()),'user_upload':float(r.user_left.min()),'relay':float(r.relay_left),'battery':float(r.energy.min()),'cpu_slack':float((env.physical.slot_seconds*(1-env.physical.upload_fraction-env.physical.relay_fraction)-r.compute_used).min())}
    for key,value in checks.items():
     if value < -1e-7:self.violations.append({'step':self.steps,'resource':key,'slack':value})
    if not np.isclose(env.arrived_by_user.sum(),env.total_tasks_completed+env.task_queue.sum(),atol=1e-6):self.violations.append({'step':self.steps,'resource':'work_conservation'})
   if self.steps%500==0:self.write('running')
   return result
  training.create_agents=capture;UAVMECEnv.step=step
 def record(self,status):
  rows=[]
  for i,a in enumerate(self.agents):
   row={'index':i,'weights_changed':{key:not torch.equal(before,next(getattr(a,key).parameters()).detach().cpu()) for key,before in self.initial[i].items()},'all_parameters_finite':all(bool(torch.isfinite(v).all()) for value in vars(a).values() if isinstance(value,torch.nn.Module) for v in value.parameters())}
   row['actual_training_projection']=dict(self.projection_stats[i])
   if hasattr(a,'alpha'):row['alpha']=float(a.alpha.detach())
   if self.last_obs is not None:
    obs=torch.as_tensor(self.last_obs[i],dtype=torch.float32,device=next(a.actor.parameters()).device)
    with torch.no_grad():
     if hasattr(a.actor,'get_dist'):row['direction_entropy']=float(a.actor.get_dist(obs).entropy())
     else:row['direction_entropy']=float(a.actor.prob_dists(obs)[0].base_dist._categorical.entropy())
   if self.last_obs is not None and (hasattr(a,'nature_actor') or getattr(a,'perturb_action',False) or getattr(a,'rm3ddpg',False)):
    device=next(a.actor.parameters()).device
    joint_obs=[torch.as_tensor(o,dtype=torch.float32,device=device).unsqueeze(0) for o in self.last_obs]
    joint_actions=[torch.cat(agent.act(o,explore=False)).to(device).unsqueeze(0) for agent,o in zip(self.agents,self.last_obs)]
    if hasattr(a,'nature_actor'):
     with torch.no_grad():row['nature_reward_estimate']=float(a.nature_actor(joint_obs,joint_actions).mean())
    if getattr(a,'rm3ddpg',False) or getattr(a,'perturb_action',False):
     actions=[x.detach().requires_grad_() for x in joint_actions]
     q=a.critic(joint_obs,actions).mean();grad=torch.autograd.grad(q,actions)
     rates=a.perturb_rate();deltas=[-rate*F.normalize(g,dim=-1) if j!=i else torch.zeros_like(g) for j,(g,rate) in enumerate(zip(grad,rates))]
     row['adversarial_directional_derivative']=float(sum((g*d).sum() for g,d in zip(grad,deltas)).detach())
     row['adversarial_step_norms']=[float(d.norm()) for d in deltas]
     raw_actions=[x+d for x,d in zip(actions,deltas)]
     row['perturbed_action_out_of_unit_box']=any(bool((x<0).any() or (x>1).any()) for x in raw_actions)
     projected=[type(a)._project_combined_action(x) for x in raw_actions]
     row['projected_directional_derivative']=float(sum((g*(p-x)).sum() for g,p,x in zip(grad,projected,actions)).detach())
     row['projected_action_out_of_unit_box']=any(bool((x<0).any() or (x>1).any()) for x in projected)
     row['projected_trajectory_simplex_error']=max(float(abs(x[..., :12].sum(-1)-1).max()) for x in projected)
     row['projected_offload_simplex_error']=max(float(abs(x[..., 13:].sum(-1)-1).max()) for x in projected)
   rows.append(row)
  return {'status':status,'scene':self.scene,'fixed_target_steps_checked':self.fixed_target_steps_checked,'steps':self.steps,'elapsed_seconds':time.time()-self.start,'forwarded_work_cumulative':self.forwarded,'steps_with_any_coverage':self.covered_steps,'steps_with_reachable_pair':self.reachable_steps,'resource_violations':self.violations,'speed_low_fraction':float(np.mean(np.asarray(self.speeds)<.01)) if self.speeds else None,'speed_high_fraction':float(np.mean(np.asarray(self.speeds)>.99)) if self.speeds else None,'agents':rows}
 def write(self,status,extra=None):
  data=self.record(status)
  if extra:data.update(extra)
  temporary=self.output/'pilot_diagnostics.tmp'
  temporary.write_text(json.dumps(data,indent=2))
  temporary.replace(self.output/'pilot_diagnostics.json')
 def finish(self,metrics):
  valid=all(np.isfinite(np.asarray(value)).all() for value in metrics.values())
  self.write('completed',{'metrics_finite':bool(valid),'episodes':len(metrics['episode_rewards'])})
  snapshot=self.record('completed')
  projection_failed=any(x['nonfinite'] or x['box_violation'] or max(x['trajectory_simplex_error'],x['offload_simplex_error'])>2e-6 for x in self.projection_stats)
  if projection_failed or not valid or self.violations or any(not a['all_parameters_finite'] or ('alpha' in a and not np.isfinite(a['alpha'])) for a in snapshot['agents']):raise RuntimeError('pilot diagnostics failed')
