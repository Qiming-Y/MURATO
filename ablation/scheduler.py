"""Deterministic, local-first allocation of divisible workload using shared ledgers."""
import numpy as np

def schedule_workload(queue, priorities, coverage, positions, user_positions,
                      recipients, reachable, capacities, step=0, resources=None):
    queue = np.asarray(queue, dtype=float)
    priorities = np.asarray(priorities)
    coverage = np.asarray(coverage, dtype=bool)
    positions = np.asarray(positions, dtype=float)
    user_positions = np.asarray(user_positions, dtype=float)
    reachable = np.asarray(reachable, dtype=bool)
    capacities = np.asarray(capacities, dtype=float)
    recipients = np.asarray(recipients)
    n, m = coverage.shape
    if n == 0 or m == 0 or queue.shape != (m,) or priorities.shape != (m,):
        raise ValueError('invalid task dimensions')
    if positions.shape != (n,2) or user_positions.shape != (m,2) or reachable.shape != (n,n) or capacities.shape != (n,) or recipients.shape != (n,):
        raise ValueError('invalid UAV dimensions')
    if not all(np.isfinite(x).all() for x in (queue, priorities, positions, user_positions, capacities, recipients)):
        raise ValueError('nonfinite scheduler input')
    if (queue < 0).any() or (capacities < 0).any() or (recipients != np.floor(recipients)).any() or (recipients < 0).any() or (recipients >= n).any():
        raise ValueError('invalid workload, capacity or recipient')
    remaining = queue.copy()
    available = capacities.copy()
    allocations = []

    for stage in ('local','forward'):
        snapshot = remaining.copy()
        requests = []
        for source in range(n):
            target = source if stage == 'local' else int(recipients[source])
            if stage == 'forward' and (target == source or not reachable[source,target]):
                continue
            for user in np.flatnonzero(coverage[source] & (snapshot > 0)):
                # Priority/workload ordered globally within each stage.
                # Cyclic IDs resolve exact ties deterministically across time slots.
                distance = np.linalg.norm(positions[source]-user_positions[user]) if stage == 'local' else np.linalg.norm(positions[source]-positions[target])
                key = (-priorities[user], -snapshot[user], (int(user)-step) % m,
                       distance, (source-step) % n, (target-step) % n)
                requests.append((key,int(user),source,target))
        for _,user,source,target in sorted(requests):
            amount = min(remaining[user], available[target])
            if resources is not None:
                amount = min(amount, resources.limit(user, source, target, stage))
            if amount <= 1e-12:
                continue
            remaining[user] -= amount
            available[target] -= amount
            item = {'stage':stage,'user':user,'collector':source,
                    'executor':target,'amount':float(amount),'priority':int(priorities[user])}
            if resources is not None:
                item.update(resources.consume(user,source,target,stage,amount))
            allocations.append(item)

    # Check independently against the ledger before returning a state update.
    per_user = np.zeros(m)
    per_executor = np.zeros(n)
    for item in allocations:
        per_user[item['user']] += item['amount']
        per_executor[item['executor']] += item['amount']
    if (per_user > queue + 1e-8).any() or (per_executor > capacities + 1e-8).any():
        raise RuntimeError('allocation exceeds task or capacity ledger')
    if not np.allclose(queue - remaining, per_user) or not np.allclose(capacities - available,per_executor):
        raise RuntimeError('allocation ledger does not conserve workload')
    return remaining, per_executor, allocations
