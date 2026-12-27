"""Aligned float32 transition replay; capacity is transitions, not episodes."""
from collections import OrderedDict, namedtuple
import numpy as np
import torch

Batch = namedtuple('Batch', ('observations', 'actions', 'rewards', 'next_observations', 'dones'))
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class ReplayMemory:
    def __init__(self, capacity, max_epsiode_len, n_actions, n_obs):
        if capacity <= 0:
            raise ValueError('capacity must be positive')
        self.capacity = capacity
        self.buffers = OrderedDict((name, np.zeros((capacity, dim), dtype=np.float32))
            for name, dim in zip(Batch._fields, (n_obs, n_actions, 1, n_obs, 1)))
        self.transition_ids = np.full(capacity, -1, dtype=np.int64)
        self.total_added = 0
        self.size = 0

    def __len__(self):
        return self.size

    def add(self, episode_num, obs, action, reward, next_obs, done):
        index = self.total_added % self.capacity
        for array, value in zip(self.buffers.values(), (obs, action, reward, next_obs, done)):
            array[index] = value
        self.transition_ids[index] = self.total_added
        self.total_added += 1
        self.size = min(self.total_added, self.capacity)

    @staticmethod
    def sample_transitions_from(memories, batch_size, max_past=None):
        first = memories[0]
        if any((m.total_added, m.capacity) != (first.total_added, first.capacity) for m in memories):
            raise ValueError('joint replay buffers are not aligned')
        available = first.size if max_past is None else min(first.size, max_past)
        if available <= 0:
            raise ValueError('cannot sample empty replay')
        ids = np.random.randint(first.total_added - available, first.total_added, size=batch_size)
        indices = ids % first.capacity
        if any(not np.array_equal(m.transition_ids[indices], ids) for m in memories):
            raise ValueError('joint replay transition IDs differ')
        batches = [m.create_transition_batch(indices) for m in memories]
        return Batch(*(list(items) for items in zip(*batches)))

    def create_transition_batch(self, indices):
        return Batch(*(torch.as_tensor(a[indices], dtype=torch.float32, device=DEVICE)
                       for a in self.buffers.values()))
