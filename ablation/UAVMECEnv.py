import numpy as np
import copy
from sklearn.cluster import KMeans
from distributions import truncated_normal
from scheduler import schedule_workload


class UAVMECEnv:
    """
    UAV移动边缘计算环境。
    RL控制路径规划（方向+速度），贪心算法处理任务卸载，K-means聚类提供导航目标。
    """

    def __init__(self, n_agents=3, n_users=50, max_steps=100, noise_std=0.0, seed=0, fixed_targets=False, disable_forwarding=False):
        # 智能体接口参数（需与agents.py匹配）
        self.fixed_targets = bool(fixed_targets)
        self.disable_forwarding = bool(disable_forwarding)
        self.n_agents = n_agents
        self.n_users = n_users
        self.observation_dim = 20
        self.trajectory_action_dim = 12
        self.max_steps = max_steps
        self.noise_std = noise_std
        streams = np.random.SeedSequence(seed).spawn(3)
        self.rng, self.noise_rng, self.user_rng = [np.random.default_rng(x) for x in streams]

        # 物理参数
        self.max_x = 1000.0
        self.max_y = 1000.0
        self.max_diagonal = np.sqrt(self.max_x ** 2 + self.max_y ** 2)
        self.uav_height = 100.0
        self.min_speed = 0.0
        self.max_speed = 15.0
        self.min_distance = 10.0  # 碰撞阈值
        self.max_battery = 100.0
        self.battery_consume_base = 0.1  # 每步基础耗电
        self.battery_consume_speed = 0.02  # 每单位速度额外耗电

        # MEC参数
        self.max_comp = 15.0  # 每UAV每步最大可处理任务数
        self.signal_range = 120.0  # 任务处理覆盖半径
        self.comm_range = 180.0  # 任务转发通信距离

        # 任务参数
        self.n_priority_levels = 3
        self.task_value_weights = np.array([1.0, 2.0, 5.0])  # 低/中/高优先级
        self.max_task_per_user = 50
        self.max_task_value_normalizer = self.n_users * self.max_task_per_user * self.task_value_weights[-1]

        # 聚类参数
        self.recluster_interval = 10

        # 奖励参数
        self.alpha = 0.7  # 个体与全局奖励权重

        # 初始化固定用户位置
        self._init_users()

        # 状态占位符（在reset中设置）
        self.uav_states = None
        self.task_queue = None
        self.original_task_queue = None
        self.task_prio = None
        self.last_allocation_ledger = []
        self.step_counter = 0
        self.steps_remaining = max_steps

        # 聚类状态
        self.cluster_centers = None
        self.cluster_values = None
        self.cluster_user_lists = None
        self.uav_cluster_assignment = {}

        # 每步追踪
        self.uav_comp_load = np.zeros(n_agents)
        self.uav_total_executed = np.zeros(self.n_agents)
        self.uav_total_offloaded = np.zeros(n_agents)
        self.prev_distance_to_target = np.zeros(n_agents)
        self.prev_global_completion = 0.0
        self.global_completion_rate = 0.0

        # 新增指标追踪
        self.total_delay = 0.0          # 所有已处理任务的延迟总和
        self.total_tasks_completed = 0  # 已完成任务计数
        self.total_hp_tasks = 0         # 初始高优先级任务总数
        self.completed_hp_tasks = 0     # 已完成的高优先级任务数
        self.uav_flight_distance = np.zeros(n_agents)  # 各UAV累计飞行距离

    # 初始化
    def _init_users(self):
        """初始化固定用户位置（跨回合复用）。"""
        rng = self.user_rng
        self.user_positions = np.column_stack([
            rng.uniform(50, self.max_x - 50, self.n_users),
            rng.uniform(50, self.max_y - 50, self.n_users),
        ])

    def _init_tasks(self):
        """为新回合随机生成任务队列和优先级。"""
        self.task_prio = self.rng.integers(0, self.n_priority_levels, self.n_users)
        self.task_queue = self.rng.integers(5, self.max_task_per_user + 1, self.n_users).astype(float)
        self.original_task_queue = self.task_queue.copy()

    def _init_uav_states(self):
        """初始化UAV状态: [x, y, 电量, 速度, 航向, 计算负载]。"""
        self.uav_states = np.zeros((self.n_agents, 6))
        for i in range(self.n_agents):
            self.uav_states[i, 0] = self.max_x * (i + 1) / (self.n_agents + 1)  # x均匀分布
            self.uav_states[i, 1] = self.max_y / 2  # y居中
            self.uav_states[i, 2] = self.max_battery  # 满电
            self.uav_states[i, 3] = 0.0  # 速度
            self.uav_states[i, 4] = 0.0  # 航向角（度）
            self.uav_states[i, 5] = 0.0  # 计算负载

    # K-means聚类
    def _compute_clusters(self):
        """基于活跃用户的K-means聚类，按任务价值加权。"""
        active_mask = self.task_queue > 0
        active_indices = np.where(active_mask)[0]

        K = self.n_agents
        self.cluster_user_lists = [[] for _ in range(K)]
        self.cluster_values = np.zeros(K)

        if len(active_indices) == 0:
            # 无活跃用户：将聚类中心均匀分布
            self.cluster_centers = np.zeros((K, 2))
            for i in range(K):
                self.cluster_centers[i] = [
                    self.max_x * (i + 1) / (K + 1),
                    self.max_y * (i + 1) / (K + 1),
                ]
            return

        if len(active_indices) < K:
            # 活跃用户少于UAV数量
            self.cluster_centers = np.zeros((K, 2))
            for i, idx in enumerate(active_indices):
                self.cluster_centers[i] = self.user_positions[idx]
                self.cluster_values[i] = self._calc_task_value(idx)
                self.cluster_user_lists[i] = [idx]
            for i in range(len(active_indices), K):
                self.cluster_centers[i] = [
                    self.max_x * (i + 1) / (K + 1),
                    self.max_y * (i + 1) / (K + 1),
                ]
            return

        positions = self.user_positions[active_indices]
        weights = np.array([
            self.task_queue[idx] * self.task_value_weights[self.task_prio[idx]]
            for idx in active_indices
        ])
        weights = np.maximum(weights, 1e-8)

        kmeans = KMeans(n_clusters=K, n_init=10, max_iter=100, random_state=0)
        kmeans.fit(positions, sample_weight=weights)

        self.cluster_centers = kmeans.cluster_centers_
        labels = kmeans.labels_

        for local_idx, global_idx in enumerate(active_indices):
            cid = labels[local_idx]
            self.cluster_user_lists[cid].append(global_idx)
            self.cluster_values[cid] += self.task_queue[global_idx] * \
                self.task_value_weights[self.task_prio[global_idx]]

    def _assign_clusters_to_uavs(self):
        """基于距离的贪心聚类-UAV分配。"""
        self.uav_cluster_assignment = {}
        assigned_clusters = set()

        dist_matrix = np.zeros((self.n_agents, len(self.cluster_centers)))
        for i in range(self.n_agents):
            for j in range(len(self.cluster_centers)):
                dist_matrix[i, j] = np.linalg.norm(
                    self.uav_states[i, 0:2] - self.cluster_centers[j])

        n_clusters = len(self.cluster_centers)
        for _ in range(min(self.n_agents, n_clusters)):
            masked = dist_matrix.copy()
            for i in self.uav_cluster_assignment:
                masked[i, :] = np.inf
            for j in assigned_clusters:
                masked[:, j] = np.inf

            flat_idx = np.argmin(masked)
            uav_idx = flat_idx // n_clusters
            cluster_idx = flat_idx % n_clusters

            self.uav_cluster_assignment[uav_idx] = cluster_idx
            assigned_clusters.add(cluster_idx)

    def _check_recluster(self):
        """检查是否需要重新聚类并执行。"""
        if self.fixed_targets:
            return
        need_recluster = False

        # 周期性重新聚类
        if self.step_counter % self.recluster_interval == 0:
            need_recluster = True

        # 事件驱动：聚类任务耗尽
        if not need_recluster:
            for i in range(self.n_agents):
                if i in self.uav_cluster_assignment:
                    cid = self.uav_cluster_assignment[i]
                    if cid < len(self.cluster_user_lists) and self.cluster_user_lists[cid]:
                        remaining = sum(self.task_queue[u] for u in self.cluster_user_lists[cid])
                        if remaining <= 0:
                            need_recluster = True
                            break

        if need_recluster:
            self._compute_clusters()
            self._assign_clusters_to_uavs()

    # 辅助方法
    def _calc_task_value(self, user_idx):
        """计算用户的加权任务价值。"""
        return self.task_queue[user_idx] * self.task_value_weights[self.task_prio[user_idx]]

    def _get_covered_users(self, uav_idx):
        """获取UAV信号范围内的用户。"""
        uav_pos = self.uav_states[uav_idx, 0:2]
        dists = np.linalg.norm(self.user_positions - uav_pos, axis=1)
        return np.where(dists <= self.signal_range)[0]

    def _get_covered_users_sorted(self, uav_idx):
        """获取覆盖用户，按优先级降序、任务量降序排列。"""
        covered = self._get_covered_users(uav_idx)
        if len(covered) == 0:
            return []
        sort_keys = [(-self.task_prio[u], -self.task_queue[u]) for u in covered]
        sorted_indices = sorted(range(len(covered)), key=lambda k: sort_keys[k])
        return covered[sorted_indices]

    def _is_comm_reachable(self, uav_i, uav_j):
        """检查两个UAV是否在通信范围内。"""
        dist = np.linalg.norm(self.uav_states[uav_i, 0:2] - self.uav_states[uav_j, 0:2])
        return dist <= self.comm_range

    def _get_nearest_uav_info(self, uav_idx):
        """获取最近UAV的距离和相对位置。"""
        min_dist = self.max_diagonal
        dx, dy = 0.0, 0.0
        uav_pos = self.uav_states[uav_idx, 0:2]
        for j in range(self.n_agents):
            if j == uav_idx:
                continue
            other_pos = self.uav_states[j, 0:2]
            dist = np.linalg.norm(uav_pos - other_pos)
            if dist < min_dist:
                min_dist = dist
                dx = other_pos[0] - uav_pos[0]
                dy = other_pos[1] - uav_pos[1]
        return min_dist, dx, dy

    def _get_cluster_completion(self, cluster_id):
        """获取聚类的任务完成率。"""
        if cluster_id >= len(self.cluster_user_lists):
            return 1.0
        users = self.cluster_user_lists[cluster_id]
        if not users:
            return 1.0
        original = sum(self.original_task_queue[u] for u in users)
        if original <= 0:
            return 1.0
        remaining = sum(self.task_queue[u] for u in users)
        return 1.0 - remaining / original

    def _get_comm_reachable_uavs(self, uav_idx):
        """获取通信范围内的UAV列表。"""
        reachable = []
        for j in range(self.n_agents):
            if j != uav_idx and self._is_comm_reachable(uav_idx, j):
                reachable.append(j)
        return reachable

    def _schedule_tasks(self, recipients):
        """Gather all requests, allocate locally then forward, and commit once."""
        if self.disable_forwarding:
            recipients = np.arange(self.n_agents)
        coverage = np.array([np.linalg.norm(self.user_positions-self.uav_states[i,:2],axis=1)
                             <= self.signal_range for i in range(self.n_agents)])
        reachable = np.array([[self._is_comm_reachable(i,j) for j in range(self.n_agents)]
                              for i in range(self.n_agents)])
        remaining, executed, ledger = schedule_workload(
            self.task_queue,self.task_prio,coverage,self.uav_states[:,:2],
            self.user_positions,recipients,reachable,
            np.full(self.n_agents,self.max_comp),step=self.step_counter-1)
        stats = np.zeros((self.n_agents,3))
        hp = 0.0
        for item in ledger:
            source, amount = item['collector'],item['amount']
            stats[source,0 if item['stage']=='local' else 1] += amount
            if item['priority']==2:
                stats[source,2] += amount
                hp += amount
        completed = float(executed.sum())
        # Only mutate the environment after the complete ledger has passed checks.
        self.task_queue = remaining
        self.uav_comp_load = executed
        self.last_allocation_ledger = ledger
        self.total_delay += completed * self.step_counter
        self.total_tasks_completed += completed
        self.completed_hp_tasks += hp
        self.uav_step_offloaded = stats[:,:2].sum(axis=1)
        self.uav_total_offloaded += self.uav_step_offloaded
        self.uav_total_executed += executed
        return stats

    # 观测生成
    def _get_observation(self, uav_idx):
        """生成UAV的20维归一化观测向量。"""
        obs = np.zeros(self.observation_dim, dtype=np.float32)

        # 0-1: UAV位置
        obs[0] = self.uav_states[uav_idx, 0] / self.max_x
        obs[1] = self.uav_states[uav_idx, 1] / self.max_y

        # 2: 电量
        obs[2] = self.uav_states[uav_idx, 2] / self.max_battery

        # 3: 速度
        obs[3] = self.uav_states[uav_idx, 3] / self.max_speed

        # 4-5: 航向正弦编码
        heading_rad = np.radians(self.uav_states[uav_idx, 4])
        obs[4] = np.sin(heading_rad)
        obs[5] = np.cos(heading_rad)

        # 6-9: 目标聚类信息
        if uav_idx in self.uav_cluster_assignment:
            cid = self.uav_cluster_assignment[uav_idx]
            target = self.cluster_centers[cid]
            obs[6] = target[0] / self.max_x
            obs[7] = target[1] / self.max_y
            dist = np.linalg.norm(self.uav_states[uav_idx, 0:2] - target)
            obs[8] = min(dist / self.max_diagonal, 1.0)
            obs[9] = min(self.cluster_values[cid] / max(self.max_task_value_normalizer, 1.0), 1.0)

        # 10: 局部区域完成率
        if uav_idx in self.uav_cluster_assignment:
            obs[10] = self._get_cluster_completion(self.uav_cluster_assignment[uav_idx])

        # 11: 全局完成率
        obs[11] = self.global_completion_rate

        # 12-13: 覆盖信息
        covered = self._get_covered_users(uav_idx)
        obs[12] = len(covered) / max(self.n_users, 1)
        if len(covered) > 0:
            covered_value = sum(self._calc_task_value(u) for u in covered)
            obs[13] = min(covered_value / max(self.max_task_value_normalizer, 1.0), 1.0)

        # 14-16: 最近UAV信息
        nearest_dist, dx, dy = self._get_nearest_uav_info(uav_idx)
        obs[14] = min(nearest_dist / self.max_diagonal, 1.0)
        obs[15] = np.clip(dx / self.max_x, -1.0, 1.0)
        obs[16] = np.clip(dy / self.max_y, -1.0, 1.0)

        # 17: 计算负载比
        obs[17] = self.uav_comp_load[uav_idx] / max(self.max_comp, 1.0)

        # 18: 剩余步数比
        obs[18] = self.steps_remaining / max(self.max_steps, 1)

        # 19: 可转发UAV数量
        forwardable = len(self._get_comm_reachable_uavs(uav_idx))
        obs[19] = forwardable / max(self.n_agents - 1, 1)

        return obs

    def _get_all_observations(self):
        """获取所有UAV的观测。"""
        return np.array([self._get_observation(i) for i in range(self.n_agents)])

    # 奖励函数
    def _calc_individual_reward(self, uav_idx, tasks_offloaded, tasks_forwarded,
                                 high_prio_offloaded, boundary_hit, collision):
        """计算单个UAV的个体奖励。"""
        reward = 0.0

        # 1. 导航进展：向分配聚类移动的距离缩减
        if uav_idx in self.uav_cluster_assignment:
            cid = self.uav_cluster_assignment[uav_idx]
            target = self.cluster_centers[cid]
            current_dist = np.linalg.norm(self.uav_states[uav_idx, 0:2] - target)
            prev_dist = self.prev_distance_to_target[uav_idx]
            progress = (prev_dist - current_dist) / self.max_diagonal
            reward += 10.0 * progress

            # 到达信号范围内的接近奖励
            if current_dist <= self.signal_range:
                reward += 3.0

        # 2. 任务完成奖励
        reward += 0.5 * tasks_offloaded
        reward += 0.3 * tasks_forwarded
        reward += 0.5 * high_prio_offloaded  # 高优先级额外奖励

        # 3. 碰撞惩罚
        if collision:
            reward -= 5.0

        # 4. 越界惩罚
        if boundary_hit:
            reward -= 3.0

        # 5. 低电量惩罚
        if self.uav_states[uav_idx, 2] < 0.15 * self.max_battery:
            reward -= 2.0

        # 6. 空闲惩罚：无覆盖且无任务处理
        covered = self._get_covered_users(uav_idx)
        if len(covered) == 0 and tasks_offloaded == 0:
            reward -= 0.5

        return reward

    def _execution_fairness(self):
        work = self.uav_total_executed
        denominator = self.n_agents * np.sum(work ** 2)
        # No service should not earn a perfect fairness reward.
        return float(np.sum(work) ** 2 / denominator) if denominator > 0 else 0.0

    def _calc_global_reward(self):
        """计算共享全局奖励。"""
        reward = 0.0

        # 1. 全局完成率进展
        completion_delta = self.global_completion_rate - self.prev_global_completion
        reward += 50.0 * completion_delta

        # 2. 覆盖率：活跃用户被至少一个UAV覆盖的比例
        active_users = np.where(self.task_queue > 0)[0]
        if len(active_users) > 0:
            covered_set = set()
            for i in range(self.n_agents):
                covered = self._get_covered_users(i)
                for u in covered:
                    if self.task_queue[u] > 0:
                        covered_set.add(u)
            coverage = len(covered_set) / len(active_users)
            reward += 5.0 * coverage

        # Reward and evaluation use cumulative work executed at each recipient.
        reward += 3.0 * self._execution_fairness()

        return reward

    # 核心方法: reset / step
    def reset(self):
        """重置环境，开始新回合。"""
        self._init_tasks()
        self._init_uav_states()

        self.last_allocation_ledger = []
        self.step_counter = 0
        self.steps_remaining = self.max_steps
        self.global_completion_rate = 0.0
        self.prev_global_completion = 0.0
        self.uav_comp_load = np.zeros(self.n_agents)
        self.uav_total_executed = np.zeros(self.n_agents)
        self.uav_total_offloaded = np.zeros(self.n_agents)
        self.uav_step_offloaded = np.zeros(self.n_agents)
        self.prev_distance_to_target = np.zeros(self.n_agents)
        self.uav_flight_distance = np.zeros(self.n_agents)

        # 延迟和高优先级追踪
        self.total_delay = 0.0
        self.total_tasks_completed = 0
        self.total_hp_tasks = float(np.sum(self.task_queue[self.task_prio == 2]))
        self.completed_hp_tasks = 0

        # 计算初始聚类和分配
        self._compute_clusters()
        self._assign_clusters_to_uavs()

        # 设置初始目标距离
        for i in range(self.n_agents):
            if i in self.uav_cluster_assignment:
                cid = self.uav_cluster_assignment[i]
                self.prev_distance_to_target[i] = np.linalg.norm(
                    self.uav_states[i, 0:2] - self.cluster_centers[cid])

        return self._get_all_observations()

    def _validate_actions(self, actions):
        # Reject malformed actions before movement or queue mutation.
        actions = np.asarray(actions,dtype=float)
        if actions.shape != (self.n_agents,3) or not np.isfinite(actions).all():
            raise ValueError('actions must be a finite (n_agents, 3) array')
        if ((actions[:,0] != np.floor(actions[:,0])).any() or
            (actions[:,0] < 0).any() or (actions[:,0] >= self.trajectory_action_dim).any() or
            (actions[:,1] < 0).any() or (actions[:,1] > 1).any() or
            (actions[:,2] != np.floor(actions[:,2])).any() or
            (actions[:,2] < 0).any() or (actions[:,2] >= self.n_agents).any()):
            raise ValueError('action outside heading, speed or recipient bounds')
        return actions

    def _resolve_speed(self, index, speed):
        return speed

    def _consume_mobility(self, index, speed):
        cost = self.battery_consume_base + speed * self.battery_consume_speed
        self.uav_states[index,2] = max(0.0,self.uav_states[index,2]-cost)

    def step(self, actions):
        """
        执行一步环境交互。

        参数:
            actions: 每个UAV的 [方向索引(int 0-11), 速度值(float 0-1), 卸载索引(int 0-n-1)] 列表

        返回:
            observations: np.array (n_agents, observation_dim)
            rewards: np.array (n_agents,) -- 个体奖励
            done: bool
            info: dict
        """
        actions = self._validate_actions(actions)
        self.step_counter += 1
        self.steps_remaining -= 1

        # 保存上一步状态用于奖励塑形
        self.prev_global_completion = self.global_completion_rate
        for i in range(self.n_agents):
            if i in self.uav_cluster_assignment:
                cid = self.uav_cluster_assignment[i]
                self.prev_distance_to_target[i] = np.linalg.norm(
                    self.uav_states[i, 0:2] - self.cluster_centers[cid])
            else:
                self.prev_distance_to_target[i] = 0.0

        # 重置每步追踪
        self.uav_comp_load = np.zeros(self.n_agents)
        self.uav_step_offloaded = np.zeros(self.n_agents)

        # 阶段1：移动
        boundary_flags = np.zeros(self.n_agents, dtype=bool)
        collision_flags = np.zeros(self.n_agents, dtype=bool)

        offload_idxs = []

        for i in range(self.n_agents):
            direction_idx = int(actions[i][0])
            speed_value = float(actions[i][1])
            offload_idxs.append(int(actions[i][2]))

            angle_deg = direction_idx * 30.0
            actual_speed = self._resolve_speed(i, self.min_speed + speed_value * (self.max_speed - self.min_speed))

            angle_rad = np.radians(angle_deg)
            dx = actual_speed * np.cos(angle_rad) * getattr(self,'slot_seconds',1.0)
            dy = actual_speed * np.sin(angle_rad) * getattr(self,'slot_seconds',1.0)

            new_x = self.uav_states[i, 0] + dx
            new_y = self.uav_states[i, 1] + dy

            # 边界检查（软裁剪）
            if new_x < 0 or new_x > self.max_x or new_y < 0 or new_y > self.max_y:
                boundary_flags[i] = True
            new_x = np.clip(new_x, 0.0, self.max_x)
            new_y = np.clip(new_y, 0.0, self.max_y)

            # 记录飞行距离
            old_x, old_y = self.uav_states[i, 0], self.uav_states[i, 1]
            self.uav_flight_distance[i] += np.sqrt((new_x - old_x)**2 + (new_y - old_y)**2)

            self.uav_states[i, 0] = new_x
            self.uav_states[i, 1] = new_y
            self.uav_states[i, 3] = actual_speed
            self.uav_states[i, 4] = angle_deg

            # 电量消耗（与速度成正比）
            self._consume_mobility(i,actual_speed)

        # 碰撞检测（所有UAV移动后）
        for i in range(self.n_agents):
            for j in range(i + 1, self.n_agents):
                dist = np.linalg.norm(self.uav_states[i, 0:2] - self.uav_states[j, 0:2])
                if dist < self.min_distance:
                    collision_flags[i] = True
                    collision_flags[j] = True

        # All local requests finish before any forwarding request is allocated.
        offload_stats = self._schedule_tasks(offload_idxs)

        # 阶段3：更新全局指标
        total_original = np.sum(self.original_task_queue)
        total_remaining = np.sum(self.task_queue)
        if total_original > 0:
            self.global_completion_rate = 1.0 - total_remaining / total_original
        else:
            self.global_completion_rate = 1.0

        # 阶段4：重新聚类
        self._check_recluster()

        # 阶段5：计算奖励
        rewards = np.zeros(self.n_agents)
        global_reward = self._calc_global_reward()

        for i in range(self.n_agents):
            tasks_off, tasks_fwd, high_off = offload_stats[i]
            individual = self._calc_individual_reward(
                i, tasks_off, tasks_fwd, high_off,
                boundary_flags[i], collision_flags[i])
            rewards[i] = self.alpha * individual + (1.0 - self.alpha) * global_reward
        
        rewards = truncated_normal((self.n_agents,), mean=rewards, std=self.noise_std, threshold=2.0, rng=self.noise_rng)

        # 阶段6：生成观测
        observations = self._get_all_observations()

        # 终止条件
        done = ((total_remaining <= 0) and not getattr(self,'continuous_arrivals',False)) or (self.steps_remaining <= 0)

        # 计算新增指标
        # 平均延迟
        avg_delay = self.total_delay / max(self.total_tasks_completed, 1)
        # 高优先级完成率
        hp_completion = self.completed_hp_tasks / max(self.total_hp_tasks, 1)
        # 平均能耗（每UAV消耗的电量）
        energy_consumed = self.max_battery - self.uav_states[:, 2]
        avg_energy = np.mean(energy_consumed)
        # 负载均衡（Jain公平性指数）
        load_balance = self._execution_fairness()

        info = {
            'global_completion_rate': self.global_completion_rate,
            'total_remaining': total_remaining,
            'total_offloaded': np.sum(self.uav_step_offloaded),
            'forward_count': sum(s[1] for s in offload_stats),
            'high_prio_offloaded': sum(s[2] for s in offload_stats),
            'uav_offloaded': self.uav_step_offloaded.copy(),
            'uav_positions': self.uav_states[:, 0:2].copy(),
            'cluster_centers': self.cluster_centers.copy() if self.cluster_centers is not None else None,
            'avg_delay': avg_delay,
            'hp_completion': hp_completion,
            'avg_energy': avg_energy,
            'load_balance': load_balance,
            'uav_executed': self.uav_comp_load.copy(),
            'uav_total_executed': self.uav_total_executed.copy(),
            'allocation_ledger': [item.copy() for item in self.last_allocation_ledger],
        }

        return observations, rewards, done, info
