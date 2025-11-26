import numpy as np
import matplotlib.pyplot as plt
import os
import pickle
from tic_tac_toe import TicTacToeEnv
from q_learning_agent import QLearningAgent
from double_q_learning_agent import DoubleQLearningAgent
from target_q_learning_agent import TargetQLearningAgent

class ExperienceReplayBuffer:
    def __init__(self, capacity=10000):
        """经验回放缓冲区
        
        Args:
            capacity: 缓冲区容量
        """
        self.capacity = capacity
        self.buffer = []
    
    def add(self, experience):
        """添加经验到缓冲区
        
        Args:
            experience: 元组 (state, action, reward, next_state, done)
        """
        if len(self.buffer) >= self.capacity:
            self.buffer.pop(0)
        self.buffer.append(experience)
    
    def sample(self, batch_size):
        """从缓冲区随机采样一批经验
        
        Args:
            batch_size: 采样批次大小
            
        Returns:
            采样的经验批次
        """
        if len(self.buffer) < batch_size:
            return []
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        return [self.buffer[i] for i in indices]
    
    def size(self):
        """获取缓冲区当前大小"""
        return len(self.buffer)

class PrioritizedExperienceReplayBuffer:
    """基于 SumTree 的优先经验回放实现（Proportional Prioritization）。

    API 兼容：add(experience, td_error=None), sample(batch_size) -> (experiences, indices, weights),
    update_priorities(indices, td_errors), size()

    说明：indices 返回的是 data 索引（0..n-1），与 update_priorities 接受的索引对应。
    """
    def __init__(self, capacity=10000, alpha=0.6, beta=0.4, beta_increment=0.001, eps=1e-6, td_clip=1e3):
        self.capacity = int(capacity)
        # SumTree 所需的数组大小: 2 * capacity - 1
        self.tree_size = 2 * self.capacity - 1
        self.tree = np.zeros(self.tree_size, dtype=float)  # 存放优先级和值的树结构
        self.data = [None] * self.capacity
        self.write = 0
        self.n_entries = 0

        self.alpha = alpha
        self.beta = beta
        self.beta_increment = beta_increment
        self.eps = eps
        # 用于在更新优先级时剪切 TD error，避免极端值
        self.td_clip = float(td_clip)

    # -------- SumTree helper methods --------
    def _propagate(self, idx, change):
        """自下而上更新父节点的累积和"""
        parent = (idx - 1) // 2
        while parent >= 0:
            self.tree[parent] += change
            if parent == 0:
                break
            parent = (parent - 1) // 2

    def _retrieve(self, idx, s):
        """从节点 idx 开始根据和值 s 找到对应的叶节点索引"""
        left = 2 * idx + 1
        right = left + 1
        # 如果到达叶节点
        if left >= self.tree_size:
            return idx
        if s <= self.tree[left]:
            return self._retrieve(left, s)
        else:
            return self._retrieve(right, s - self.tree[left])

    def _leaf_index_to_data_index(self, leaf_idx):
        # 叶子节点对应的数据索引
        data_idx = leaf_idx - (self.capacity - 1)
        return data_idx

    def total_priority(self):
        return float(self.tree[0])

    # -------- Public API --------
    def add(self, experience, td_error=None):
        """添加经验并根据 td_error 设置优先级。若未提供 td_error，使用当前最大优先级."""
        # 计算优先级 p
        if td_error is None:
            # 使用当前叶子节点中的最大优先级作为新样本的优先级（确保新样本有机会被采样）
            if self.n_entries > 0:
                # 叶子区间
                leaf_start = self.capacity - 1
                leaf_end = leaf_start + self.n_entries
                max_p = float(np.max(self.tree[leaf_start:leaf_end]))
                if max_p <= 0:
                    max_p = 1.0
            else:
                max_p = 1.0
            p = max_p
        else:
            # 剪切 TD error，防止极端值
            td = float(td_error)
            td = max(min(td, self.td_clip), -self.td_clip)
            p = (abs(td) + self.eps) ** self.alpha

        # 写入 data
        self.data[self.write] = experience
        # 树叶节点对应索引
        leaf_idx = self.write + (self.capacity - 1)
        # 更新树
        change = p - self.tree[leaf_idx]
        self.tree[leaf_idx] = p
        self._propagate(leaf_idx, change)

        # 移动写指针
        self.write = (self.write + 1) % self.capacity
        self.n_entries = min(self.n_entries + 1, self.capacity)

    def sample(self, batch_size):
        """按优先级采样返回 (experiences, indices, weights)

        indices: data 索引列表（0..n_entries-1）
        weights: importance-sampling 权重（未归一化，训练端可按 max 归一化）
        """
        buffer_size = self.n_entries
        if buffer_size == 0:
            return [], [], np.array([])
        if buffer_size < batch_size:
            # 允许带放回采样以满足 batch_size
            batch_size = batch_size

        experiences = []
        indices = []
        priorities = []

        total = self.total_priority()
        if total <= 0:
            # 所有优先级为0时退化为均匀采样
            idxs = np.random.choice(buffer_size, batch_size, replace=True)
            for di in idxs:
                experiences.append(self.data[di])
                indices.append(int(di))
                priorities.append(1.0)
        else:
            # 分段采样（segment proportional sampling）
            segment = total / batch_size
            for i in range(batch_size):
                a = segment * i
                b = segment * (i + 1)
                s = np.random.uniform(a, b)
                leaf_idx = self._retrieve(0, s)
                data_idx = self._leaf_index_to_data_index(leaf_idx)
                # 对于尚未写入的 data_idx（可能发生在部分填充时），如果索引越界则随机换一个已存在索引
                if data_idx >= self.n_entries:
                    data_idx = np.random.randint(0, self.n_entries)
                    leaf_idx = data_idx + (self.capacity - 1)
                experiences.append(self.data[data_idx])
                indices.append(int(data_idx))
                priorities.append(self.tree[leaf_idx])

        # 计算 importance sampling weights
        priorities = np.array(priorities, dtype=float)
        probs = priorities / (total + 1e-12)
        weights = (buffer_size * probs) ** (-self.beta)
        weights = np.array(weights, dtype=float)

        # 更新 beta
        self.beta = min(1.0, self.beta + self.beta_increment)

        return experiences, indices, weights

    def update_priorities(self, indices, td_errors):
        """根据新的TD误差更新对应 data 索引的优先级
        indices 对应的是 data 索引（0..capacity-1 或当前 n_entries）
        """
        for data_idx, td in zip(indices, td_errors):
            # 可能传入 numpy 类型，强转为 python float
            td_val = float(td)
            td_val = max(min(td_val, self.td_clip), -self.td_clip)
            p = (abs(td_val) + self.eps) ** self.alpha
            leaf_idx = int(data_idx) + (self.capacity - 1)
            if leaf_idx < 0 or leaf_idx >= self.tree_size:
                # 忽略越界索引（健壮性保护）
                continue
            change = p - self.tree[leaf_idx]
            self.tree[leaf_idx] = p
            self._propagate(leaf_idx, change)

    def size(self):
        return int(self.n_entries)

# 新增：兼容不同 agent 类型的 Q 表大小查询函数
def get_q_table_size(agent):
    """返回 agent 的 Q 表状态数量，兼容多种 agent 实现。
    优先使用 agent 提供的 get_q_table_size 方法，否则尝试检查常见属性。
    """
    # 如果 agent 自带方法，直接使用
    if hasattr(agent, 'get_q_table_size') and callable(getattr(agent, 'get_q_table_size')):
        try:
            return agent.get_q_table_size()
        except Exception:
            pass

    # Double Q: q_table1 / q_table2
    try:
        if hasattr(agent, 'q_table1') and hasattr(agent, 'q_table2'):
            keys = set()
            if isinstance(agent.q_table1, dict):
                keys |= set(agent.q_table1.keys())
            if isinstance(agent.q_table2, dict):
                keys |= set(agent.q_table2.keys())
            return len(keys)
    except Exception:
        pass

    # Target Q: q_table and target_q_table
    try:
        if hasattr(agent, 'q_table') and hasattr(agent, 'target_q_table'):
            keys = set()
            if isinstance(agent.q_table, dict):
                keys |= set(agent.q_table.keys())
            if isinstance(agent.target_q_table, dict):
                keys |= set(agent.target_q_table.keys())
            return len(keys)
    except Exception:
        pass

    # 普通 QLearningAgent: q_table
    try:
        if hasattr(agent, 'q_table') and isinstance(agent.q_table, dict):
            return len(agent.q_table)
    except Exception:
        pass

    # 无法确定则返回0
    return 0

def validate_tic_tac_toe(agent_x, agent_o, episodes=50):
    """
    验证智能体在不进行探索的情况下的性能
    
    Args:
        agent_x: X玩家智能体
        agent_o: O玩家智能体
        episodes: 验证的回合数
    
    Returns:
        dict: 验证结果统计
    """
    # 使用与训练相同的环境类
    from tic_tac_toe import TicTacToeEnv
    env = TicTacToeEnv()
    stats = {
        'x_wins': 0,
        'o_wins': 0,
        'draws': 0
    }

    # 保存原始的epsilon值，用于验证后恢复
    original_epsilon_x = getattr(agent_x, 'epsilon', None)
    original_epsilon_o = getattr(agent_o, 'epsilon', None)

    # 设置为测试模式，不进行探索
    if original_epsilon_x is not None:
        agent_x.epsilon = 0.0
    if original_epsilon_o is not None:
        agent_o.epsilon = 0.0

    # 交替先手以避免验证偏向某一方
    for ep in range(episodes):
        first_player = 1 if ep % 2 == 0 else -1
        state = env.reset(first_player=first_player)
        done = False
        while not done:
            current_player = env.current_player
            state_key = env.state_to_key(state)
            valid_actions = env.get_valid_actions()
            # 选择动作（无探索）
            if current_player == 1:
                action = agent_x.choose_action(state_key, valid_actions, env)
            else:
                action = agent_o.choose_action(state_key, valid_actions, env)
            # 执行动作，保持与训练中 env.step 返回一致的接口
            next_state, reward, done, info = env.step(action)
            state = next_state
        # 记录结果
        winner = info.get('winner') if isinstance(info, dict) else env.get_winner()
        if winner == 1:
            stats['x_wins'] += 1
        elif winner == -1:
            stats['o_wins'] += 1
        else:
            stats['draws'] += 1

    # 恢复原始探索率
    if original_epsilon_x is not None:
        agent_x.epsilon = original_epsilon_x
    if original_epsilon_o is not None:
        agent_o.epsilon = original_epsilon_o

    return stats

def train_tic_tac_toe(
    episodes=50000,
    learning_rate=0.1,
    discount_factor=0.95,
    initial_epsilon=1.0,
    min_epsilon=0.01,
    epsilon_decay=0.9995,
    batch_size=64,
    replay_buffer_capacity=20000,
    save_interval=1000,
    model_dir="./demo_tic-tac-toe/models",
    alternate_starter=True,  # 是否交替先手
    use_prioritized_replay=True,  # 是否使用优先经验回放
    prioritized_replay_alpha=0.6,  # 优先级权重参数
    prioritized_replay_beta=0.4,  # 重要性采样参数
    prioritized_replay_beta_increment=0.001,  # beta增量
    prioritized_replay_td_clip=10.0,  # TD error 剪切阈值（用于优先回放）
    learning_rate_decay=False,  # 是否使用学习率衰减
    learning_rate_decay_factor=0.9999,  # 学习率衰减因子
    learning_rate_min=0.001,  # 最小学习率（用于学习率衰减的下界）
    use_double_q_learning=False,  # 是否使用Double Q-Learning
    use_target_q_table=False,  # 是否使用Target Q表
    target_update_frequency=100,  # Target Q表更新频率
    use_boltzmann=False,  # 是否使用Boltzmann探索
    temperature=1.0,  # Boltzmann温度参数
    temperature_decay=False,  # 是否衰减温度
    temperature_decay_factor=0.9999,  # 温度衰减因子
    min_temperature=0.1,  # 最小温度值
    early_stopping=False,  # 是否启用早停机制
    early_stopping_patience=100,  # 早停的耐心值
    validation_interval=100,  # 验证间隔
    validation_episodes=50,  # 每次验证的回合数
    use_shared_agent=True  # 是否使用单一共享智能体进行自对弈（self-play）
):
    """
训练井字棋智能体
    
Args:
        episodes: 训练回合数
        learning_rate: 学习率
        discount_factor: 折扣因子
        initial_epsilon: 初始探索率
        min_epsilon: 最小探索率
        epsilon_decay: 探索率衰减因子
        batch_size: 经验回放批次大小
        replay_buffer_capacity: 回放缓冲区容量
        save_interval: 模型保存间隔
        model_dir: 模型保存目录
        alternate_starter: 是否交替先手
        use_prioritized_replay: 是否使用优先经验回放
        prioritized_replay_alpha: 优先级权重参数
        prioritized_replay_beta: 重要性采样参数
        prioritized_replay_beta_increment: beta增量
        prioritized_replay_eps: 小的正数，防止优先级为0
        learning_rate_decay: 是否使用学习率衰减
        learning_rate_min: 最小学习率
        learning_rate_decay_factor: 学习率衰减因子
        use_double_q_learning: 是否使用Double Q-Learning算法
    use_target_q_table: 是否使用Target Q表
    target_update_frequency: Target Q表更新频率
    use_boltzmann: 是否使用Boltzmann探索代替ε-greedy
    temperature: Boltzmann探索的温度参数（温度越高，探索越多）
    temperature_decay: 是否衰减温度参数
    temperature_decay_factor: 温度衰减因子
    min_temperature: 最小温度值
    early_stopping: 是否启用早停机制
    early_stopping_patience: 早停的耐心值（连续多少次验证没有改进后停止）
    validation_interval: 验证间隔（每多少回合进行一次验证）
    validation_episodes: 每次验证的回合数
    """
    # 强制互斥 Double-Q 与 Target-Q，避免不一致的分支
    if use_double_q_learning and use_target_q_table:
        print("Warning: both use_double_q_learning and use_target_q_table are True. Disabling use_target_q_table to avoid conflicts.")
        use_target_q_table = False

    # 创建环境
    env = TicTacToeEnv()
    
    # 记录训练指标
    stats = {
        'wins_x': [],
        'wins_o': [],
        'draws': [],
        'q_table_size_x': [],
        'q_table_size_o': [],
        'epsilon_x': [],
        'epsilon_o': [],
        'learning_rate_x': [],
        'learning_rate_o': [],
        # 初始化先手统计列表，确保在使用前有默认值
        'first_player_x_wins': [0],
        'first_player_o_wins': [0],
        'first_player_x_draws': [0],
        'first_player_o_draws': [0]
    }
    
    # 早停机制相关变量
    if early_stopping:
        stats['validation_score'] = []
        stats['validation_episode'] = []
        best_score = -float('inf')
        no_improvement_count = 0
    
    # 创建两个智能体（玩家1和玩家2）
    if use_double_q_learning:
        agent_x = DoubleQLearningAgent(
            player=1,
            learning_rate=learning_rate,
            discount_factor=discount_factor,
            epsilon=initial_epsilon,
            use_boltzmann=use_boltzmann,
            temperature=temperature
        )
        agent_o = DoubleQLearningAgent(
            player=-1,
            learning_rate=learning_rate,
            discount_factor=discount_factor,
            epsilon=initial_epsilon,
            use_boltzmann=use_boltzmann,
            temperature=temperature
        )
    elif use_target_q_table:
        agent_x = TargetQLearningAgent(
            player=1,
            learning_rate=learning_rate,
            discount_factor=discount_factor,
            epsilon=initial_epsilon,
            target_update_frequency=target_update_frequency,
            use_boltzmann=use_boltzmann,
            temperature=temperature
        )
        agent_o = TargetQLearningAgent(
            player=-1,
            learning_rate=learning_rate,
            discount_factor=discount_factor,
            epsilon=initial_epsilon,
            target_update_frequency=target_update_frequency,
            use_boltzmann=use_boltzmann,
            temperature=temperature
        )
    else:
        agent_x = QLearningAgent(
            player=1,
            learning_rate=learning_rate,
            discount_factor=discount_factor,
            epsilon=initial_epsilon,
            use_boltzmann=use_boltzmann,
            temperature=temperature
        )
        agent_o = QLearningAgent(
            player=-1,
            learning_rate=learning_rate,
            discount_factor=discount_factor,
            epsilon=initial_epsilon,
            use_boltzmann=use_boltzmann,
            temperature=temperature
        )

    # 如果启用共享智能体（self-play），用单个智能体替代两个独立智能体
    if use_shared_agent:
        if use_double_q_learning:
            shared_agent = DoubleQLearningAgent(
                player=1,
                learning_rate=learning_rate,
                discount_factor=discount_factor,
                epsilon=initial_epsilon,
                use_boltzmann=use_boltzmann,
                temperature=temperature
            )
        elif use_target_q_table:
            shared_agent = TargetQLearningAgent(
                player=1,
                learning_rate=learning_rate,
                discount_factor=discount_factor,
                epsilon=initial_epsilon,
                target_update_frequency=target_update_frequency,
                use_boltzmann=use_boltzmann,
                temperature=temperature
            )
        else:
            shared_agent = QLearningAgent(
                player=1,
                learning_rate=learning_rate,
                discount_factor=discount_factor,
                epsilon=initial_epsilon,
                use_boltzmann=use_boltzmann,
                temperature=temperature
            )
        agent_x = shared_agent
        agent_o = shared_agent

    # 创建经验回放缓冲区（支持共享缓冲区以便于自对弈）
    if use_prioritized_replay:
        if use_shared_agent:
            shared_buffer = PrioritizedExperienceReplayBuffer(
                capacity=replay_buffer_capacity,
                alpha=prioritized_replay_alpha,
                beta=prioritized_replay_beta,
                beta_increment=prioritized_replay_beta_increment,
                td_clip=prioritized_replay_td_clip
            )
            buffer_x = shared_buffer
            buffer_o = shared_buffer
        else:
            buffer_x = PrioritizedExperienceReplayBuffer(
                capacity=replay_buffer_capacity,
                alpha=prioritized_replay_alpha,
                beta=prioritized_replay_beta,
                beta_increment=prioritized_replay_beta_increment,
                td_clip=prioritized_replay_td_clip
            )
            buffer_o = PrioritizedExperienceReplayBuffer(
                capacity=replay_buffer_capacity,
                alpha=prioritized_replay_alpha,
                beta=prioritized_replay_beta,
                beta_increment=prioritized_replay_beta_increment,
                td_clip=prioritized_replay_td_clip
            )
    else:
        if use_shared_agent:
            shared_buffer = ExperienceReplayBuffer(capacity=replay_buffer_capacity)
            buffer_x = shared_buffer
            buffer_o = shared_buffer
        else:
            buffer_x = ExperienceReplayBuffer(capacity=replay_buffer_capacity)
            buffer_o = ExperienceReplayBuffer(capacity=replay_buffer_capacity)

    # 如果缓冲区是同一个对象（shared buffer），记住以避免对同一批样本重复采样/更新
    shared_buffer_used = (buffer_x is buffer_o)

    # Helper: when using a shared agent we present the state from the acting player's perspective
    def _get_state_key_for_player(state_arr, perspective_player):
        if use_shared_agent:
            arr = np.array(state_arr)
            # multiply so that perspective player always appears as 1
            rel = arr * int(perspective_player)
            return env.state_to_key(rel)
        return env.state_to_key(state_arr)

    print(f"开始训练 {episodes} 回合...")
    
    # 累积统计（确保在进入主循环前初始化，避免 UnboundLocalError）
    wins_x_total = 0
    wins_o_total = 0
    draws_total = 0
    
    for episode in range(1, episodes + 1):
        # 重置游戏
        # 如果启用交替先手，根据回合数决定谁先行动
        if alternate_starter:
            first_player = 1 if episode % 2 == 1 else -1
            state = env.reset(first_player=first_player)
        else:
            state = env.reset()
        # 根据是否使用共享智能体，构建相对于先手玩家的状态键
        state_key = _get_state_key_for_player(state, env.current_player)
        episode_done = False
        
        # 记录本回合的先手玩家
        current_first_player = env.current_player
        
        # 记录回合中的经验
        episode_experiences_x = []
        episode_experiences_o = []
        
        # 回合循环
        while not episode_done:
            current_player = env.current_player
            valid_actions = env.get_valid_actions()
            # 选择动作
            if current_player == 1:
                agent = agent_x
                action = agent.choose_action(state_key, valid_actions, env)
            else:
                agent = agent_o
                action = agent.choose_action(state_key, valid_actions, env)
            
            # 执行动作
            next_state, reward, done, info = env.step(action)
            # next_state_key 也应当以当前执行动作的玩家为视角（注意 env.step 已切换 current_player）
            next_state_key = _get_state_key_for_player(next_state, current_player)
            
            # 保存经验
            experience = (state_key, action, reward, next_state_key, done)
            if use_prioritized_replay:
                # 计算初始TD误差用于设置优先级
                if current_player == 1:
                    action_index = agent_x.action_to_index(action)
                    
                    if use_double_q_learning:
                        # Double Q-Learning的TD误差计算
                        # 随机选择使用Q1或Q2进行预测
                        if np.random.random() < 0.5:
                            # 使用Q1
                            if state_key in agent_x.q_table1:
                                current_q = agent_x.q_table1[state_key][action_index]
                            else:
                                current_q = 0
                            
                            if done:
                                target_q = reward
                            else:
                                # 使用Q1选择动作，Q2评估
                                if next_state_key in agent_x.q_table1:
                                    valid_indices = agent_x._get_valid_indices_from_state(next_state_key)
                                    if len(valid_indices) > 0:
                                        q1_values = agent_x.q_table1[next_state_key][valid_indices]
                                        max_q1_index = np.argmax(q1_values)
                                        best_action_index = valid_indices[max_q1_index]
                                        # 确保Q2已初始化
                                        if next_state_key not in agent_x.q_table2:
                                            agent_x.q_table2[next_state_key] = np.zeros(9)
                                        next_max_q = agent_x.q_table2[next_state_key][best_action_index]
                                    else:
                                        next_max_q = 0
                                else:
                                    next_max_q = 0
                                target_q = reward + agent_x.discount_factor * next_max_q
                        else:
                            # 使用Q2
                            if state_key in agent_x.q_table2:
                                current_q = agent_x.q_table2[state_key][action_index]
                            else:
                                current_q = 0
                            
                            if done:
                                target_q = reward
                            else:
                                # 使用Q2选择动作，Q1评估
                                if next_state_key in agent_x.q_table2:
                                    valid_indices = agent_x._get_valid_indices_from_state(next_state_key)
                                    if len(valid_indices) > 0:
                                        q2_values = agent_x.q_table2[next_state_key][valid_indices]
                                        max_q2_index = np.argmax(q2_values)
                                        best_action_index = valid_indices[max_q2_index]
                                        # 确保Q1已初始化
                                        if next_state_key not in agent_x.q_table1:
                                            agent_x.q_table1[next_state_key] = np.zeros(9)
                                        next_max_q = agent_x.q_table1[next_state_key][best_action_index]
                                    else:
                                        next_max_q = 0
                                else:
                                    next_max_q = 0
                                target_q = reward + agent_x.discount_factor * next_max_q
                    else:
                        # 普通Q-Learning的TD误差计算
                        if state_key in agent_x.q_table:
                            current_q = agent_x.q_table[state_key][action_index]
                        else:
                            current_q = 0
                        if done:
                            target_q = reward
                        else:
                            # 获取下一个状态的最大Q值
                            if next_state_key in agent_x.q_table:
                                valid_indices = agent_x._get_valid_indices_from_state(next_state_key)
                                if len(valid_indices) > 0:
                                    next_max_q = np.max(agent_x.q_table[next_state_key][valid_indices])
                                else:
                                    next_max_q = 0
                            else:
                                next_max_q = 0
                            target_q = reward + agent_x.discount_factor * next_max_q
                    td_error = target_q - current_q
                    buffer_x.add(experience, td_error)
                    episode_experiences_x.append(experience)
                else:
                    action_index = agent_o.action_to_index(action)
                    
                    if use_double_q_learning:
                        # Double Q-Learning的TD误差计算
                        # 随机选择使用Q1或Q2进行预测
                        if np.random.random() < 0.5:
                            # 使用Q1
                            if state_key in agent_o.q_table1:
                                current_q = agent_o.q_table1[state_key][action_index]
                            else:
                                current_q = 0
                            
                            if done:
                                target_q = reward
                            else:
                                # 使用Q1选择动作，Q2评估
                                if next_state_key in agent_o.q_table1:
                                    valid_indices = agent_o._get_valid_indices_from_state(next_state_key)
                                    if len(valid_indices) > 0:
                                        q1_values = agent_o.q_table1[next_state_key][valid_indices]
                                        max_q1_index = np.argmax(q1_values)
                                        best_action_index = valid_indices[max_q1_index]
                                        # 确保Q2已初始化
                                        if next_state_key not in agent_o.q_table2:
                                            agent_o.q_table2[next_state_key] = np.zeros(9)
                                        next_max_q = agent_o.q_table2[next_state_key][best_action_index]
                                    else:
                                        next_max_q = 0
                                else:
                                    next_max_q = 0
                                target_q = reward + agent_o.discount_factor * next_max_q
                        else:
                            # 使用Q2
                            if state_key in agent_o.q_table2:
                                current_q = agent_o.q_table2[state_key][action_index]
                            else:
                                current_q = 0
                            
                            if done:
                                target_q = reward
                            else:
                                # 使用Q2选择动作，Q1评估
                                if next_state_key in agent_o.q_table2:
                                    valid_indices = agent_o._get_valid_indices_from_state(next_state_key)
                                    if len(valid_indices) > 0:
                                        q2_values = agent_o.q_table2[next_state_key][valid_indices]
                                        max_q2_index = np.argmax(q2_values)
                                        best_action_index = valid_indices[max_q2_index]
                                        # 确保Q1已初始化
                                        if next_state_key not in agent_o.q_table1:
                                            agent_o.q_table1[next_state_key] = np.zeros(9)
                                        next_max_q = agent_o.q_table1[next_state_key][best_action_index]
                                    else:
                                        next_max_q = 0
                                else:
                                    next_max_q = 0
                                target_q = reward + agent_o.discount_factor * next_max_q
                    else:
                        # 普通Q-Learning的TD误差计算
                        if state_key in agent_o.q_table:
                            current_q = agent_o.q_table[state_key][action_index]
                        else:
                            current_q = 0
                        if done:
                            target_q = reward
                        else:
                            # 获取下一个状态的最大Q值
                            if next_state_key in agent_o.q_table:
                                valid_indices = agent_o._get_valid_indices_from_state(next_state_key)
                                if len(valid_indices) > 0:
                                    next_max_q = np.max(agent_o.q_table[next_state_key][valid_indices])
                                else:
                                    next_max_q = 0
                            else:
                                next_max_q = 0
                            target_q = reward + agent_o.discount_factor * next_max_q
                    td_error = target_q - current_q
                    buffer_o.add(experience, td_error)
                    episode_experiences_o.append(experience)
            else:
                # 普通经验回放
                if current_player == 1:
                    buffer_x.add(experience)
                    episode_experiences_x.append(experience)
                else:
                    buffer_o.add(experience)
                    episode_experiences_o.append(experience)

            # 立即使用单步在线学习以增强学习信号（如果 agent 实现了 learn）
            try:
                if hasattr(agent, 'learn') and callable(getattr(agent, 'learn')):
                    agent.learn(state_key, action, reward, next_state_key, done)
            except Exception:
                pass

            # 更新状态
            state_key = next_state_key
            episode_done = done

            # 每步执行一次经验回放学习（在线+离线混合），可加速收敛
            try:
                if use_prioritized_replay:
                    # 玩家X
                    if buffer_x.size() >= batch_size:
                        experiences, indices, weights = buffer_x.sample(batch_size)
                        weights = np.array(weights, dtype=float)
                        if weights.size > 0:
                            max_w = weights.max()
                            if max_w > 0:
                                weights = weights / (max_w + 1e-8)
                        td_errors = []
                        for i, exp in enumerate(experiences):
                            s_key, action, reward, ns_key, done_flag = exp
                            a_idx = agent_x.action_to_index(action)
                            if use_double_q_learning:
                                if np.random.random() < 0.5:
                                    current_q = agent_x.get_q_value(s_key, a_idx, q_table=1)
                                    if done_flag:
                                        target_q = reward
                                    else:
                                        if ns_key in agent_x.q_table1:
                                            valid_indices = agent_x._get_valid_indices_from_state(ns_key)
                                            if len(valid_indices) > 0:
                                                q1_vals = agent_x.q_table1[ns_key][valid_indices]
                                                max_q1_index = np.argmax(q1_vals)
                                                best_action_index = valid_indices[max_q1_index]
                                                if ns_key not in agent_x.q_table2:
                                                    agent_x.q_table2[ns_key] = np.zeros(9)
                                                next_max_q = agent_x.q_table2[ns_key][best_action_index]
                                            else:
                                                next_max_q = 0
                                        else:
                                            next_max_q = 0
                                        target_q = reward + agent_x.discount_factor * next_max_q
                                    td = target_q - current_q
                                    weighted_lr = agent_x.learning_rate * weights[i]
                                    if s_key not in agent_x.q_table1:
                                        agent_x.q_table1[s_key] = np.zeros(9)
                                    agent_x.q_table1[s_key][a_idx] += weighted_lr * td
                                else:
                                    current_q = agent_x.get_q_value(s_key, a_idx, q_table=2)
                                    if done_flag:
                                        target_q = reward
                                    else:
                                        if ns_key in agent_x.q_table2:
                                            valid_indices = agent_x._get_valid_indices_from_state(ns_key)
                                            if len(valid_indices) > 0:
                                                q2_vals = agent_x.q_table2[ns_key][valid_indices]
                                                max_q2_index = np.argmax(q2_vals)
                                                best_action_index = valid_indices[max_q2_index]
                                                if ns_key not in agent_x.q_table1:
                                                    agent_x.q_table1[ns_key] = np.zeros(9)
                                                next_max_q = agent_x.q_table1[ns_key][best_action_index]
                                            else:
                                                next_max_q = 0
                                        else:
                                            next_max_q = 0
                                        target_q = reward + agent_x.discount_factor * next_max_q
                                    td = target_q - current_q
                                    weighted_lr = agent_x.learning_rate * weights[i]
                                    if s_key not in agent_x.q_table2:
                                        agent_x.q_table2[s_key] = np.zeros(9)
                                    agent_x.q_table2[s_key][a_idx] += weighted_lr * td
                            else:
                                current_q = agent_x.get_q_value(s_key, a_idx)
                                if done_flag:
                                    target_q = reward
                                else:
                                    if ns_key in agent_x.q_table:
                                        valid_indices = agent_x._get_valid_indices_from_state(ns_key)
                                        if len(valid_indices) > 0:
                                            next_max_q = np.max(agent_x.q_table[ns_key][valid_indices])
                                        else:
                                            next_max_q = 0
                                    else:
                                        next_max_q = 0
                                    target_q = reward + agent_x.discount_factor * next_max_q
                                td = target_q - current_q
                                weighted_lr = agent_x.learning_rate * weights[i]
                                if s_key not in agent_x.q_table:
                                    agent_x.q_table[s_key] = np.zeros(9)
                                agent_x.q_table[s_key][a_idx] += weighted_lr * td
                            td_errors.append(td)
                        buffer_x.update_priorities(indices, td_errors)
                        try:
                            recent_td_errors_x.extend([abs(e) for e in td_errors])
                            if weights.size > 0:
                                weight_stats_x.append((float(np.min(weights)), float(np.mean(weights)), float(np.max(weights))))
                        except Exception:
                            pass
                    # 玩家O
                    if (not shared_buffer_used) and (buffer_o.size() >= batch_size):
                        experiences, indices, weights = buffer_o.sample(batch_size)
                        weights = np.array(weights, dtype=float)
                        if weights.size > 0:
                            max_w = weights.max()
                            if max_w > 0:
                                weights = weights / (max_w + 1e-8)
                        td_errors = []
                        for i, exp in enumerate(experiences):
                            s_key, action, reward, ns_key, done_flag = exp
                            a_idx = agent_o.action_to_index(action)
                            if use_double_q_learning:
                                if np.random.random() < 0.5:
                                    current_q = agent_o.get_q_value(s_key, a_idx, q_table=1)
                                    if done_flag:
                                        target_q = reward
                                    else:
                                        if ns_key in agent_o.q_table1:
                                            valid_indices = agent_o._get_valid_indices_from_state(ns_key)
                                            if len(valid_indices) > 0:
                                                q1_vals = agent_o.q_table1[ns_key][valid_indices]
                                                max_q1_index = np.argmax(q1_vals)
                                                best_action_index = valid_indices[max_q1_index]
                                                if ns_key not in agent_o.q_table2:
                                                    agent_o.q_table2[ns_key] = np.zeros(9)
                                                next_max_q = agent_o.q_table2[ns_key][best_action_index]
                                            else:
                                                next_max_q = 0
                                        else:
                                            next_max_q = 0
                                        target_q = reward + agent_o.discount_factor * next_max_q
                                    td = target_q - current_q
                                    weighted_lr = agent_o.learning_rate * weights[i]
                                    if s_key not in agent_o.q_table1:
                                        agent_o.q_table1[s_key] = np.zeros(9)
                                    agent_o.q_table1[s_key][a_idx] += weighted_lr * td
                                else:
                                    current_q = agent_o.get_q_value(s_key, a_idx, q_table=2)
                                    if done_flag:
                                        target_q = reward
                                    else:
                                        if ns_key in agent_o.q_table2:
                                            valid_indices = agent_o._get_valid_indices_from_state(ns_key)
                                            if len(valid_indices) > 0:
                                                q2_vals = agent_o.q_table2[ns_key][valid_indices]
                                                max_q2_index = np.argmax(q2_vals)
                                                best_action_index = valid_indices[max_q2_index]
                                                if ns_key not in agent_o.q_table1:
                                                    agent_o.q_table1[ns_key] = np.zeros(9)
                                                next_max_q = agent_o.q_table1[ns_key][best_action_index]
                                            else:
                                                next_max_q = 0
                                        else:
                                            next_max_q = 0
                                        target_q = reward + agent_o.discount_factor * next_max_q
                                    td = target_q - current_q
                                    weighted_lr = agent_o.learning_rate * weights[i]
                                    if s_key not in agent_o.q_table2:
                                        agent_o.q_table2[s_key] = np.zeros(9)
                                    agent_o.q_table2[s_key][a_idx] += weighted_lr * td
                            else:
                                current_q = agent_o.get_q_value(s_key, a_idx)
                                if done_flag:
                                    target_q = reward
                                else:
                                    if ns_key in agent_o.q_table:
                                        valid_indices = agent_o._get_valid_indices_from_state(ns_key)
                                        if len(valid_indices) > 0:
                                            next_max_q = np.max(agent_o.q_table[ns_key][valid_indices])
                                        else:
                                            next_max_q = 0
                                    else:
                                        next_max_q = 0
                                    target_q = reward + agent_o.discount_factor * next_max_q
                                td = target_q - current_q
                                weighted_lr = agent_o.learning_rate * weights[i]
                                if s_key not in agent_o.q_table:
                                    agent_o.q_table[s_key] = np.zeros(9)
                                agent_o.q_table[s_key][a_idx] += weighted_lr * td
                            td_errors.append(td)
                        buffer_o.update_priorities(indices, td_errors)
                        try:
                            recent_td_errors_o.extend([abs(e) for e in td_errors])
                            if weights.size > 0:
                                weight_stats_o.append((float(np.min(weights)), float(np.mean(weights)), float(np.max(weights))))
                        except Exception:
                            pass
                else:
                    # 普通经验回放：每步采样并学习
                    if buffer_x.size() >= batch_size:
                        batch = buffer_x.sample(batch_size)
                        for exp in batch:
                            s_key, action, reward, ns_key, done_flag = exp
                            agent_x.learn(s_key, action, reward, ns_key, done_flag)
                    if (not shared_buffer_used) and (buffer_o.size() >= batch_size):
                        batch = buffer_o.sample(batch_size)
                        for exp in batch:
                            s_key, action, reward, ns_key, done_flag = exp
                            agent_o.learn(s_key, action, reward, ns_key, done_flag)
            except Exception:
                # 保持健壮性，任何错误都不应中断训练主循环
                pass
        # 处理游戏结果
        winner = info['winner']
        if winner == 1:
            wins_x_total += 1
            # 记录先手胜场
            if current_first_player == 1:
                stats['first_player_x_wins'][-1] += 1
        elif winner == -1:
            wins_o_total += 1
            # 记录先手胜场
            if current_first_player == -1:
                stats['first_player_o_wins'][-1] += 1
        else:
            draws_total += 1
            # 记录先手平局
            if current_first_player == 1:
                stats['first_player_x_draws'][-1] += 1
            else:
                stats['first_player_o_draws'][-1] += 1
        
        # 经验回放学习
        # 为玩家X采样并学习
        if buffer_x.size() >= batch_size:
            if use_prioritized_replay:
                # 优先经验回放返回 (experiences, indices, weights)
                experiences, indices, weights = buffer_x.sample(batch_size)
                # 确保为 numpy array 并归一化到 max=1，避免将 lr 过度缩放
                weights = np.array(weights, dtype=float)
                if weights.size > 0:
                    max_w = weights.max()
                    if max_w > 0:
                        weights = weights / (max_w + 1e-8)
                # 对于优先经验回放，我们需要计算TD误差并更新优先级
                td_errors = []
                for i, exp in enumerate(experiences):
                    state_key, action, reward, next_state_key, done = exp
                    action_index = agent_x.action_to_index(action)
                    
                    if use_double_q_learning:
                        # Double Q-Learning的TD误差计算
                        # 随机选择更新Q1或Q2
                        if np.random.random() < 0.5:
                            # 更新Q1
                            current_q = agent_x.get_q_value(state_key, action_index, q_table=1)
                            
                            if done:
                                target_q = reward
                            else:
                                # 使用Q1选择动作，Q2评估
                                if next_state_key in agent_x.q_table1:
                                    valid_indices = agent_x._get_valid_indices_from_state(next_state_key)
                                    if len(valid_indices) > 0:
                                        q1_values = agent_x.q_table1[next_state_key][valid_indices]
                                        max_q1_index = np.argmax(q1_values)
                                        best_action_index = valid_indices[max_q1_index]
                                        if next_state_key not in agent_x.q_table2:
                                            agent_x.q_table2[next_state_key] = np.zeros(9)
                                        next_max_q = agent_x.q_table2[next_state_key][best_action_index]
                                    else:
                                        next_max_q = 0
                                else:
                                    next_max_q = 0
                                target_q = reward + agent_x.discount_factor * next_max_q
                            

                            td_error = target_q - current_q
                            weighted_lr = agent_x.learning_rate * weights[i]
                        
                            # 更新Q1
                            if state_key not in agent_x.q_table1:
                                agent_x.q_table1[state_key] = np.zeros(9)
                            agent_x.q_table1[state_key][action_index] += weighted_lr * td_error
                        else:
                            # 更新Q2
                            current_q = agent_x.get_q_value(state_key, action_index, q_table=2)
                            
                            if done:
                                target_q = reward
                            else:
                                # 使用Q2选择动作，Q1评估
                                if next_state_key in agent_x.q_table2:
                                    valid_indices = agent_x._get_valid_indices_from_state(next_state_key)
                                    if len(valid_indices) > 0:
                                        q2_values = agent_x.q_table2[next_state_key][valid_indices]
                                        max_q2_index = np.argmax(q2_values)
                                        best_action_index = valid_indices[max_q2_index]
                                        if next_state_key not in agent_x.q_table1:
                                            agent_x.q_table1[next_state_key] = np.zeros(9)
                                        next_max_q = agent_x.q_table1[next_state_key][best_action_index]
                                    else:
                                        next_max_q = 0
                                else:
                                    next_max_q = 0
                                target_q = reward + agent_x.discount_factor * next_max_q
                            

                            td_error = target_q - current_q
                            weighted_lr = agent_x.learning_rate * weights[i]
                            
                            # 更新Q2
                            if state_key not in agent_x.q_table2:
                                agent_x.q_table2[state_key] = np.zeros(9)
                            agent_x.q_table2[state_key][action_index] += weighted_lr * td_error
                    else:
                        # 普通Q-Learning的TD误差计算
                        current_q = agent_x.get_q_value(state_key, action_index)
                        if done:
                            target_q = reward
                        else:
                            # 获取下一个状态的最大Q值
                            if next_state_key in agent_x.q_table:
                                valid_indices = agent_x._get_valid_indices_from_state(next_state_key)
                                if len(valid_indices) > 0:
                                    next_max_q = np.max(agent_x.q_table[next_state_key][valid_indices])
                                else:
                                    next_max_q = 0
                            else:
                                next_max_q = 0
                            target_q = reward + agent_x.discount_factor * next_max_q
                        td_error = target_q - current_q
                        weighted_lr = agent_x.learning_rate * weights[i]
                        # 更新Q值
                        if state_key not in agent_x.q_table:
                            agent_x.q_table[state_key] = np.zeros(9)
                        agent_x.q_table[state_key][action_index] += weighted_lr * td_error
                    

                    td_errors.append(td_error)
                # 更新优先级
                buffer_x.update_priorities(indices, td_errors)
                # 记录最近的 TD error 和权重统计
                try:
                    recent_td_errors_x.extend([abs(e) for e in td_errors])
                    if 'weights' in locals() and len(weights) > 0:
                        weight_stats_x.append((float(np.min(weights)), float(np.mean(weights)), float(np.max(weights))))
                except Exception:
                    pass
            else:
                # 普通经验回放
                batch = buffer_x.sample(batch_size)
                for exp in batch:
                    state_key, action, reward, next_state_key, done = exp
                    agent_x.learn(state_key, action, reward, next_state_key, done)
        
        # 为玩家O采样并学习
        if (not shared_buffer_used) and buffer_o.size() >= batch_size:
            if use_prioritized_replay:
                experiences, indices, weights = buffer_o.sample(batch_size)
                weights = np.array(weights, dtype=float)
                if weights.size > 0:
                    max_w = weights.max()
                    if max_w > 0:
                        weights = weights / (max_w + 1e-8)
                td_errors = []
                for i, exp in enumerate(experiences):
                    state_key, action, reward, next_state_key, done = exp
                    action_index = agent_o.action_to_index(action)
                    
                    if use_double_q_learning:
                        # Double Q-Learning的TD误差计算
                        # 随机选择更新Q1或Q2
                        if np.random.random() < 0.5:
                            # 更新Q1
                            current_q = agent_o.get_q_value(state_key, action_index, q_table=1)
                            
                            if done:
                                target_q = reward
                            else:
                                # 使用Q1选择动作，Q2评估
                                if next_state_key in agent_o.q_table1:
                                    valid_indices = agent_o._get_valid_indices_from_state(next_state_key)
                                    if len(valid_indices) > 0:
                                        q1_values = agent_o.q_table1[next_state_key][valid_indices]
                                        max_q1_index = np.argmax(q1_values)
                                        best_action_index = valid_indices[max_q1_index]
                                        if next_state_key not in agent_o.q_table2:
                                            agent_o.q_table2[next_state_key] = np.zeros(9)
                                        next_max_q = agent_o.q_table2[next_state_key][best_action_index]
                                    else:
                                        next_max_q = 0
                                else:
                                    next_max_q = 0
                                target_q = reward + agent_o.discount_factor * next_max_q
                            

                            td_error = target_q - current_q
                            weighted_lr = agent_o.learning_rate * weights[i]
                        
                            # 更新Q1
                            if state_key not in agent_o.q_table1:
                                agent_o.q_table1[state_key] = np.zeros(9)
                            agent_o.q_table1[state_key][action_index] += weighted_lr * td_error
                        else:
                            # 更新Q2
                            current_q = agent_o.get_q_value(state_key, action_index, q_table=2)
                            
                            if done:
                                target_q = reward
                            else:
                                # 使用Q2选择动作，Q1评估
                                if next_state_key in agent_o.q_table2:
                                    valid_indices = agent_o._get_valid_indices_from_state(next_state_key)
                                    if len(valid_indices) > 0:
                                        q2_values = agent_o.q_table2[next_state_key][valid_indices]
                                        max_q2_index = np.argmax(q2_values)
                                        best_action_index = valid_indices[max_q2_index]
                                        if next_state_key not in agent_o.q_table1:
                                            agent_o.q_table1[next_state_key] = np.zeros(9)
                                        next_max_q = agent_o.q_table1[next_state_key][best_action_index]
                                    else:
                                        next_max_q = 0
                                else:
                                    next_max_q = 0
                                target_q = reward + agent_o.discount_factor * next_max_q
                            

                            td_error = target_q - current_q
                            weighted_lr = agent_o.learning_rate * weights[i]
                            
                            # 更新Q2
                            if state_key not in agent_o.q_table2:
                                agent_o.q_table2[state_key] = np.zeros(9)
                            agent_o.q_table2[state_key][action_index] += weighted_lr * td_error
                    else:
                        # 普通Q-Learning的TD误差计算
                        current_q = agent_o.get_q_value(state_key, action_index)
                        if done:
                            target_q = reward
                        else:
                            # 获取下一个状态的最大Q值
                            if next_state_key in agent_o.q_table:
                                valid_indices = agent_o._get_valid_indices_from_state(next_state_key)
                                if len(valid_indices) > 0:
                                    next_max_q = np.max(agent_o.q_table[next_state_key][valid_indices])
                                else:
                                    next_max_q = 0
                            else:
                                next_max_q = 0
                            target_q = reward + agent_o.discount_factor * next_max_q
                        td_error = target_q - current_q
                        weighted_lr = agent_o.learning_rate * weights[i]
                        if state_key not in agent_o.q_table:
                            agent_o.q_table[state_key] = np.zeros(9)
                        agent_o.q_table[state_key][action_index] += weighted_lr * td_error
                    

                    td_errors.append(td_error)
                buffer_o.update_priorities(indices, td_errors)
                try:
                    recent_td_errors_o.extend([abs(e) for e in td_errors])
                    if weights.size > 0:
                        weight_stats_o.append((float(np.min(weights)), float(np.mean(weights)), float(np.max(weights))))
                except Exception:
                    pass
            else:
                batch = buffer_o.sample(batch_size)
                for exp in batch:
                    state_key, action, reward, next_state_key, done = exp
                    agent_o.learn(state_key, action, reward, next_state_key, done)
        
        # 更新探索率
        agent_x.epsilon = max(min_epsilon, agent_x.epsilon * epsilon_decay)
        agent_o.epsilon = max(min_epsilon, agent_o.epsilon * epsilon_decay)
        
        # Boltzmann温度衰减
        if use_boltzmann and temperature_decay:
            agent_x.temperature = max(min_temperature, agent_x.temperature * temperature_decay_factor)
            agent_o.temperature = max(min_temperature, agent_o.temperature * temperature_decay_factor)
        
        # 学习率衰减
        if learning_rate_decay:
            agent_x.learning_rate = max(learning_rate_min, agent_x.learning_rate * learning_rate_decay_factor)
            agent_o.learning_rate = max(learning_rate_min, agent_o.learning_rate * learning_rate_decay_factor)
        
        # 每100回合记录统计数据
        if episode % 100 == 0:
            stats['wins_x'].append(wins_x_total / 100)
            stats['wins_o'].append(wins_o_total / 100)
            stats['draws'].append(draws_total / 100)
            stats['q_table_size_x'].append(get_q_table_size(agent_x))
            stats['q_table_size_o'].append(get_q_table_size(agent_o))
            stats['epsilon_x'].append(agent_x.epsilon)
            stats['epsilon_o'].append(agent_o.epsilon)
            stats['learning_rate_x'].append(agent_x.learning_rate)
            stats['learning_rate_o'].append(agent_o.learning_rate)
            
            # 记录温度参数（如果使用Boltzmann探索）
            if use_boltzmann:
                if episode == 100:
                    stats['temperature_x'] = [agent_x.temperature]
                    stats['temperature_o'] = [agent_o.temperature]
                else:
                    stats['temperature_x'].append(agent_x.temperature)
                    stats['temperature_o'].append(agent_o.temperature)
            
            # 初始化先手统计计数器
            if episode == 100:
                stats['first_player_x_wins'] = [0]
                stats['first_player_o_wins'] = [0]
                stats['first_player_x_draws'] = [0]
                stats['first_player_o_draws'] = [0]
            else:
                stats['first_player_x_wins'].append(0)
                stats['first_player_o_wins'].append(0)
                stats['first_player_x_draws'].append(0)
                stats['first_player_o_draws'].append(0)
            
            print(f"回合 {episode}/{episodes}:")
            print(f"  玩家X胜率: {wins_x_total/100:.2f}, 玩家O胜率: {wins_o_total/100:.2f}, 和局率: {draws_total/100:.2f}")
            print(f"  Q表大小 - X: {get_q_table_size(agent_x)}, O: {get_q_table_size(agent_o)}")
            print(f"  探索率 - X: {agent_x.epsilon:.4f}, O: {agent_o.epsilon:.4f}")

            # 调试输出：buffer sizes, recent td error 和权重统计，示例Q值
            try:
                bx, bo = buffer_x.size(), buffer_o.size()
                print(f"  Buffer sizes - X: {bx}, O: {bo}")
            except Exception:
                pass
            try:
                if len(recent_td_errors_x) > 0:
                    arr = np.array(recent_td_errors_x[-500:])
                    print(f"  X TD error (abs) - mean:{arr.mean():.4f} min:{arr.min():.4f} max:{arr.max():.4f}")
                if len(recent_td_errors_o) > 0:
                    arr = np.array(recent_td_errors_o[-500:])
                    print(f"  O TD error (abs) - mean:{arr.mean():.4f} min:{arr.min():.4f} max:{arr.max():.4f}")
            except Exception:
                pass
            try:
                if len(weight_stats_x) > 0:
                    wm = np.array(weight_stats_x[-20:])
                    print(f"  X weights recent - min_mean_max: {wm[:,0].mean():.4f}, {wm[:,1].mean():.4f}, {wm[:,2].mean():.4f}")
                if len(weight_stats_o) > 0:
                    wm = np.array(weight_stats_o[-20:])
                    print(f"  O weights recent - min_mean_max: {wm[:,0].mean():.4f}, {wm[:,1].mean():.4f}, {wm[:,2].mean():.4f}")
            except Exception:
                pass
            try:
                print('  Sample Q X:', sample_q_summary(agent_x, n=3))
                print('  Sample Q O:', sample_q_summary(agent_o, n=3))
            except Exception:
                pass
            
            # 重置计数器
            wins_x_total = 0
            wins_o_total = 0
            draws_total = 0
        
        # 保存过程模型
        if episode % save_interval == 0:
            os.makedirs(model_dir, exist_ok=True)
            # 保存X玩家模型
            model_path_x = os.path.join(model_dir, f'agent_x_episode_{episode}.pkl')
            with open(model_path_x, 'wb') as f:
                pickle.dump(agent_x, f)
            # 保存O玩家模型
            model_path_o = os.path.join(model_dir, f'agent_o_episode_{episode}.pkl')
            with open(model_path_o, 'wb') as f:
                pickle.dump(agent_o, f)
            print(f"回合 {episode}: 模型已保存到 {model_dir}")
        
        # 早停机制验证
        if early_stopping and episode % validation_interval == 0 and episode > 0:
            # 进行验证
            validation_stats = validate_tic_tac_toe(agent_x, agent_o, validation_episodes)
            
            # 计算验证分数（X玩家胜率 + 0.5*平局率）
            validation_score = (validation_stats['x_wins'] + 0.5 * validation_stats['draws']) / validation_episodes
            
            # 记录验证结果
            stats['validation_score'].append(validation_score)
            stats['validation_episode'].append(episode)
            
            print(f"验证回合 {episode}: X胜利={validation_stats['x_wins']}, O胜利={validation_stats['o_wins']}, ")
            print(f"平局={validation_stats['draws']}, 分数={validation_score:.3f}")
            
            # 检查是否有改进
            if validation_score > best_score:
                best_score = validation_score
                no_improvement_count = 0
                # 保存最佳模型
                best_model_dir = os.path.join(model_dir, 'best')
                os.makedirs(best_model_dir, exist_ok=True)
                
                best_model_path_x = os.path.join(best_model_dir, f'agent_x_best_episode_{episode}.pkl')
                with open(best_model_path_x, 'wb') as f:
                    pickle.dump(agent_x, f)
                
                best_model_path_o = os.path.join(best_model_dir, f'agent_o_best_episode_{episode}.pkl')
                with open(best_model_path_o, 'wb') as f:
                    pickle.dump(agent_o, f)
                
                print(f"新的最佳模型已保存，分数 {validation_score:.3f}")
            else:
                no_improvement_count += 1
                print(f"已连续 {no_improvement_count} 次验证无改进")
            
            # 检查是否需要早停
            if no_improvement_count >= early_stopping_patience:
                print(f"早停机制触发，已训练 {episode} 回合")
                break
    
    # 训练结束后保存最终模型
    os.makedirs(model_dir, exist_ok=True)
    model_path_x = os.path.join(model_dir, 'agent_x_final.pkl')
    with open(model_path_x, 'wb') as f:
        pickle.dump(agent_x, f)
    model_path_o = os.path.join(model_dir, 'agent_o_final.pkl')
    with open(model_path_o, 'wb') as f:
        pickle.dump(agent_o, f)
    
    # 如果使用早停，保存早停信息
    if early_stopping:
        stats['early_stopped'] = episode < episodes
        stats['best_episode'] = stats['validation_episode'][-1 - no_improvement_count] if stats['validation_episode'] else episodes
        stats['best_score'] = best_score
        print(f"训练{'提前' if stats['early_stopped'] else ''}完成！最佳回合: {stats['best_episode']}, 最佳分数: {stats['best_score']:.3f}")
    else:
        print("训练完成！")
    
    return agent_x, agent_o, stats

def plot_training_stats(stats):
    save_path="./demo_tic-tac-toe/logs"
    if os.path.exists(save_path) is False:
        os.makedirs(save_path)
    """绘制训练统计图表
    
    Args:
        stats: 训练统计数据
    """
    # 检查是否有先手统计数据
    has_first_player_stats = 'first_player_x_wins' in stats and len(stats['first_player_x_wins']) > 0
    
    # 根据是否有先手统计数据调整图表布局
    figsize = (15, 14) if has_first_player_stats else (15, 10)
    n_rows = 4 if has_first_player_stats else 3
    
    plt.figure(figsize=figsize)
    
    # 绘制胜率曲线
    plt.subplot(n_rows, 1, 1)
    plt.plot(stats['wins_x'], label='Player X Wins')
    plt.plot(stats['wins_o'], label='Player O Wins')
    plt.plot(stats['draws'], label='Draws')
    plt.title('Win Rates Over Time')
    plt.xlabel('100 Episodes')
    plt.ylabel('Rate')
    plt.legend()
    plt.grid(True)
    
    # 绘制Q表大小曲线
    plt.subplot(n_rows, 1, 2)
    plt.plot(stats['q_table_size_x'], label='Player X Q-Table Size')
    plt.plot(stats['q_table_size_o'], label='Player O Q-Table Size')
    plt.title('Q-Table Size Over Time')
    plt.xlabel('100 Episodes')
    plt.ylabel('Number of States')
    plt.legend()
    plt.grid(True)
    
    # 绘制探索率曲线
    plt.subplot(n_rows, 1, 3)
    plt.plot(stats['epsilon_x'], label='Player X Epsilon')
    plt.plot(stats['epsilon_o'], label='Player O Epsilon')
    plt.title('Epsilon Decay Over Time')
    plt.xlabel('100 Episodes')
    plt.ylabel('Epsilon')
    plt.legend()
    plt.grid(True)
    
    # 如果有先手统计数据，添加先手影响分析图表
    if has_first_player_stats:
        plt.subplot(n_rows, 1, 4)
        # 计算先手胜率（每100回合有50次作为先手的机会）
        first_player_x_win_rate = [x/50 for x in stats['first_player_x_wins']]
        first_player_o_win_rate = [o/50 for o in stats['first_player_o_wins']]
        first_player_x_draw_rate = [x/50 for x in stats['first_player_x_draws']]
        first_player_o_draw_rate = [o/50 for o in stats['first_player_o_draws']]
        
        plt.plot(first_player_x_win_rate, label='X as First Player (Win)')
        plt.plot(first_player_o_win_rate, label='O as First Player (Win)')
        plt.plot(first_player_x_draw_rate, '--', label='X as First Player (Draw)')
        plt.plot(first_player_o_draw_rate, '--', label='O as First Player (Draw)')
        plt.title('First Player Advantage Analysis')
        plt.xlabel('100 Episodes')
        plt.ylabel('Rate')
        plt.legend()
        plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_path,'training_stats.png'))
    plt.close()
    print("训练统计图表已保存到 training_stats.png")

def sample_q_summary(agent, n=3):
    """返回 agent 中少量 Q 状态的摘要（用于快速调试）。"""
    summaries = []
    try:
        # 优先使用常见属性
        tables = []
        if hasattr(agent, 'q_table') and isinstance(agent.q_table, dict):
            tables.append(('q_table', agent.q_table))
        if hasattr(agent, 'q_table1') and isinstance(agent.q_table1, dict):
            tables.append(('q_table1', agent.q_table1))
        if hasattr(agent, 'q_table2') and isinstance(agent.q_table2, dict):
            tables.append(('q_table2', agent.q_table2))
        if hasattr(agent, 'target_q_table') and isinstance(agent.target_q_table, dict):
            tables.append(('target_q_table', agent.target_q_table))

        for name, table in tables:
            if len(summaries) >= n:
                break
            keys = list(table.keys())
            if len(keys) == 0:
                continue
            # 随机采样几个 key
            sample_keys = keys[:min(len(keys), n - len(summaries))]
            for k in sample_keys:
                vals = np.array(table[k])
                summaries.append(f"{name}:{str(k)[:8]} max={vals.max():.3f} mean={vals.mean():.3f} min={vals.min():.3f}")
        if len(summaries) == 0:
            summaries.append('no q entries')
    except Exception as e:
        summaries = [f'error:{e}']
    return summaries

if __name__ == "__main__":
    # 设置随机种子以确保可重复性
    np.random.seed(42)
    
    # 训练参数 - 调整为更稳定的默认值以便快速迭代和更好收敛
    params = {
        'episodes': 20000,
        'learning_rate': 0.1,
        'discount_factor': 0.98,
        'initial_epsilon': 1.0,
        'min_epsilon': 0.01,
        'epsilon_decay': 0.9995,
        'batch_size': 32,
        'replay_buffer_capacity': 5000,
        'save_interval': 2000,
        'model_dir': './demo_tic-tac-toe/models',
        'alternate_starter': True,
        'use_prioritized_replay': False,
        'prioritized_replay_alpha': 0.5,
        'prioritized_replay_beta': 0.4,
        'prioritized_replay_beta_increment': 0.0005,
        'learning_rate_decay': True,
        'learning_rate_min': 0.001,
        'learning_rate_decay_factor': 0.99995,
        'use_double_q_learning': False,
        'use_target_q_table': False,
        'target_update_frequency': 200,
        'use_boltzmann': False,
        'temperature': 0.5,
        'temperature_decay': False,
        'temperature_decay_factor': 0.9999,
        'min_temperature': 0.1,
        'early_stopping': True,
        'early_stopping_patience': 50,
        'validation_interval': 200,
        'validation_episodes': 100
    }
    
    # 开始训练
    agent_x, agent_o, stats = train_tic_tac_toe(**params)
    
    # 绘制训练统计
    try:
        plot_training_stats(stats)
    except Exception as e:
        print(f"绘制统计图表时出错: {e}")
        print("跳过图表绘制")