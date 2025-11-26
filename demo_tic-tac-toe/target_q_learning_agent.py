import numpy as np

class TargetQLearningAgent:
    """
    带target Q表的Q学习智能体
    使用单独的target Q表来计算目标值，定期更新target Q表以平滑训练过程
    """
    def __init__(self, player=1, learning_rate=0.1, discount_factor=0.9, epsilon=0.1, target_update_frequency=100, use_boltzmann=False, temperature=1.0):
        """
        初始化智能体
        
        Args:
            player: 玩家标识，1表示X，-1表示O
            learning_rate: 学习率
            discount_factor: 折扣因子
            epsilon: 探索率
            target_update_frequency: target Q表更新频率
            use_boltzmann: 是否使用Boltzmann探索
            temperature: Boltzmann探索的温度参数（温度越高，探索越多）
        """
        self.player = player
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.target_update_frequency = target_update_frequency
        self.use_boltzmann = use_boltzmann
        self.temperature = temperature
        
        # 主Q表，用于选择动作和更新
        self.q_table = {}
        # Target Q表，用于计算目标值，更新频率较低
        self.target_q_table = {}
        
        # 更新计数器
        self.update_count = 0
    
    def action_to_index(self, action):
        """
        将棋盘位置动作转换为索引
        
        Args:
            action: 棋盘位置，如(0,0), (0,1)等
            
        Returns:
            0-8的整数索引
        """
        row, col = action
        return row * 3 + col
    
    def index_to_action(self, index):
        """
        将索引转换为棋盘位置动作
        
        Args:
            index: 0-8的整数索引
            
        Returns:
            棋盘位置元组，如(0,0), (0,1)等
        """
        row = index // 3
        col = index % 3
        return (row, col)
    
    def _state_key_to_array(self, state_key):
        """
        将状态键转换为numpy数组
        
        Args:
            state_key: 表示棋盘状态的元组
            
        Returns:
            numpy数组形式的棋盘状态
        """
        return np.array(state_key).reshape(3, 3)
    
    def _get_valid_indices_from_state(self, state_key):
        """
        从状态键中获取所有有效动作的索引
        
        Args:
            state_key: 表示棋盘状态的元组
            
        Returns:
            有效动作索引的列表
        """
        state_array = self._state_key_to_array(state_key)
        # 找到所有空位（值为0）
        empty_indices = np.where(state_array == 0)
        # 转换为扁平索引
        valid_indices = [empty_indices[0][i] * 3 + empty_indices[1][i] for i in range(len(empty_indices[0]))]
        return valid_indices
    
    def get_q_value(self, state_key, action_or_index, q_table=None):
        """
        获取给定状态和动作的Q值（兼容action元组或动作索引）

        Args:
            state_key: 表示棋盘状态的元组
            action_or_index: 可以是动作元组( i, j )或动作索引0-8
            q_table: 可选，'target'或'target_q_table'指定从target表读取，否则从主q_table读取

        Returns:
            Q值（float）
        """
        # 支持传入动作索引或动作元组
        if isinstance(action_or_index, int):
            action_index = action_or_index
        else:
            action_index = self.action_to_index(action_or_index)

        # 选择要查询的表
        if q_table in ('target', 'target_q_table'):
            table = self.target_q_table
        else:
            table = self.q_table

        if state_key not in table:
            return 0

        return table[state_key][action_index]

    def get_q_table_size(self):
        """返回主表和target表中所有状态的并集大小（兼容性工具）"""
        keys = set()
        try:
            if isinstance(self.q_table, dict):
                keys |= set(self.q_table.keys())
            if isinstance(self.target_q_table, dict):
                keys |= set(self.target_q_table.keys())
        except Exception:
            pass
        return len(keys)
    
    def choose_action(self, state_key, valid_actions=None, env=None, training=True):
        """
        选择动作（支持ε-greedy和Boltzmann探索）
        
        Args:
            state_key: 表示棋盘状态的元组
            valid_actions: 可选，有效动作列表
            env: 游戏环境对象
            training: 是否处于训练模式
            
        Returns:
            选择的动作（棋盘位置元组）
        """
        # 如果没有提供有效动作，从状态中计算
        if valid_actions is None:
            valid_actions = [self.index_to_action(idx) for idx in self._get_valid_indices_from_state(state_key)]
        
        # 转换有效动作到索引列表
        valid_indices = [self.action_to_index(action) for action in valid_actions]
        
        # 确保状态在Q表中初始化
        if state_key not in self.q_table:
            self.q_table[state_key] = np.zeros(9)
        
        if training:
            # 根据设置的探索策略选择动作
            if self.use_boltzmann:
                # Boltzmann探索：基于softmax概率分布选择动作
                # 获取有效动作的Q值
                q_values = self.q_table[state_key][valid_indices]
                
                # 计算softmax概率
                # 防止数值溢出，减去最大值进行归一化
                exp_values = np.exp((q_values - np.max(q_values)) / max(self.temperature, 1e-10))
                probabilities = exp_values / np.sum(exp_values)
                
                # 根据概率分布选择动作
                chosen_valid_index = np.random.choice(len(valid_actions), p=probabilities)
                return valid_actions[chosen_valid_index]
            else:
                # ε-greedy策略
                if np.random.random() < self.epsilon:
                    # 随机选择一个有效动作
                    return valid_actions[np.random.choice(len(valid_actions))]
                else:
                    # 利用：选择Q值最高的动作
                    # 获取有效动作的Q值
                    q_values = self.q_table[state_key][valid_indices]
                    # 找到最大Q值的索引
                    max_indices = np.where(q_values == np.max(q_values))[0]
                    # 如果有多个最大值，随机选择一个
                    chosen_index = valid_indices[max_indices[np.random.choice(len(max_indices))]]
                    return self.index_to_action(chosen_index)
        else:
            # 测试模式：只选择最优动作
            # 获取有效动作的Q值
            q_values = self.q_table[state_key][valid_indices]
            # 找到最大Q值的索引
            max_indices = np.where(q_values == np.max(q_values))[0]
            # 如果有多个最大值，随机选择一个
            chosen_index = valid_indices[max_indices[np.random.choice(len(max_indices))]]
            return self.index_to_action(chosen_index)
    
    def learn(self, state_key, action, reward, next_state_key, done, env=None):
        """
        使用经验更新Q表
        
        Args:
            state_key: 当前状态
            action: 执行的动作
            reward: 获得的奖励
            next_state_key: 下一个状态
            done: 游戏是否结束
            env: 环境对象（可选，保持接口兼容性）
        """
        action_index = self.action_to_index(action)
        
        # 初始化Q表中的状态
        if state_key not in self.q_table:
            self.q_table[state_key] = np.zeros(9)
        
        # 初始化Target Q表中的状态
        if state_key not in self.target_q_table:
            self.target_q_table[state_key] = np.zeros(9)
        
        # 获取当前Q值
        current_q = self.q_table[state_key][action_index]
        
        # 计算目标Q值
        if done:
            target_q = reward
        else:
            # 使用target Q表计算下一状态的最大Q值
            if next_state_key not in self.target_q_table:
                self.target_q_table[next_state_key] = np.zeros(9)
            
            valid_indices = self._get_valid_indices_from_state(next_state_key)
            if len(valid_indices) > 0:
                next_max_q = np.max(self.target_q_table[next_state_key][valid_indices])
            else:
                next_max_q = 0
            
            target_q = reward + self.discount_factor * next_max_q
        
        # 更新主Q表
        self.q_table[state_key][action_index] += self.learning_rate * (target_q - current_q)
        
        # 更新计数器
        self.update_count += 1
        
        # 定期更新target Q表
        if self.update_count % self.target_update_frequency == 0:
            self.update_target_q_table()
    
    def update_target_q_table(self):
        """
        更新target Q表，将主Q表的值复制到target Q表
        """
        # 深度复制主Q表到target Q表
        for state_key in self.q_table:
            if state_key not in self.target_q_table:
                self.target_q_table[state_key] = np.zeros(9)
            self.target_q_table[state_key] = np.copy(self.q_table[state_key])
    
    def save_q_table(self, file_path):
        """
        保存Q表到文件
        
        Args:
            file_path: 保存路径
        """
        # 将Q表转换为可序列化格式
        serializable_q_table = {}
        for state_key, q_values in self.q_table.items():
            serializable_q_table[state_key] = q_values.tolist()
        
        # 保存target Q表
        serializable_target_q_table = {}
        for state_key, q_values in self.target_q_table.items():
            serializable_target_q_table[state_key] = q_values.tolist()
        
        # 保存所有数据
        np.savez(file_path, 
                 q_table=serializable_q_table,
                 target_q_table=serializable_target_q_table,
                 learning_rate=self.learning_rate,
                 discount_factor=self.discount_factor,
                 epsilon=self.epsilon,
                 update_count=self.update_count)
    
    def load_q_table(self, file_path):
        """
        从文件加载Q表
        
        Args:
            file_path: 加载路径
        """
        data = np.load(file_path, allow_pickle=True)
        
        # 加载Q表
        self.q_table = {}
        for state_key, q_values in data['q_table'].item().items():
            self.q_table[tuple(state_key)] = np.array(q_values)
        
        # 加载target Q表
        self.target_q_table = {}
        for state_key, q_values in data['target_q_table'].item().items():
            self.target_q_table[tuple(state_key)] = np.array(q_values)
        
        # 加载其他参数
        self.learning_rate = float(data['learning_rate'])
        self.discount_factor = float(data['discount_factor'])
        self.epsilon = float(data['epsilon'])
        self.update_count = int(data['update_count'])