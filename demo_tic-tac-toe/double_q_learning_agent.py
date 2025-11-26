import numpy as np
import pickle
import os

class DoubleQLearningAgent:
    def __init__(self, player=1, learning_rate=0.1, discount_factor=0.9, epsilon=0.1, use_boltzmann=False, temperature=1.0):
        """初始化Double Q-learning智能体
        
        Args:
            player: 玩家标识，1表示X，-1表示O
            learning_rate: 学习率(α)
            discount_factor: 折扣因子(γ)
            epsilon: ε-greedy策略中的探索率
            use_boltzmann: 是否使用Boltzmann探索
            temperature: Boltzmann探索的温度参数（温度越高，探索越多）
        """
        self.player = player
        self.learning_rate = learning_rate
        # 保存折扣因子，供更新目标值时使用
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.use_boltzmann = use_boltzmann
        self.temperature = temperature
        # 两个Q表，分别用于选择和评估
        self.q_table1 = {}
        self.q_table2 = {}
        # 随机选择使用哪个Q表的概率
        self.random_probs = 0.5
    
    def get_q_value(self, state_key, action_index, q_table=1):
        """获取指定状态-动作对的Q值
        
        Args:
            state_key: 当前状态的键
            action_index: 动作索引
            q_table: 使用哪个Q表，1或2
            
        Returns:
            Q值
        """
        if q_table == 1:
            if state_key not in self.q_table1:
                self.q_table1[state_key] = np.zeros(9)
            return self.q_table1[state_key][action_index]
        else:
            if state_key not in self.q_table2:
                self.q_table2[state_key] = np.zeros(9)
            return self.q_table2[state_key][action_index]
    
    @staticmethod
    def action_to_index(action):
        """将动作(i,j)转换为索引0-8"""
        i, j = action
        return i * 3 + j

    @staticmethod
    def index_to_action(index):
        """将索引0-8转换为动作(i,j)"""
        return (index // 3, index % 3)

    @staticmethod
    def _state_key_to_array(state_key):
        """将状态键转换为numpy数组"""
        if isinstance(state_key, str):
            return np.array(list(map(int, state_key.split())), dtype=int)
        return np.array(state_key, dtype=int)

    def _get_valid_indices_from_state(self, state_key):
        """根据状态键获取所有空位对应的索引"""
        state_array = self._state_key_to_array(state_key)
        return np.where(state_array == 0)[0]

    def choose_action(self, state_key, valid_actions, env=None, training=True):
        """选择动作（支持ε-greedy和Boltzmann探索，基于两个Q表的平均值）
        
        Args:
            state_key: 当前状态的键
            valid_actions: 有效的动作列表
            env: 游戏环境对象
            training: 是否处于训练模式
            
        Returns:
            选择的动作(i,j)
        """
        # 转换有效动作到索引列表
        valid_indices = [self.action_to_index(action) for action in valid_actions]
        
        # 确保两个Q表都已初始化
        if state_key not in self.q_table1:
            self.q_table1[state_key] = np.zeros(9)
        if state_key not in self.q_table2:
            self.q_table2[state_key] = np.zeros(9)
        
        # 计算平均Q值
        avg_q_values = (self.q_table1[state_key] + self.q_table2[state_key]) / 2
        
        if training:
            # 根据设置的探索策略选择动作
            if self.use_boltzmann:
                # Boltzmann探索：基于softmax概率分布选择动作
                # 获取有效动作的平均Q值
                valid_avg_q_values = avg_q_values[valid_indices]
                
                # 计算softmax概率
                # 防止数值溢出，减去最大值进行归一化
                exp_values = np.exp((valid_avg_q_values - np.max(valid_avg_q_values)) / max(self.temperature, 1e-10))
                probabilities = exp_values / np.sum(exp_values)
                
                # 根据概率分布选择动作
                chosen_valid_index = np.random.choice(len(valid_actions), p=probabilities)
                return valid_actions[chosen_valid_index]
            else:
                # ε-greedy策略
                if np.random.random() < self.epsilon:
                    # 探索：随机选择一个有效动作
                    return valid_actions[np.random.choice(len(valid_actions))]
                else:
                    # 利用：选择Q值最高的动作
                    # 获取有效动作的平均Q值
                    valid_avg_q_values = avg_q_values[valid_indices]
                    # 找到最大Q值的索引
                    max_indices = np.where(valid_avg_q_values == np.max(valid_avg_q_values))[0]
                    # 如果有多个最大值，随机选择一个
                    chosen_index = valid_indices[max_indices[np.random.choice(len(max_indices))]]
                    return self.index_to_action(chosen_index)
        else:
            # 测试模式：只选择最优动作
            # 获取有效动作的平均Q值
            valid_avg_q_values = avg_q_values[valid_indices]
            # 找到最大Q值的索引
            max_indices = np.where(valid_avg_q_values == np.max(valid_avg_q_values))[0]
            # 如果有多个最大值，随机选择一个
            chosen_index = valid_indices[max_indices[np.random.choice(len(max_indices))]]
            return self.index_to_action(chosen_index)
    
    def learn(self, state_key, action, reward, next_state_key, done, env=None):
        """根据双重Q-learning公式更新Q值
        
        在双重Q-learning中，我们随机选择一个Q表用于选择动作，另一个用于评估动作
        这可以减少Q值的过估计问题
        
        Args:
            state_key: 当前状态的键
            action: 执行的动作
            reward: 获得的奖励
            next_state_key: 下一状态的键
            done: 游戏是否结束
            env: 游戏环境对象（可选，为了兼容性）
        """
        action_index = self.action_to_index(action)
        
        # 确保状态在Q表中初始化
        if state_key not in self.q_table1:
            self.q_table1[state_key] = np.zeros(9)
        if state_key not in self.q_table2:
            self.q_table2[state_key] = np.zeros(9)
        
        # 随机选择使用哪个Q表来选择动作，另一个用于评估
        if np.random.random() < self.random_probs:
            # 使用Q1选择动作，Q2评估
            current_q = self.q_table1[state_key][action_index]
            
            if done:
                target_q = reward
            else:
                # 确保下一状态在Q表中初始化
                if next_state_key not in self.q_table1:
                    self.q_table1[next_state_key] = np.zeros(9)
                if next_state_key not in self.q_table2:
                    self.q_table2[next_state_key] = np.zeros(9)
                
                # 获取下一个状态的有效动作
                next_valid_indices = self._get_valid_indices_from_state(next_state_key)
                if len(next_valid_indices) == 0:
                    target_q = reward
                else:
                    # 从Q1中选择Q值最大的动作
                    q1_values = self.q_table1[next_state_key][next_valid_indices]
                    max_q1_index = np.argmax(q1_values)
                    best_action_index = next_valid_indices[max_q1_index]
                    # 使用Q2评估该动作
                    max_q2 = self.q_table2[next_state_key][best_action_index]
                    target_q = reward + self.discount_factor * max_q2
            
            # 更新Q1
            self.q_table1[state_key][action_index] += self.learning_rate * (target_q - current_q)
        else:
            # 使用Q2选择动作，Q1评估
            current_q = self.q_table2[state_key][action_index]
            
            if done:
                target_q = reward
            else:
                # 确保下一状态在Q表中初始化
                if next_state_key not in self.q_table1:
                    self.q_table1[next_state_key] = np.zeros(9)
                if next_state_key not in self.q_table2:
                    self.q_table2[next_state_key] = np.zeros(9)
                
                # 获取下一个状态的有效动作
                next_valid_indices = self._get_valid_indices_from_state(next_state_key)
                if len(next_valid_indices) == 0:
                    target_q = reward
                else:
                    # 从Q2中选择Q值最大的动作
                    q2_values = self.q_table2[next_state_key][next_valid_indices]
                    max_q2_index = np.argmax(q2_values)
                    best_action_index = next_valid_indices[max_q2_index]
                    # 使用Q1评估该动作
                    max_q1 = self.q_table1[next_state_key][best_action_index]
                    target_q = reward + self.discount_factor * max_q1
            
            # 更新Q2
            self.q_table2[state_key][action_index] += self.learning_rate * (target_q - current_q)
    
    def save(self, filename):
        """保存智能体的Q表到文件
        
        Args:
            filename: 文件名
        """
        data = {
            'q_table1': self.q_table1,
            'q_table2': self.q_table2,
            'player': self.player,
            'learning_rate': self.learning_rate,
            'discount_factor': self.discount_factor,
            'epsilon': self.epsilon
        }
        os.makedirs(os.path.dirname(os.path.abspath(filename)), exist_ok=True)
        with open(filename, 'wb') as f:
            pickle.dump(data, f)
    
    @classmethod
    def load(cls, filename):
        """从文件加载智能体的Q表
        
        Args:
            filename: 文件名
            
        Returns:
            加载的智能体实例
        """
        with open(filename, 'rb') as f:
            data = pickle.load(f)
        
        agent = cls(
            player=data['player'],
            learning_rate=data['learning_rate'],
            discount_factor=data['discount_factor'],
            epsilon=data['epsilon']
        )
        agent.q_table1 = data['q_table1']
        agent.q_table2 = data['q_table2']
        return agent