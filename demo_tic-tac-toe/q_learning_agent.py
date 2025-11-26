import numpy as np
import pickle
import os

class QLearningAgent:
    def __init__(self, player=1, learning_rate=0.1, discount_factor=0.9, epsilon=0.1, use_boltzmann=False, temperature=1.0):
        """初始化Q-learning智能体
        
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
        # 把折扣因子保存为实例属性，供学习更新使用
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.use_boltzmann = use_boltzmann
        self.temperature = temperature
        # Q表，使用字典存储状态-动作值
        self.q_table = {}
    
    def get_q_value(self, state_key, action_index):
        """获取指定状态-动作对的Q值"""
        if state_key not in self.q_table:
            # 确保初始化该状态的所有动作Q值为0（一维数组，长度为9）
            self.q_table[state_key] = np.zeros(9)
        
        # 确保返回的是一维数组
        q_values = self.q_table[state_key]
        if q_values.ndim != 1:
            # 如果维度不正确，重新初始化为一维数组
            q_values = np.zeros(9)
            self.q_table[state_key] = q_values
        
        return q_values[action_index]
    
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
        """选择动作（支持ε-greedy和Boltzmann探索）
        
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
        
        if training:
            # 确保状态在Q表中初始化
            if state_key not in self.q_table:
                self.q_table[state_key] = np.zeros(9)
            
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
                    # 探索：随机选择一个有效动作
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
            if state_key not in self.q_table:
                # 如果状态从未见过，随机选择
                return valid_actions[np.random.choice(len(valid_actions))]
            
            # 获取有效动作的Q值
            q_values = self.q_table[state_key][valid_indices]
            # 找到最大Q值的索引
            max_indices = np.where(q_values == np.max(q_values))[0]
            # 如果有多个最大值，随机选择一个
            chosen_index = valid_indices[max_indices[np.random.choice(len(max_indices))]]
            return self.index_to_action(chosen_index)
    
    def learn(self, state_key, action, reward, next_state_key, done, env=None):
        """根据Q-learning公式更新Q值
        
        Q(s,a) = Q(s,a) + α * [r + γ * max(Q(s',a')) - Q(s,a)]
        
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
        if state_key not in self.q_table:
            self.q_table[state_key] = np.zeros(9)
        if next_state_key not in self.q_table and not done:
            self.q_table[next_state_key] = np.zeros(9)
        
        # 获取当前Q值
        current_q = self.get_q_value(state_key, action_index)
        
        # 计算目标Q值
        if done:
            # 游戏结束，没有未来奖励
            target_q = reward
        else:
            next_valid_indices = self._get_valid_indices_from_state(next_state_key)
            if len(next_valid_indices) == 0:
                target_q = reward
            else:
                if next_state_key not in self.q_table:
                    self.q_table[next_state_key] = np.zeros(9)
                next_q_values = self.q_table[next_state_key][next_valid_indices]
                max_next_q = np.max(next_q_values)
                target_q = reward + self.discount_factor * max_next_q
        
        # 更新Q值
        # 使用加法累积方式更新Q值，与优先经验回放部分保持一致
        self.q_table[state_key][action_index] += self.learning_rate * (target_q - current_q)
    
    def update_epsilon(self, episode, total_episodes, min_epsilon=0.01):
        """随着训练进行，逐渐减少探索率
        
        Args:
            episode: 当前回合数
            total_episodes: 总回合数
            min_epsilon: 最小探索率
        """
        # 线性衰减
        self.epsilon = max(min_epsilon, 1.0 - (1.0 - min_epsilon) * (episode / total_episodes))
    
    def save_model(self, file_path):
        """保存Q表到文件
        
        Args:
            file_path: 保存文件路径
        """
        model_data = {
            'player': self.player,
            'learning_rate': self.learning_rate,
            'discount_factor': self.discount_factor,
            'epsilon': self.epsilon,
            'q_table': self.q_table
        }
        
        # 确保目录存在
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        
        with open(file_path, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"模型已保存到 {file_path}")
    
    def load_model(self, file_path):
        """从文件加载Q表
        
        Args:
            file_path: 模型文件路径
        """
        if not os.path.exists(file_path):
            print(f"警告: 文件 {file_path} 不存在")
            return False
        
        with open(file_path, 'rb') as f:
            model_data = pickle.load(f)
        
        self.player = model_data['player']
        self.learning_rate = model_data['learning_rate']
        self.discount_factor = model_data['discount_factor']
        self.epsilon = model_data['epsilon']
        self.q_table = model_data['q_table']
        
        print(f"模型已从 {file_path} 加载")
        return True
    
    def get_q_table_size(self):
        """获取Q表的大小（状态数量）"""
        return len(self.q_table)
    
    def reset_q_table(self):
        """重置Q表"""
        self.q_table = {}
        print("Q表已重置")

# 测试Q-learning智能体
if __name__ == "__main__":
    from tic_tac_toe import TicTacToeEnv
    
    # 创建环境和智能体
    env = TicTacToeEnv()
    agent = QLearningAgent(player=1, learning_rate=0.1, discount_factor=0.9, epsilon=0.1)
    
    # 测试基本功能
    state = env.reset()
    state_key = env.state_to_key(state)
    valid_actions = env.get_valid_actions()
    
    print(f"初始状态键: {state_key}")
    print(f"有效动作: {valid_actions}")
    
    # 选择动作
    action = agent.choose_action(state_key, valid_actions, env)
    print(f"选择的动作: {action}")
    
    # 执行动作
    next_state, reward, done, info = env.step(action)
    next_state_key = env.state_to_key(next_state)
    
    # 学习
    agent.learn(state_key, action, reward, next_state_key, done)
    print(f"Q表大小: {agent.get_q_table_size()}")
    
    # 保存模型（测试）
    agent.save_model("temp_q_model.pkl")
    
    # 清理测试文件
    if os.path.exists("temp_q_model.pkl"):
        os.remove("temp_q_model.pkl")