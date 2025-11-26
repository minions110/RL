import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
from action_space import ActionSpace
# 将DouDizhuEnv的导入移至使用处附近，避免潜在的导入问题

class DQNNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, role):
        super(DQNNetwork, self).__init__()
        self.role = role
        
        self.network = nn.Sequential(
            nn.Linear(state_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, action_dim)
        )
        
    def forward(self, state):
        return self.network(state)

class DouDizhuAgent:
    def __init__(self, role, state_dim, action_dim):
        self.role = role
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # 三个独立的网络
        self.policy_net = DQNNetwork(state_dim, action_dim, role)
        self.target_net = DQNNetwork(state_dim, action_dim, role)
        self.optimizer = optim.Adam(self.policy_net.parameters())
        
        self.memory = []  # 经验回放缓存
        self.epsilon = 1.0  # 探索率
        
    def select_action(self, state, valid_actions):
        """选择动作"""
        # 处理空的合法动作列表
        if not valid_actions:
            return None  # 返回None表示不出牌
            
        if np.random.random() < self.epsilon:
            # 探索：随机选择合法动作
            return np.random.choice(valid_actions)
        else:
            # 利用：选择Q值最大的合法动作
            try:
                with torch.no_grad():
                    state_tensor = torch.FloatTensor(state)
                    q_values = self.policy_net(state_tensor)
                    
                # 只考虑合法动作
                valid_q_values = [q_values[action] for action in valid_actions]
                best_action_idx = np.argmax(valid_q_values)
                return valid_actions[best_action_idx]
            except Exception:
                # 如果发生任何错误，回退到随机选择
                return np.random.choice(valid_actions)
    
    def learn(self, batch_size=32):
        """训练网络"""
        if len(self.memory) < batch_size:
            return
            
        # 经验回放采样和训练逻辑
        # 实现DQN训练过程...
        pass
    
    def save_model(self, filename):
        """保存模型"""
        # 保存策略网络的参数
        torch.save({
            'policy_net_state_dict': self.policy_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon
        }, filename)
        print(f"Model saved as {filename}")

class MultiAgentSystem:
    def __init__(self):
        # 局部导入以避免循环导入问题
        from config_env import DouDizhuEnv
        
        state_dim = 54 + 54 + 3 + 1 + 1 + 1 + 1  # 状态维度
        action_dim = 1000  # 动作空间大小（需要根据实际情况调整）
        
        # 三个独立的智能体
        self.landlord_agent = DouDizhuAgent('landlord', state_dim, action_dim)
        self.farmerA_agent = DouDizhuAgent('farmerA', state_dim, action_dim)
        self.farmerB_agent = DouDizhuAgent('farmerB', state_dim, action_dim)
        
        self.env = DouDizhuEnv()
        self.action_space = ActionSpace()
        
    def get_agent_by_role(self, role):
        """根据角色获取对应的智能体"""
        if role == 'landlord':
            return self.landlord_agent
        elif role == 'farmerA':
            return self.farmerA_agent
        else:
            return self.farmerB_agent
    
    def train_episode(self):
        """训练一个episode"""
        state = self.env.reset()
        total_rewards = {'landlord': 0, 'farmerA': 0, 'farmerB': 0}
        
        # 为了让游戏能运行起来，我们暂时直接使用简单的出牌策略
        # 实际使用时需要完善action_space中的_generate_combinations方法
        
        step_count = 0
        max_steps = 100  # 防止无限循环
        
        while not self.env.done and step_count < max_steps:
            current_role = self.env.players[self.env.current_player]
            agent = self.get_agent_by_role(current_role)
            
            # 获取当前玩家的手牌
            current_hand = self.env.hands[current_role]
            
            # 简化的动作选择：如果有牌就出第一张，否则不出牌
            if current_hand:
                # 简单地出第一张牌
                action = [current_hand[0]]
            else:
                action = []  # 不出牌
                
            try:
                # 执行动作
                next_state, rewards, done = self.env.step(action)
                
                # 存储经验（简化版，实际应该有完整的状态表示）
                agent.memory.append((state, action, rewards[current_role], next_state, done))
                
                # 学习
                agent.learn()
                
                # 累计奖励
                total_rewards[current_role] += rewards[current_role]
                
                state = next_state
                step_count += 1
            except Exception as e:
                print(f"Error in step: {e}")
                # 如果出错，跳过这一步
                step_count += 1
                
        return total_rewards
    
    def train(self,save_path, num_episodes=1000, max_steps=1000):
        """训练多回合"""
        for episode in range(num_episodes):
            episode_rewards = self.train_episode()
            
            # 打印训练进度和奖励
            if (episode + 1) % 10 == 0:
                print(f"Episode: {episode + 1}, Rewards - Landlord: {episode_rewards['landlord']}, FarmerA: {episode_rewards['farmerA']}, FarmerB: {episode_rewards['farmerB']}")
            
            # 每100回合保存一次模型
            if (episode + 1) % 100 == 0:
                self.landlord_agent.save_model(os.path.join(save_path,f'landlord_model_{episode + 1}'))
                self.farmerA_agent.save_model(os.path.join(save_path,f'farmerA_model_{episode + 1}'))
                self.farmerB_agent.save_model(os.path.join(save_path,f'farmerB_model_{episode + 1}'))
                print(f"Models saved at episode {episode + 1}")
        
        # 训练结束后保存最终模型
        self.landlord_agent.save_model(os.path.join(save_path,'landlord_model_final'))
        self.farmerA_agent.save_model(os.path.join(save_path,'farmerA_model_final'))
        self.farmerB_agent.save_model(os.path.join(save_path,'farmerB_model_final'))
        print("Final models saved")