import torch
import numpy as np
import os
from config_env import DouDizhuEnv
from mult_agent import DouDizhuAgent, DQNNetwork
from action_space import ActionSpace

class DoudizhuTester:
    def __init__(self, model_dir='models'):
        self.model_dir = model_dir
        self.state_dim = 54 + 54 + 3 + 1 + 1 + 1 + 1  # 与训练时相同的状态维度
        self.action_dim = 1000  # 与训练时相同的动作空间大小
        
        # 初始化环境和动作空间
        self.env = DouDizhuEnv()
        self.action_space = ActionSpace()
        
        # 初始化智能体
        self.landlord_agent = DouDizhuAgent('landlord', self.state_dim, self.action_dim)
        self.farmerA_agent = DouDizhuAgent('farmerA', self.state_dim, self.action_dim)
        self.farmerB_agent = DouDizhuAgent('farmerB', self.state_dim, self.action_dim)
        
        # 设置为评估模式（不探索）
        self.landlord_agent.epsilon = 0.0
        self.farmerA_agent.epsilon = 0.0
        self.farmerB_agent.epsilon = 0.0
    
    def load_models(self, landlord_model='landlord_model_final', farmerA_model='farmerA_model_final', farmerB_model='farmerB_model_final'):
        """加载训练好的模型"""
        # 加载地主模型
        landlord_path = os.path.join(self.model_dir, landlord_model)
        if os.path.exists(landlord_path):
            checkpoint = torch.load(landlord_path)
            self.landlord_agent.policy_net.load_state_dict(checkpoint['policy_net_state_dict'])
            print(f"已加载地主模型: {landlord_model}")
        else:
            print(f"警告: 未找到地主模型文件 {landlord_path}")
        
        # 加载农民A模型
        farmerA_path = os.path.join(self.model_dir, farmerA_model)
        if os.path.exists(farmerA_path):
            checkpoint = torch.load(farmerA_path)
            self.farmerA_agent.policy_net.load_state_dict(checkpoint['policy_net_state_dict'])
            print(f"已加载农民A模型: {farmerA_model}")
        else:
            print(f"警告: 未找到农民A模型文件 {farmerA_path}")
        
        # 加载农民B模型
        farmerB_path = os.path.join(self.model_dir, farmerB_model)
        if os.path.exists(farmerB_path):
            checkpoint = torch.load(farmerB_path)
            self.farmerB_agent.policy_net.load_state_dict(checkpoint['policy_net_state_dict'])
            print(f"已加载农民B模型: {farmerB_model}")
        else:
            print(f"警告: 未找到农民B模型文件 {farmerB_path}")
    
    def get_agent_by_role(self, role):
        """根据角色获取对应的智能体"""
        if role == 'landlord':
            return self.landlord_agent
        elif role == 'farmerA':
            return self.farmerA_agent
        else:
            return self.farmerB_agent
    
    def test_game(self, num_episodes=1):
        """测试游戏并打印每一步的牌"""
        for episode in range(num_episodes):
            print(f"\n=== 开始游戏 {episode + 1} ===")
            state = self.env.reset()
            
            # 打印初始发牌情况
            print("初始发牌:")
            print(f"地主手牌: {self.env.hands['landlord']}")
            print(f"农民A手牌: {self.env.hands['farmerA']}")
            print(f"农民B手牌: {self.env.hands['farmerB']}")
            print(f"底牌: {self.env.bottom_cards}")
            
            step_count = 0
            max_steps = 200  # 防止无限循环
            
            while not self.env.done and step_count < max_steps:
                current_role = self.env.players[self.env.current_player]
                agent = self.get_agent_by_role(current_role)
                current_hand = self.env.hands[current_role]
                
                # 获取合法动作
                valid_actions = self.action_space.get_valid_actions(current_hand, self.env.last_play)
                
                # 智能体选择动作
                action = agent.select_action(state, valid_actions)
                
                # 确保action是列表格式
                if action is None:
                    action = []  # 不出牌
                elif not isinstance(action, list):
                    action = [action]  # 转换为列表
                
                # 打印出牌信息
                if action:
                    print(f"[{current_role}] 出牌: {action}")
                else:
                    print(f"[{current_role}] 不出牌")
                
                try:
                    # 执行动作
                    next_state, rewards, done = self.env.step(action)
                    state = next_state
                    step_count += 1
                    
                    # 打印剩余手牌数
                    print(f"    剩余手牌 - 地主: {len(self.env.hands['landlord'])}, 农民A: {len(self.env.hands['farmerA'])}, 农民B: {len(self.env.hands['farmerB'])}")
                    
                except Exception as e:
                    print(f"错误: {e}")
                    step_count += 1
            
            # 打印游戏结果
            print("\n游戏结束!")
            if self.env.winner == 'landlord':
                print("胜利者: 地主")
            else:
                print("胜利者: 农民")
            
            print(f"总步数: {step_count}")
            print("=== 游戏结束 ===")

def main():
    # 创建测试器实例
    tester = DoudizhuTester()
    
    # 加载模型
    tester.load_models()
    
    # 运行测试
    tester.test_game(num_episodes=3)

if __name__ == "__main__":
    main()