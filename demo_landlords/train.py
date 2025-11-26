# 导入必要的类
from mult_agent import MultiAgentSystem
from config_env import DouDizhuEnv
import time,os

def train(self, episodes=10000):
    """训练多智能体系统"""
    for episode in range(episodes):
        rewards = self.train_episode()
        
        if episode % 100 == 0:
            print(f"Episode {episode}, Rewards: {rewards}")
            
        # 更新探索率
        for agent in [self.landlord_agent, self.farmerA_agent, self.farmerB_agent]:
            agent.epsilon = max(0.1, agent.epsilon * 0.995)
        
        # 定期更新目标网络
        if episode % 1000 == 0:
            self.landlord_agent.target_net.load_state_dict(
                self.landlord_agent.policy_net.state_dict())
            self.farmerA_agent.target_net.load_state_dict(
                self.farmerA_agent.policy_net.state_dict())
            self.farmerB_agent.target_net.load_state_dict(
                self.farmerB_agent.policy_net.state_dict())

if __name__ == "__main__":
    # 创建多智能体系统并开始训练
    tim=str(int(time.time()))
    path=os.path.join("./demo_landlords/models",tim)
    if not os.path.exists(path):
        os.mkdir(path)
    multi_agent_system = MultiAgentSystem()
    multi_agent_system.train(path)