import numpy as np
import torch
from mult_agent import MultiAgentSystem

def main():
    # 创建多智能体系统
    print("初始化多智能体系统...")
    multi_agent = MultiAgentSystem()
    
    # 开始训练
    print("开始训练...")
    multi_agent.train(episodes=10000)
    
    # 保存模型
    print("训练完成，保存模型...")
    torch.save(multi_agent.landlord_agent.policy_net.state_dict(), 'landlord_model.pth')
    torch.save(multi_agent.farmerA_agent.policy_net.state_dict(), 'farmerA_model.pth')
    torch.save(multi_agent.farmerB_agent.policy_net.state_dict(), 'farmerB_model.pth')
    
    print("模型保存成功！")

if __name__ == "__main__":
    main()