import gymnasium as gym
import torch
import numpy as np
import matplotlib.pyplot as plt

# 导入 DQN 网络定义
from train_dqn import DQN  # 确保 DQN 类和模型结构一致

def preprocess(x):
    return np.array(x, dtype=np.float32)

def test_agent(model_path="./demo_cartpole/dqn_cartpole.pt", episodes=5):
    env = gym.make("CartPole-v1", render_mode="human")  # human 模式展示动画
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    model = DQN(state_dim, action_dim)
    model.load_state_dict(torch.load(model_path))
    model.eval()

    for ep in range(episodes):
        state = preprocess(env.reset()[0])
        done = False
        total_reward = 0
        while not done:
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            q_values = model(state_tensor)
            action = q_values.argmax().item()  # 选择最大Q值的动作
            next_state, reward, done, truncated, info = env.step(action)
            state = preprocess(next_state)
            total_reward += reward
        print(f"Episode {ep+1}: Reward = {total_reward:.1f}")

    env.close()

if __name__ == "__main__":
    test_agent()
