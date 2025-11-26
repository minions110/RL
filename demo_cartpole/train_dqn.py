import random
import collections
import math
import time
from typing import Tuple

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# 超参数
ENV_NAME = "CartPole-v1"
GAMMA = 0.99
LR = 1e-3
BATCH_SIZE = 64
REPLAY_SIZE = 100000
MIN_REPLAY_SIZE = 1000
TARGET_UPDATE_FREQ = 1000  # steps
MAX_EPISODES = 500
MAX_STEPS_PER_EPISODE = 500
EPS_START = 1.0
EPS_END = 0.02
EPS_DECAY = 20000  # steps
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_SAVE_PATH = "./demo_cartpole/dqn_cartpole.pt"


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer = collections.deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = map(np.array, zip(*batch))
        return state, action, reward, next_state, done

    def __len__(self):
        return len(self.buffer)


class DQN(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, n_actions)
        )

    def forward(self, x):
        return self.net(x)


def epsilon_by_frame(frame_idx: int):
    return EPS_END + (EPS_START - EPS_END) * math.exp(-1.0 * frame_idx / EPS_DECAY)


def preprocess(x):
    return np.array(x, dtype=np.float32)


def compute_td_loss(policy_net: DQN, target_net: DQN, replay_buffer: ReplayBuffer, optimizer) -> float:
    state, action, reward, next_state, done = replay_buffer.sample(BATCH_SIZE)

    state = torch.tensor(state, device=DEVICE)
    next_state = torch.tensor(next_state, device=DEVICE)
    action = torch.tensor(action, device=DEVICE, dtype=torch.int64).unsqueeze(1)
    reward = torch.tensor(reward, device=DEVICE, dtype=torch.float32).unsqueeze(1)
    done = torch.tensor(done, device=DEVICE, dtype=torch.float32).unsqueeze(1)

    q_values = policy_net(state).gather(1, action)
    with torch.no_grad():
        next_q_values = target_net(next_state).max(1)[0].unsqueeze(1)
        expected_q = reward + GAMMA * next_q_values * (1 - done)

    loss = nn.functional.mse_loss(q_values, expected_q)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return loss.item()


def main():
    env = gym.make(ENV_NAME)
    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n

    policy_net = DQN(obs_dim, n_actions).to(DEVICE)
    target_net = DQN(obs_dim, n_actions).to(DEVICE)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=LR)
    replay_buffer = ReplayBuffer(REPLAY_SIZE)

    # ✅ 先进行随机采样填充经验池
    state, info = env.reset()
    state = preprocess(state)
    for _ in range(MIN_REPLAY_SIZE):
        action = env.action_space.sample()
        next_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        next_state = preprocess(next_state)
        replay_buffer.push(state, action, reward, next_state, float(done))
        if done:
            state, info = env.reset()  # ✅ 改为解包 reset()
            state = preprocess(state)
        else:
            state = next_state

    frame_idx = 0
    all_rewards = []
    losses = []

    for episode in range(1, MAX_EPISODES + 1):
        # ✅ 改为解包 reset()
        state, info = env.reset()
        state = preprocess(state)
        episode_reward = 0

        for step in range(MAX_STEPS_PER_EPISODE):
            frame_idx += 1
            eps = epsilon_by_frame(frame_idx)
            if random.random() < eps:
                action = env.action_space.sample()
            else:
                state_v = torch.tensor([state], device=DEVICE)
                q_vals = policy_net(state_v)
                _, action_v = torch.max(q_vals, dim=1)
                action = int(action_v.item())

            # ✅ 改为5个返回值 (Gymnasium)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            next_state = preprocess(next_state)
            replay_buffer.push(state, action, reward, next_state, float(done))

            state = next_state
            episode_reward += reward

            # 优化
            if len(replay_buffer) >= BATCH_SIZE:
                loss = compute_td_loss(policy_net, target_net, replay_buffer, optimizer)
                losses.append(loss)

            # 更新目标网络
            if frame_idx % TARGET_UPDATE_FREQ == 0:
                target_net.load_state_dict(policy_net.state_dict())

            if done:
                break

        all_rewards.append(episode_reward)
        mean_reward = np.mean(all_rewards[-100:])
        print(f"Episode {episode} | Reward {episode_reward:.1f} | Mean100 {mean_reward:.2f} | Eps {eps:.3f} | Frames {frame_idx}")

        # 提前停止条件
        if mean_reward >= 195.0 and episode >= 100:
            print("Solved environment in", episode, "episodes!")
            break

    # 保存模型
    torch.save(policy_net.state_dict(), MODEL_SAVE_PATH)
    print("Model saved to", MODEL_SAVE_PATH)
    env.close()


if __name__ == "__main__":
    start = time.time()
    main()
    print("Total time:", time.time() - start)
