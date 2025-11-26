# 井字棋强化学习 — 算法设计文档

本文件总结 `demo_tic-tac-toe` 工程的算法设计与实现要点，内容基于当前代码（`train.py`、`tic_tac_toe.py`、各 agent 实现）。

## 概览
- 环境：确定性 3x3 井字棋（`TicTacToeEnv`）。
- 智能体：表格（字典）型 Q 学习变体（普通 Q、Double-Q、Target-Q）。
- 训练：支持自对弈（shared agent）、经验回放（均匀/优先），在线+离线混合更新，验证与早停机制。

## 组件说明

### 环境（`tic_tac_toe.py`）
- 状态表示：3x3 棋盘用数组/元组表示，提供接口 `reset(first_player=...)`、`step(action)`、`get_valid_actions()`、`get_winner()` 与 `state_to_key()`。
- 状态归一化（canonicalization）：`state_to_key` 对称性（旋转/翻转）折叠以减少状态空间。

### 智能体（agents）
- QLearningAgent
  - 表格 Q-Learning：以 state_key 为键，存储动作价值数组 Q(s)[action_index]。
  - 探索策略：ε-greedy（默认）或可选 Boltzmann（softmax，带温度参数）。
  - 常用接口：`choose_action(state_key, valid_actions, env)`、`learn(s,a,r,ns,done)`、`action_to_index(...)` 等。

- DoubleQLearningAgent
  - 维护 `q_table1` 与 `q_table2`，更新时随机选择一张表进行更新，并用另一张表来评估下一个状态的价值，减小过估计偏差。

- TargetQLearningAgent
  - 维护主表 `q_table` 与目标表 `target_q_table`，按固定频率（`target_update_frequency`）将主表复制到目标表以稳定训练目标。

## 经验回放（Replay）
- ExperienceReplayBuffer（均匀采样）
  - 简单 FIFO 列表，随机无权采样批次。

- PrioritizedExperienceReplayBuffer（PER）
  - 基于 SumTree 的比例优先实现（proportional PER）。
  - 参数：`alpha`（优先级指数）、`beta`（IS 校正系数）、`beta_increment`（beta 增量）、`eps`（防零常数）、`td_clip`（TD error 裁剪）等。
  - API：`add(experience, td_error=None)`、`sample(batch_size) -> (experiences, indices, weights)`、`update_priorities(indices, td_errors)`。
  - 训练端对返回的 importance-sampling 权重做 max 归一化（weights /= max(weights)），以避免学习率被过度缩放。

## 训练流程（`train_tic_tac_toe`）
- 算法切换：通过参数 `use_double_q_learning`、`use_target_q_table` 选择算法变体。
- 自对弈（shared agent）：
  - 参数 `use_shared_agent=True` 时使用单个 agent 同时作为 X 和 O。
  - 训练中将棋盘按执行者视角变换（board * player），再调用 `state_to_key` 做归一化，从而把状态以当前执行者视角呈现给 agent。
- 回放策略：支持每步（per-step）和每回合（per-episode）的离线更新，训练中同时保留在线 learn（若 agent 实现）。
- PER 路径：采样 → 计算每个样本的 TD error → 用 importance weight 加权更新（代码通过乘以学习率 * weight）→ 调用 `update_priorities(indices, td_errors)`。
- 均匀采样路径：直接对采样批次调用 agent.learn。

## 探索与学习率调度
- ε-greedy：参数 `initial_epsilon`、`epsilon_decay`、`min_epsilon`。
- Boltzmann（可选）：参数 `temperature` 与 `temperature_decay`。
- 学习率衰减（可选）：`learning_rate_decay_factor` 与下界 `learning_rate_min`。

## 验证与早停
- `validate_tic_tac_toe(agent_x, agent_o, episodes)`：在禁用探索（epsilon=0）并交替先手的条件下运行若干回合，统计 X 胜、O 胜和平局数。
- 验证分数定义：validation_score = (x_wins + 0.5 * draws) / episodes，用于早停判断（参数 `early_stopping` 与 `early_stopping_patience`）。
- 训练过程中会周期性保存模型，并在验证分数提升时保存最佳模型。

## 诊断与日志
- 记录指标：每 100 回合统计 wins_x/wins_o/draws、Q 表大小、epsilon、学习率等。
- PER 相关：打印最近 TD error、权重统计（min/mean/max）和缓冲区大小作为调试信息。

## 已知设计注意点（须验证）
- 视角变换 vs 对称归一化：将棋盘按玩家视角（乘以 ±1）再做对称折叠，可能会把不同视角下的状态折叠为相同键，从而导致信息丢失或学习困扰。需确认 `state_to_key` 对视角变换的兼容性。
- 共享缓冲区与共享 agent：当 `buffer_x is buffer_o` 时需要避免对同一批样本重复采样/重复更新（代码中已有 `shared_buffer_used = (buffer_x is buffer_o)` 的保护分支，但仍需在实验中验证）。
- PER 正确性：SumTree 的索引映射、`sample` 返回的 indices 与 `update_priorities` 使用的索引必须一致；不匹配会破坏采样分布并使训练不稳定。
- IS 权重归一化：本实现对权重使用 max 归一化，避免学习率被压缩得过小，但这会改变 IS 校正的数学精确性，需根据实验评估效果。

## 推荐实验（简短）
1. 基线：关闭 PER（`use_prioritized_replay=False`）且不使用共享 agent（`use_shared_agent=False`），观察收敛行为与和局率。
2. 消融实验：分别切换 `use_prioritized_replay`、`use_shared_agent`、以及是否启用状态对称性（如可配置），评估各项对和局率与训练稳定性的影响。
3. 验证一致性：将 `validate_tic_tac_toe` 调整为在共享 agent 情形下也使用相同的“玩家视角 → canonicalize”的流程，使验证过程与训练表示一致。
4. PER 诊断：在 `sample` 和 `update_priorities` 周期打印样本索引、对应优先级与 TD error，确认 SumTree 在更新前后优先级变化符合预期。

## 涉及文件
- `demo_tic-tac-toe/train.py` — 训练主循环、回放缓冲、PER 实现与调试逻辑。
- `demo_tic-tac-toe/tic_tac_toe.py` — 环境与状态归一化实现。
- `demo_tic-tac-toe/q_learning_agent.py`、`double_q_learning_agent.py`、`target_q_learning_agent.py` — 各智能体实现。

---

如果需要我可以：
- 将 `validate_tic_tac_toe` 调整为与训练相同的视角化流程（我可以直接修改并保存）；
- 添加 PER 的诊断打印或单元测试，验证 SumTree 索引一致性；
- 将该文档导出为 PDF 或其他格式。请选择下一步操作。
