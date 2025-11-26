import numpy as np

class TicTacToeEnv:
    def __init__(self):
        # 初始化3x3的棋盘，0表示空，1表示玩家1(X)，-1表示玩家2(O)
        self.board = np.zeros((3, 3), dtype=int)
        self.current_player = 1  # 1表示玩家1先动
        self.done = False
        self.winner = 0
        # 是否启用对称性归一化（可减少状态空间，加速学习）
        self.use_symmetry = True

    def reset(self, first_player=1):
        """重置游戏状态
        
        Args:
            first_player: 先手玩家，1表示玩家1(X)，-1表示玩家2(O)
            
        Returns:
            当前游戏状态
        """
        self.board = np.zeros((3, 3), dtype=int)
        self.current_player = first_player
        self.done = False
        self.winner = 0
        return self.get_state()

    def get_state(self):
        """获取当前游戏状态，将棋盘展平为一维数组"""
        return self.board.flatten()

    def get_valid_actions(self):
        """获取当前所有有效的动作（空格位置）"""
        return [(i, j) for i in range(3) for j in range(3) if self.board[i, j] == 0]

    def step(self, action):
        """执行一步动作
        
        Args:
            action: 元组(i, j)，表示要下棋的位置
            
        Returns:
            next_state: 执行动作后的状态
            reward: 获得的奖励
            done: 游戏是否结束
            info: 额外信息
        """
        if self.done:
            raise ValueError("游戏已结束，请先重置游戏")
        
        i, j = action
        if not (0 <= i < 3 and 0 <= j < 3) or self.board[i, j] != 0:
            raise ValueError(f"无效的动作: ({i}, {j})")
        
        # 执行动作
        self.board[i, j] = self.current_player
        
        # 检查游戏是否结束
        self._check_game_over()
        
        # 计算奖励
        if self.done:
            if self.winner == self.current_player:
                reward = 1  # 当前玩家获胜
            elif self.winner == 0:
                reward = 0  # 平局
            else:
                reward = -1  # 当前玩家输了
        else:
            reward = 0  # 游戏继续
        
        # 切换玩家
        self.current_player *= -1
        
        return self.get_state(), reward, self.done, {"winner": self.winner}

    def _check_game_over(self):
        """检查游戏是否结束"""
        # 检查行
        for i in range(3):
            if abs(sum(self.board[i, :])) == 3:
                self.done = True
                self.winner = 1 if sum(self.board[i, :]) == 3 else -1
                return
        
        # 检查列
        for j in range(3):
            if abs(sum(self.board[:, j])) == 3:
                self.done = True
                self.winner = 1 if sum(self.board[:, j]) == 3 else -1
                return
        
        # 检查对角线
        if abs(sum([self.board[i, i] for i in range(3)])) == 3:
            self.done = True
            self.winner = 1 if sum([self.board[i, i] for i in range(3)]) == 3 else -1
            return
        
        if abs(sum([self.board[i, 2-i] for i in range(3)])) == 3:
            self.done = True
            self.winner = 1 if sum([self.board[i, 2-i] for i in range(3)]) == 3 else -1
            return
        
        # 检查是否平局
        if np.all(self.board != 0):
            self.done = True
            self.winner = 0
            return

    def render(self):
        """渲染当前棋盘状态"""
        symbols = {0: ' ', 1: 'X', -1: 'O'}
        print("  0 1 2")
        for i in range(3):
            row = [symbols[self.board[i, j]] for j in range(3)]
            print(f"{i} {'|'.join(row)}")
            if i < 2:
                print("  -----")

    def _all_symmetries(self, state):
        """返回状态的所有8个对称变换（旋转/翻转），元素为展平的一维数组"""
        b = state.reshape((3, 3)) if state.ndim == 1 else state
        syms = []
        # 4 旋转
        for k in range(4):
            rot = np.rot90(b, k)
            syms.append(rot.flatten())
            # 翻转
            syms.append(np.fliplr(rot).flatten())
        # 去重并返回
        unique = []
        seen = set()
        for s in syms:
            key = ' '.join(map(str, s))
            if key not in seen:
                seen.add(key)
                unique.append(s)
        return unique

    def canonical_state(self, state):
        """返回给定状态的归一化（canonical）表示，选择所有对称变换中字典序最小的字符串形式
        现在返回不可变的 tuple，以便作为字典 key 使用，并减少字符串解析开销。
        """
        arr = np.array(state).flatten()
        syms = self._all_symmetries(arr)
        # 选择字典序最小的 tuple 表示
        best = min((tuple(s.tolist()), s) for s in syms)[0]
        return best

    def state_to_key(self, state):
        """将状态转换为可哈希的键，用于Q表存储
        如果启用了对称性归一化，将返回canonical状态键（tuple）。
        """
        flat = np.array(state).flatten()
        if self.use_symmetry:
            canon = self.canonical_state(flat)
            return canon
        # 返回 tuple，例如 (1, 0, -1, 0, 1, 0, 0, 0, 0)
        return tuple(map(int, flat))

    def action_to_index(self, action):
        """将动作(i,j)转换为索引0-8"""
        i, j = action
        return i * 3 + j

    def index_to_action(self, index):
        """将索引0-8转换为动作(i,j)"""
        return (index // 3, index % 3)

# 测试游戏环境
if __name__ == "__main__":
    env = TicTacToeEnv()
    env.reset()
    env.render()
    
    # 测试几步动作
    print("\n执行动作 (0,0)")
    env.step((0, 0))
    env.render()
    
    print("\n执行动作 (1,1)")
    env.step((1, 1))
    env.render()
    
    print("\n执行动作 (0,1)")
    env.step((0, 1))
    env.render()
    
    print("\n有效动作:", env.get_valid_actions())