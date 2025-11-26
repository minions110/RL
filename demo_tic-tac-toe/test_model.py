import numpy as np
import os
from tic_tac_toe import TicTacToeEnv
from q_learning_agent import QLearningAgent
from visualization import TicTacToeVisualizer

class RandomAgent:
    """随机策略智能体，用于测试对比"""
    def __init__(self, player=1):
        self.player = player
    
    def choose_action(self, state_key, valid_actions, env, training=False):
        """随机选择一个有效动作"""
        return valid_actions[np.random.choice(len(valid_actions))]

class TicTacToeTester:
    def __init__(self):
        """井字棋模型测试器"""
        self.env = TicTacToeEnv()
        self.visualizer = TicTacToeVisualizer()
    
    def load_agents(self, agent_x_path=None, agent_o_path=None):
        """加载训练好的智能体
        
        Args:
            agent_x_path: 玩家X模型路径
            agent_o_path: 玩家O模型路径
            
        Returns:
            (agent_x, agent_o) 元组
        """
        agent_x = QLearningAgent(player=1)
        agent_o = QLearningAgent(player=-1)
        
        if agent_x_path and os.path.exists(agent_x_path):
            agent_x.load_model(agent_x_path)
        else:
            print(f"警告: 无法加载玩家X模型 {agent_x_path}")
        
        if agent_o_path and os.path.exists(agent_o_path):
            agent_o.load_model(agent_o_path)
        else:
            print(f"警告: 无法加载玩家O模型 {agent_o_path}")
        
        return agent_x, agent_o
    
    def test_agent_vs_random(self, agent, is_x_player=True, num_games=1000, visualize=False):
        """测试智能体与随机策略对弈
        
        Args:
            agent: 要测试的智能体
            is_x_player: 智能体是否作为X玩家
            num_games: 测试游戏数量
            visualize: 是否可视化结果
            
        Returns:
            测试统计结果
        """
        random_agent = RandomAgent(player=-1 if is_x_player else 1)
        stats = {
            'agent_wins': 0,
            'random_wins': 0,
            'draws': 0,
            'total_games': num_games
        }
        
        print(f"开始测试 {agent.player} 与随机策略对弈 {num_games} 局...")
        
        for game_idx in range(1, num_games + 1):
            if game_idx % 100 == 0:
                print(f"游戏 {game_idx}/{num_games}")
            
            self.visualizer.reset_history()
            state = self.env.reset()
            state_key = self.env.state_to_key(state)
            done = False
            
            while not done:
                current_player = self.env.current_player
                valid_actions = self.env.get_valid_actions()
                
                # 选择动作
                if (is_x_player and current_player == 1) or (not is_x_player and current_player == -1):
                    # 智能体动作
                    action = agent.choose_action(state_key, valid_actions, self.env, training=False)
                else:
                    # 随机动作
                    action = random_agent.choose_action(state_key, valid_actions, self.env)
                
                # 记录移动（仅在需要可视化时）
                if visualize and game_idx <= 5:  # 只可视化前5局
                    self.visualizer.record_move(state.copy(), current_player, action)
                
                # 执行动作
                state, reward, done, info = self.env.step(action)
                state_key = self.env.state_to_key(state)
            
            # 记录结果
            winner = info['winner']
            self.visualizer.record_result(winner)
            
            if (is_x_player and winner == 1) or (not is_x_player and winner == -1):
                stats['agent_wins'] += 1
            elif winner == 0:
                stats['draws'] += 1
            else:
                stats['random_wins'] += 1
            
            # 可视化前5局游戏
            if visualize and game_idx <= 5:
                self.visualizer.plot_game_history(f"./demo_tic-tac-toe/logs/game_{game_idx}_history.png")
        
        # 计算百分比
        stats['agent_win_rate'] = stats['agent_wins'] / num_games * 100
        stats['random_win_rate'] = stats['random_wins'] / num_games * 100
        stats['draw_rate'] = stats['draws'] / num_games * 100
        
        print(f"测试完成！")
        print(f"智能体胜率: {stats['agent_win_rate']:.2f}% ({stats['agent_wins']} 胜)")
        print(f"随机策略胜率: {stats['random_win_rate']:.2f}% ({stats['random_wins']} 胜)")
        print(f"和局率: {stats['draw_rate']:.2f}% ({stats['draws']} 和)")
        
        # 可视化整体结果
        if visualize:
            self.visualizer.plot_results("./demo_tic-tac-toe/logs/agent_vs_random_results.png")
            self.visualizer.save_game_log()
        
        return stats
    
    def test_agents_vs_each_other(self, agent_x, agent_o, num_games=1000, visualize=False):
        """测试两个智能体之间的对弈
        
        Args:
            agent_x: X玩家智能体
            agent_o: O玩家智能体
            num_games: 测试游戏数量
            visualize: 是否可视化结果
            
        Returns:
            测试统计结果
        """
        stats = {
            'x_wins': 0,
            'o_wins': 0,
            'draws': 0,
            'total_games': num_games
        }
        
        print(f"开始测试两个智能体对弈 {num_games} 局...")
        
        for game_idx in range(1, num_games + 1):
            if game_idx % 100 == 0:
                print(f"游戏 {game_idx}/{num_games}")
            
            self.visualizer.reset_history()
            state = self.env.reset()
            state_key = self.env.state_to_key(state)
            done = False
            
            while not done:
                current_player = self.env.current_player
                valid_actions = self.env.get_valid_actions()
                
                # 选择动作
                if current_player == 1:
                    action = agent_x.choose_action(state_key, valid_actions, self.env, training=False)
                else:
                    action = agent_o.choose_action(state_key, valid_actions, self.env, training=False)
                
                # 记录移动（仅在需要可视化时）
                if visualize and game_idx <= 5:  # 只可视化前5局
                    self.visualizer.record_move(state.copy(), current_player, action)
                
                # 执行动作
                state, reward, done, info = self.env.step(action)
                state_key = self.env.state_to_key(state)
            
            # 记录结果
            winner = info['winner']
            self.visualizer.record_result(winner)
            
            if winner == 1:
                stats['x_wins'] += 1
            elif winner == -1:
                stats['o_wins'] += 1
            else:
                stats['draws'] += 1
            
            # 可视化前5局游戏
            if visualize and game_idx <= 5:
                self.visualizer.plot_game_history(f"./demo_tic-tac-toe/logs/agents_game_{game_idx}_history.png")
        
        # 计算百分比
        stats['x_win_rate'] = stats['x_wins'] / num_games * 100
        stats['o_win_rate'] = stats['o_wins'] / num_games * 100
        stats['draw_rate'] = stats['draws'] / num_games * 100
        
        print(f"测试完成！")
        print(f"X玩家胜率: {stats['x_win_rate']:.2f}% ({stats['x_wins']} 胜)")
        print(f"O玩家胜率: {stats['o_win_rate']:.2f}% ({stats['o_wins']} 胜)")
        print(f"和局率: {stats['draw_rate']:.2f}% ({stats['draws']} 和)")
        
        # 可视化整体结果
        if visualize:
            self.visualizer.plot_results("./demo_tic-tac-toe/logs/agents_vs_agents_results.png")
            self.visualizer.save_game_log()
        
        return stats
    
    def play_human_vs_agent(self, agent, human_player=1, visualize=True):
        """人机交互对弈
        
        Args:
            agent: AI智能体
            human_player: 人类玩家标识（1表示X，-1表示O）
            visualize: 是否可视化
        """
        print("===== 人机对战模式 =====")
        print(f"你是玩家 {'X' if human_player == 1 else 'O'}")
        print("输入格式: 行 列 (例如: 0 0 表示左上角)")
        print("输入 'q' 退出游戏")
        
        while True:
            self.visualizer.reset_history()
            state = self.env.reset()
            self.env.render()
            done = False
            
            while not done:
                current_player = self.env.current_player
                valid_actions = self.env.get_valid_actions()
                
                if current_player == human_player:
                    # 人类玩家回合
                    while True:
                        try:
                            user_input = input("你的回合，请输入动作: ").strip()
                            if user_input.lower() == 'q':
                                print("游戏已退出")
                                return
                            
                            i, j = map(int, user_input.split())
                            if (i, j) in valid_actions:
                                action = (i, j)
                                break
                            else:
                                print("无效的动作，请重新输入")
                        except ValueError:
                            print("输入格式错误，请输入行和列，用空格分隔")
                else:
                    # AI回合
                    state_key = self.env.state_to_key(state)
                    action = agent.choose_action(state_key, valid_actions, self.env, training=False)
                    print(f"AI 选择动作: {action}")
                
                # 记录移动
                if visualize:
                    self.visualizer.record_move(state.copy(), current_player, action)
                
                # 执行动作
                state, reward, done, info = self.env.step(action)
                
                # 渲染棋盘
                print("\n当前棋盘:")
                self.env.render()
            
            # 显示结果
            winner = info['winner']
            self.visualizer.record_result(winner)
            
            if winner == human_player:
                print("恭喜！你赢了！")
            elif winner == 0:
                print("游戏结束，平局！")
            else:
                print("AI 赢了！")
            
            # 询问是否继续
            play_again = input("\n是否再玩一局？(y/n): ").strip().lower()
            if play_again != 'y':
                break
        
        # 保存游戏记录
        if visualize:
            self.visualizer.save_game_log()
    
    def analyze_agent_performance(self, agent, num_states=10):
        """分析智能体在不同状态下的表现
        
        Args:
            agent: 要分析的智能体
            num_states: 要分析的随机状态数量
        """
        print(f"分析智能体在 {num_states} 个随机状态下的表现...")
        
        # 生成一些随机状态进行分析
        analyzed_states = 0
        state_analyzed = 0
        
        while analyzed_states < num_states and state_analyzed < 1000:  # 防止无限循环
            state_analyzed += 1
            
            # 生成随机状态
            self.env.reset()
            # 随机填充一些位置
            num_moves = np.random.randint(0, 9)
            valid_positions = [(i, j) for i in range(3) for j in range(3)]
            np.random.shuffle(valid_positions)
            
            valid_game = True
            for move_idx in range(num_moves):
                i, j = valid_positions[move_idx]
                player = 1 if move_idx % 2 == 0 else -1
                self.env.board[i, j] = player
                
                # 检查游戏是否已经结束
                # 这里简化检查，只看是否有明显的获胜行/列/对角线
                if (abs(sum(self.env.board[i, :])) == 3 or 
                    abs(sum(self.env.board[:, j])) == 3 or 
                    (i == j and abs(sum([self.env.board[k, k] for k in range(3)])) == 3) or 
                    (i + j == 2 and abs(sum([self.env.board[k, 2-k] for k in range(3)])) == 3)):
                    valid_game = False
                    break
            
            if not valid_game:
                continue
            
            # 获取当前状态
            state = self.env.get_state()
            state_key = self.env.state_to_key(state)
            valid_actions = self.env.get_valid_actions()
            
            if not valid_actions or state_key not in agent.q_table:
                continue
            
            analyzed_states += 1
            print(f"\n状态 {analyzed_states}:")
            self.env.render()
            
            # 分析Q值
            q_values = agent.q_table[state_key]
            print("各动作的Q值:")
            for i in range(3):
                row_str = ""
                for j in range(3):
                    idx = i * 3 + j
                    if (i, j) in valid_actions:
                        row_str += f"{q_values[idx]:.2f}  "
                    else:
                        row_str += "-----  "
                print(row_str)
            
            # 找出最佳动作
            valid_indices = [self.env.action_to_index(action) for action in valid_actions]
            best_indices = np.where(q_values[valid_indices] == np.max(q_values[valid_indices]))[0]
            best_actions = [valid_actions[idx] for idx in best_indices]
            print(f"最佳动作: {best_actions}")
            print(f"最大Q值: {np.max(q_values[valid_indices]):.2f}")
        
        print(f"\n分析完成，共分析了 {analyzed_states} 个状态")

def main():
    """主测试函数"""
    tester = TicTacToeTester()
    
    # 加载模型（如果存在）
    model_dir = "./demo_tic-tac-toe/models"
    agent_x_path = os.path.join(model_dir, "agent_x_final.pkl")
    agent_o_path = os.path.join(model_dir, "agent_o_final.pkl")
    
    agent_x, agent_o = tester.load_agents(agent_x_path, agent_o_path)
    
    print("\n===== 井字棋智能体测试系统 =====")
    
    while True:
        print("\n请选择测试模式:")
        print("1. 测试智能体 vs 随机策略")
        print("2. 测试智能体 vs 智能体")
        print("3. 人机对战")
        print("4. 分析智能体性能")
        print("5. 退出")
        
        choice = input("请输入选择 (1-5): ").strip()
        
        if choice == '1':
            # 测试智能体 vs 随机策略
            agent_choice = input("选择要测试的智能体 (x/o): ").strip().lower()
            num_games = int(input("输入测试游戏数量: ") or "1000")
            visualize = input("是否可视化结果? (y/n): ").strip().lower() == 'y'
            
            if agent_choice == 'x':
                tester.test_agent_vs_random(agent_x, is_x_player=True, 
                                          num_games=num_games, visualize=visualize)
            else:
                tester.test_agent_vs_random(agent_o, is_x_player=False, 
                                          num_games=num_games, visualize=visualize)
                
        elif choice == '2':
            # 测试智能体 vs 智能体
            num_games = int(input("输入测试游戏数量: ") or "1000")
            visualize = input("是否可视化结果? (y/n): ").strip().lower() == 'y'
            tester.test_agents_vs_each_other(agent_x, agent_o, 
                                           num_games=num_games, visualize=visualize)
            
        elif choice == '3':
            # 人机对战
            agent_choice = input("选择AI对手 (x/o): ").strip().lower()
            human_choice = input("选择你要扮演的角色 (x/o): ").strip().lower()
            
            human_player = 1 if human_choice == 'x' else -1
            agent = agent_x if agent_choice == 'x' else agent_o
            
            tester.play_human_vs_agent(agent, human_player=human_player)
            
        elif choice == '4':
            # 分析智能体性能
            agent_choice = input("选择要分析的智能体 (x/o): ").strip().lower()
            num_states = int(input("输入要分析的状态数量: ") or "10")
            
            agent = agent_x if agent_choice == 'x' else agent_o
            tester.analyze_agent_performance(agent, num_states=num_states)
            
        elif choice == '5':
            print("感谢使用井字棋智能体测试系统！")
            break
        else:
            print("无效的选择，请重新输入")

if __name__ == "__main__":
    # 设置随机种子
    np.random.seed(42)
    main()