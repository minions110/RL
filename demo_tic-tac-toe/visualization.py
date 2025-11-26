import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import seaborn as sns
import os
from datetime import datetime

class TicTacToeVisualizer:
    def __init__(self):
        """井字棋可视化器"""
        self.history = []
        self.results = {
            'x_wins': 0,
            'o_wins': 0,
            'draws': 0,
            'total_games': 0
        }
    
    def reset_history(self):
        """重置游戏历史记录"""
        self.history = []
    
    def record_move(self, state, player, action):
        """记录一步移动
        
        Args:
            state: 当前游戏状态
            player: 当前玩家
            action: 执行的动作
        """
        self.history.append({
            'state': state.copy(),
            'player': player,
            'action': action
        })
    
    def record_result(self, winner):
        """记录游戏结果
        
        Args:
            winner: 获胜玩家，1表示X，-1表示O，0表示平局
        """
        self.results['total_games'] += 1
        if winner == 1:
            self.results['x_wins'] += 1
        elif winner == -1:
            self.results['o_wins'] += 1
        else:
            self.results['draws'] += 1
    
    def plot_board(self, board, ax=None, show_q_values=None, highlight_action=None):
        """绘制井字棋棋盘
        
        Args:
            board: 3x3的棋盘数组
            ax: matplotlib轴对象
            show_q_values: 要显示的Q值数组（可选）
            highlight_action: 要高亮显示的动作(i,j)（可选）
            
        Returns:
            matplotlib轴对象
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(6, 6))
        
        # 设置坐标轴范围
        ax.set_xlim(0, 3)
        ax.set_ylim(0, 3)
        ax.set_aspect('equal')
        
        # 隐藏坐标轴
        ax.axis('off')
        
        # 绘制网格线
        for i in range(1, 3):
            # 水平线
            ax.plot([0, 3], [i, i], 'k-', linewidth=2)
            # 垂直线
            ax.plot([i, i], [0, 3], 'k-', linewidth=2)
        
        # 定义符号
        symbols = {1: 'X', -1: 'O', 0: ''}
        colors = {1: 'blue', -1: 'red', 0: 'white'}
        
        # 绘制棋子
        for i in range(3):
            for j in range(3):
                value = board[i, j]
                if value != 0:
                    # 绘制棋子
                    circle = plt.Circle((j + 0.5, 2.5 - i), 0.3, 
                                      color='none', edgecolor=colors[value], 
                                      linewidth=3 if value == 1 else 3)
                    ax.add_patch(circle)
                    if value == 1:
                        # 绘制X
                        ax.plot([j + 0.2, j + 0.8], [2.8 - i, 2.2 - i], 
                               'b-', linewidth=3)
                        ax.plot([j + 0.8, j + 0.2], [2.8 - i, 2.2 - i], 
                               'b-', linewidth=3)
        
        # 显示Q值（如果提供）
        if show_q_values is not None:
            for i in range(3):
                for j in range(3):
                    q_value = show_q_values[i, j]
                    ax.text(j + 0.5, 2.5 - i, f"{q_value:.2f}",
                           ha='center', va='center',
                           fontsize=10, color='gray')
        
        # 高亮显示动作（如果提供）
        if highlight_action is not None:
            i, j = highlight_action
            rect = patches.Rectangle((j, 2 - i), 1, 1,
                                   linewidth=2, edgecolor='green',
                                   facecolor='none', linestyle='--')
            ax.add_patch(rect)
        
        return ax
    
    def plot_q_values_heatmap(self, q_values, ax=None):
        """绘制Q值热图
        
        Args:
            q_values: 9个动作的Q值数组
            ax: matplotlib轴对象
            
        Returns:
            matplotlib轴对象
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(6, 5))
        
        # 重塑为3x3矩阵
        q_grid = q_values.reshape(3, 3)
        
        # 绘制热图
        sns.heatmap(q_grid, annot=True, cmap='coolwarm', 
                   linewidths=1, linecolor='white',
                   fmt='.2f', ax=ax)
        
        # 设置坐标轴标签
        ax.set_title('Q-Values Heatmap')
        ax.set_xticklabels(['0', '1', '2'])
        ax.set_yticklabels(['0', '1', '2'], rotation=0)
        ax.set_xlabel('Column')
        ax.set_ylabel('Row')
        
        return ax
    
    def plot_game_history(self, save_path=None):
        """绘制游戏历史记录
        
        Args:
            save_path: 保存路径（可选）
        """
        if not self.history:
            print("没有游戏历史记录可绘制")
            return
        
        num_moves = len(self.history)
        rows = (num_moves + 2) // 3  # 每3个状态一行
        
        fig, axes = plt.subplots(rows, min(3, num_moves), 
                                figsize=(3*4, rows*4))
        if num_moves == 1:
            axes = [axes]
        if rows == 1:
            axes = [axes]
        
        axes = axes.flatten()
        
        for i, move in enumerate(self.history):
            if i >= len(axes):
                break
            
            board = move['state'].reshape(3, 3)
            player = move['player']
            action = move['action']
            
            ax = self.plot_board(board, axes[i], highlight_action=action)
            ax.set_title(f"Move {i+1}: Player {'X' if player == 1 else 'O'} at {action}")
        
        # 隐藏多余的子图
        for i in range(num_moves, len(axes)):
            axes[i].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path)
            print(f"游戏历史已保存到 {save_path}")
        
        plt.close()
    
    def plot_results(self, save_path=None):
        """绘制游戏结果统计
        
        Args:
            save_path: 保存路径（可选）
        """
        if self.results['total_games'] == 0:
            print("没有游戏结果可绘制")
            return
        
        # 计算百分比
        x_win_rate = self.results['x_wins'] / self.results['total_games'] * 100
        o_win_rate = self.results['o_wins'] / self.results['total_games'] * 100
        draw_rate = self.results['draws'] / self.results['total_games'] * 100
        
        # 创建饼图
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
        
        # 饼图
        labels = ['X Wins', 'O Wins', 'Draws']
        sizes = [x_win_rate, o_win_rate, draw_rate]
        colors = ['blue', 'red', 'gray']
        explode = (0.1, 0, 0)  # 突出显示X获胜
        
        ax1.pie(sizes, explode=explode, labels=labels, colors=colors,
               autopct='%1.1f%%', shadow=True, startangle=90)
        ax1.axis('equal')  # 保证饼图是圆的
        ax1.set_title(f'Game Results (Total: {self.results["total_games"]})')
        
        # 条形图
        ax2.bar(labels, [self.results['x_wins'], self.results['o_wins'], self.results['draws']],
               color=colors)
        ax2.set_title('Game Results Count')
        ax2.set_ylabel('Number of Games')
        
        # 添加数值标签
        for i, v in enumerate([self.results['x_wins'], self.results['o_wins'], self.results['draws']]):
            ax2.text(i, v + 0.1, str(v), ha='center')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path)
            print(f"游戏结果统计已保存到 {save_path}")
        
        plt.close()
    
    def save_game_log(self, save_dir="./demo_tic-tac-toe/logs"):
        """保存游戏日志
        
        Args:
            save_dir: 保存目录
        """
        os.makedirs(save_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = os.path.join(save_dir, f"game_log_{timestamp}.txt")
        
        with open(log_path, 'w') as f:
            f.write(f"Game Log - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("="*50 + "\n\n")
            
            # 记录每一步
            for i, move in enumerate(self.history):
                board = move['state'].reshape(3, 3)
                player = move['player']
                action = move['action']
                
                f.write(f"Move {i+1}: Player {'X' if player == 1 else 'O'} at {action}\n")
                f.write("Board:\n")
                for row in board:
                    f.write("  " + " | ".join(['X' if x == 1 else 'O' if x == -1 else ' ' for x in row]) + "\n")
                f.write("\n")
            
            # 记录结果
            f.write("Game Result:\n")
            f.write(f"Total Games: {self.results['total_games']}\n")
            f.write(f"X Wins: {self.results['x_wins']} ({self.results['x_wins']/self.results['total_games']*100:.1f}%)\n")
            f.write(f"O Wins: {self.results['o_wins']} ({self.results['o_wins']/self.results['total_games']*100:.1f}%)\n")
            f.write(f"Draws: {self.results['draws']} ({self.results['draws']/self.results['total_games']*100:.1f}%)\n")
        
        print(f"游戏日志已保存到 {log_path}")
        return log_path
    
    def generate_training_report(self, stats, save_dir="reports"):
        """生成训练报告
        
        Args:
            stats: 训练统计数据
            save_dir: 保存目录
        """
        os.makedirs(save_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = os.path.join(save_dir, f"training_report_{timestamp}.png")
        
        # 创建包含多个图表的报告
        fig = plt.figure(figsize=(15, 15))
        
        # 1. 胜率曲线
        ax1 = plt.subplot(3, 2, 1)
        ax1.plot(stats['wins_x'], label='Player X Wins')
        ax1.plot(stats['wins_o'], label='Player O Wins')
        ax1.plot(stats['draws'], label='Draws')
        ax1.set_title('Win Rates Over Time')
        ax1.set_xlabel('100 Episodes')
        ax1.set_ylabel('Rate')
        ax1.legend()
        ax1.grid(True)
        
        # 2. 累积胜率
        ax2 = plt.subplot(3, 2, 2)
        cum_wins_x = np.cumsum(stats['wins_x'])
        cum_wins_o = np.cumsum(stats['wins_o'])
        cum_draws = np.cumsum(stats['draws'])
        total = np.arange(1, len(cum_wins_x) + 1)
        
        ax2.plot(cum_wins_x / total, label='Player X Cumulative Win Rate')
        ax2.plot(cum_wins_o / total, label='Player O Cumulative Win Rate')
        ax2.plot(cum_draws / total, label='Cumulative Draw Rate')
        ax2.set_title('Cumulative Rates Over Time')
        ax2.set_xlabel('100 Episodes')
        ax2.set_ylabel('Cumulative Rate')
        ax2.legend()
        ax2.grid(True)
        
        # 3. Q表大小曲线
        ax3 = plt.subplot(3, 2, 3)
        ax3.plot(stats['q_table_size_x'], label='Player X Q-Table Size')
        ax3.plot(stats['q_table_size_o'], label='Player O Q-Table Size')
        ax3.set_title('Q-Table Size Over Time')
        ax3.set_xlabel('100 Episodes')
        ax3.set_ylabel('Number of States')
        ax3.legend()
        ax3.grid(True)
        
        # 4. 探索率曲线
        ax4 = plt.subplot(3, 2, 4)
        ax4.plot(stats['epsilon_x'], label='Player X Epsilon')
        ax4.plot(stats['epsilon_o'], label='Player O Epsilon')
        ax4.set_title('Epsilon Decay Over Time')
        ax4.set_xlabel('100 Episodes')
        ax4.set_ylabel('Epsilon')
        ax4.legend()
        ax4.grid(True)
        
        # 5. 胜率分布直方图
        ax5 = plt.subplot(3, 2, 5)
        ax5.hist([stats['wins_x'], stats['wins_o'], stats['draws']], 
                bins=20, label=['Player X Wins', 'Player O Wins', 'Draws'],
                alpha=0.7, color=['blue', 'red', 'gray'])
        ax5.set_title('Win Rate Distribution')
        ax5.set_xlabel('Rate')
        ax5.set_ylabel('Frequency')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        
        # 6. 结果摘要
        ax6 = plt.subplot(3, 2, 6)
        ax6.axis('off')
        
        # 计算最终统计
        final_x_win_rate = stats['wins_x'][-1] if stats['wins_x'] else 0
        final_o_win_rate = stats['wins_o'][-1] if stats['wins_o'] else 0
        final_draw_rate = stats['draws'][-1] if stats['draws'] else 0
        
        summary_text = (
            "Training Summary\n" +
            "==============\n\n" +
            f"Final X Win Rate: {final_x_win_rate:.2f}\n" +
            f"Final O Win Rate: {final_o_win_rate:.2f}\n" +
            f"Final Draw Rate: {final_draw_rate:.2f}\n\n" +
            f"Final X Q-Table Size: {stats['q_table_size_x'][-1]}\n" +
            f"Final O Q-Table Size: {stats['q_table_size_o'][-1]}\n\n" +
            f"Final X Epsilon: {stats['epsilon_x'][-1]:.4f}\n" +
            f"Final O Epsilon: {stats['epsilon_o'][-1]:.4f}\n"
        )
        
        ax6.text(0.5, 0.5, summary_text, fontsize=12, 
                ha='center', va='center', family='monospace')
        
        plt.tight_layout()
        plt.savefig(report_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"训练报告已保存到 {report_path}")
        return report_path

# 测试可视化功能
if __name__ == "__main__":
    from tic_tac_toe import TicTacToeEnv
    
    # 创建环境和可视化器
    env = TicTacToeEnv()
    visualizer = TicTacToeVisualizer()
    
    # 模拟一场游戏
    state = env.reset()
    done = False
    
    while not done:
        valid_actions = env.get_valid_actions()
        action = valid_actions[np.random.choice(len(valid_actions))]
        
        # 记录移动
        visualizer.record_move(state.copy(), env.current_player, action)
        
        # 执行动作
        state, reward, done, info = env.step(action)
    
    # 记录结果
    visualizer.record_result(info['winner'])
    
    # 测试可视化功能
    print("测试绘制棋盘...")
    fig, ax = plt.subplots(figsize=(6, 6))
    board = env.board
    visualizer.plot_board(board, ax)
    plt.title("Final Board State")
    plt.savefig("./demo_tic-tac-toe/logs/test_board.png")
    plt.close()
    
    print("测试绘制游戏历史...")
    visualizer.plot_game_history("./demo_tic-tac-toe/logs/test_game_history.png")
    
    print("测试绘制结果统计...")
    visualizer.plot_results("./demo_tic-tac-toe/logs/test_results.png")
    
    print("测试保存游戏日志...")
    visualizer.save_game_log()
    
    print("可视化功能测试完成！")