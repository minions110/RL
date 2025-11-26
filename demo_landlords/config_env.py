import numpy as np
from collections import defaultdict
from enum import Enum

class CardType(Enum):
    SINGLE = 1      # 单张
    PAIR = 2        # 对子
    TRIPLE = 3      # 三张
    TRIPLE_WITH_ONE = 4    # 三带一
    TRIPLE_WITH_TWO = 5    # 三带二
    STRAIGHT = 6    # 顺子
    STRAIGHT_PAIRS = 7     # 连对
    AIRPLANE = 8    # 飞机
    BOMB = 9        # 炸弹
    ROCKET = 10     # 火箭

class DouDizhuEnv:
    def _init_cards(self):
        """初始化所有牌"""
        # 花色
        suits = ['♦', '♣', '♥', '♠']
        # 点数
        ranks = ['3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K', 'A', '2']
        
        # 生成所有牌
        cards = [f'{suit}{rank}' for suit in suits for rank in ranks]
        # 添加大小王
        cards.extend(['小王', '大王'])
        
        return np.array(cards)
    
    def __init__(self):
        self.cards = self._init_cards()
        self.players = ['landlord', 'farmerA', 'farmerB']
        self.hands = {}
        self.bottom_cards = []  # 底牌
        self.played_cards = {'landlord': [], 'farmerA': [], 'farmerB': []}  # 各玩家出牌历史
        self.known_cards = {'landlord': set(), 'farmerA': set(), 'farmerB': set()}  # 各玩家已知牌
        self.current_player = 0
        self.last_play = None
        self.last_player = -1
        self.done = False
        self.winner = None
        
    def reset(self):
        """重置环境，包含底牌处理"""
        np.random.shuffle(self.cards)
        
        # 将numpy数组转换为Python列表再进行操作
        cards_list = self.cards.tolist()
        
        # 发牌：农民各17张，地主20张（17+3底牌）
        self.hands = {
            'farmerA': cards_list[:17],
            'farmerB': cards_list[17:34],
            'landlord': cards_list[34:51]  # 初始只有3张
        }
        self.bottom_cards = cards_list[51:54]  # 3张底牌
        
        # 地主获得底牌
        self.hands['landlord'].extend(self.bottom_cards)
        
        # 初始化已知信息
        self._init_known_cards()
        
        self.current_player = 0
        self.last_play = None
        self.last_player = -1
        self.done = False
        self.winner = None
        
        return self._get_state()
    
    def _init_known_cards(self):
        """初始化各玩家已知的牌"""
        # 所有玩家都知道底牌是什么（在斗地主中，底牌是明牌）
        for role in self.players:
            self.known_cards[role] = set(self.bottom_cards)
            
        # 初始化各玩家已知的牌
        for role, hand in self.hands.items():
            self.known_cards[role].update(hand)
    
    def _get_state(self):
        """获取当前状态表示"""
        from state_represent import StateRepresentation
        state_rep = StateRepresentation()
        return state_rep.get_state(self)
    
    def step(self, action):
        """执行动作，更新已知信息"""
        current_role = self.players[self.current_player]
        
        if action:  # 如果不是不出牌
            # 从手牌中移除出的牌
            for card in action:
                self.hands[current_role].remove(card)
            
            # 记录出牌历史
            self.played_cards[current_role].extend(action)
            
            # 所有玩家都知道这次出的牌
            for role in self.players:
                self.known_cards[role].update(action)
            
            self.last_play = action
            self.last_player = self.current_player
        
        # 转到下一个玩家
        self.current_player = (self.current_player + 1) % 3
        
        # 检查游戏是否结束
        self._check_game_over()
        
        # 计算奖励
        rewards = self.calculate_rewards(action)
        
        next_state = self._get_state()
        done = self.done
        
        return next_state, rewards, done
    
    def calculate_rewards(self, action):
        """计算奖励"""
        rewards = {'landlord': 0, 'farmerA': 0, 'farmerB': 0}
        current_role = self.players[(self.current_player - 1) % 3]  # 当前玩家是上一个执行动作的
        
        # 即时奖励
        if self.done:
            if self.winner == 'landlord':
                rewards['landlord'] = 100
                rewards['farmerA'] = -50
                rewards['farmerB'] = -50
            else:  # 农民胜利
                rewards['landlord'] = -100
                rewards['farmerA'] = 50
                rewards['farmerB'] = 50
        
        # 策略奖励
        if action:  # 如果出牌
            # 出完手牌的奖励
            if len(self.hands[current_role]) == 0:
                rewards[current_role] += 20
            
            # 使用炸弹的奖励
            if self._is_bomb(action):
                rewards[current_role] += 5
                
            # 压制对手的奖励
            if self.last_play and self._suppress_opponent(action, self.last_play):
                rewards[current_role] += 3
        
        # 合作奖励（针对农民）
        if current_role.startswith('farmer'):
            partner = 'farmerB' if current_role == 'farmerA' else 'farmerA'
            # 如果帮助同伴出牌
            if self._help_partner(action, partner):
                rewards[current_role] += 2
                rewards[partner] += 1
        
        return rewards
    
    def _is_bomb(self, cards):
        """判断是否为炸弹"""
        # 简单实现，实际需要根据牌型判断
        return len(cards) == 4 and len(set([c[1:] if len(c) > 2 else c[1] for c in cards])) == 1
    
    def _suppress_opponent(self, action, last_play):
        """判断是否压制对手"""
        # 简化实现
        return True
    
    def _help_partner(self, action, partner):
        """判断是否帮助同伴"""
        # 简化实现
        return True
    
    def _check_game_over(self):
        """检查游戏是否结束"""
        for role, hand in self.hands.items():
            if len(hand) == 0:
                self.done = True
                self.winner = role
                break
