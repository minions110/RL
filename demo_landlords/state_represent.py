import numpy as np

class StateRepresentation:
    def __init__(self):
        self.card_encoding = self._create_card_encoding()
    
    def _create_card_encoding(self):
        """创建牌的编码字典"""
        suits = ['♠', '♥', '♣', '♦']
        values = ['3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K', 'A', '2']
        card_encoding = {}
        idx = 0
        for value in values:
            for suit in suits:
                card_encoding[f"{suit}{value}"] = idx
                idx += 1
        card_encoding['小王'] = idx
        card_encoding['大王'] = idx + 1
        return card_encoding
    
    def encode_hand(self, hand_cards):
        """编码手牌"""
        hand_vector = np.zeros(54, dtype=np.int8)
        for card in hand_cards:
            if card in self.card_encoding:
                hand_vector[self.card_encoding[card]] = 1
        return hand_vector
    
    def encode_last_play(self, cards):
        """编码上一手牌"""
        play_vector = np.zeros(54, dtype=np.int8)
        if cards:
            for card in cards:
                if card in self.card_encoding:
                    play_vector[self.card_encoding[card]] = 1
        return play_vector
    
    def get_role_encoding(self, role):
        """编码角色"""
        role_vector = np.zeros(3, dtype=np.int8)
        if role == 'landlord':
            role_vector[0] = 1
        elif role == 'farmerA':
            role_vector[1] = 1
        elif role == 'farmerB':
            role_vector[2] = 1
        return role_vector
    
    def encode_known_cards(self, known_cards, role, hands):
        """编码已知牌信息"""
        known_vector = np.zeros(54, dtype=np.int8)
        
        for card in known_cards:
            if card in self.card_encoding:
                known_vector[self.card_encoding[card]] = 1
        
        # 对于未知的牌，用-1表示未知
        unknown_mask = np.ones(54, dtype=np.int8) - known_vector
        known_vector = known_vector * 2 - 1  # 1表示已知存在，-1表示未知
        
        return known_vector
    
    def encode_play_history(self, played_cards, current_role):
        """编码出牌历史"""
        # 编码每个玩家的出牌历史
        landlord_history = self.encode_last_play(played_cards['landlord'])
        farmerA_history = self.encode_last_play(played_cards['farmerA'])
        farmerB_history = self.encode_last_play(played_cards['farmerB'])
        
        return np.concatenate([landlord_history, farmerA_history, farmerB_history])
    
    def get_state(self, env):
        """从环境中获取当前状态表示"""
        current_role = env.players[env.current_player]
        
        # 基础状态
        hand_encoding = self.encode_hand(env.hands[current_role])
        last_play_encoding = self.encode_last_play(env.last_play)
        role_encoding = self.get_role_encoding(current_role)
        
        # 已知牌信息
        known_cards_encoding = self.encode_known_cards(
            env.known_cards[current_role], current_role, env.hands
        )
        
        # 出牌历史
        play_history_encoding = self.encode_play_history(
            env.played_cards, current_role
        )
        
        # 底牌信息
        bottom_cards_encoding = self.encode_last_play(env.bottom_cards)
        
        # 组合状态
        state = np.concatenate([
            hand_encoding,               # 54维: 当前手牌
            last_play_encoding,          # 54维: 上一手牌
            known_cards_encoding,        # 54维: 已知牌信息
            bottom_cards_encoding,       # 54维: 底牌信息
            play_history_encoding,       # 162维: 三方出牌历史
            role_encoding,               # 3维: 角色
            [env.last_player],          # 1维: 上一个出牌玩家
            [len(env.hands['landlord'])],  # 1维: 地主剩余牌数
            [len(env.hands['farmerA'])],   # 1维: 农民A剩余牌数
            [len(env.hands['farmerB'])]    # 1维: 农民B剩余牌数
        ])
        
        return state