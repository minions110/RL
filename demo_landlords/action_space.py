from config_env import CardType

class ActionSpace:
    def __init__(self):
        self.valid_actions = []
        
    def get_valid_actions(self, hand_cards, last_play=None, is_new_round=False):
        """获取合法动作"""
        valid_actions = []
        
        # 不出牌选项
        if not is_new_round and last_play is not None:
            valid_actions.append([])  # 不出
        
        # 生成所有可能的出牌组合
        card_combinations = self._generate_combinations(hand_cards)
        
        for combo in card_combinations:
            if self._is_valid_play(combo, last_play, is_new_round):
                valid_actions.append(combo)
                
        return valid_actions
    
    def _generate_combinations(self, hand_cards):
        """生成所有可能的出牌组合（简化版）"""
        # 这里需要实现完整的斗地主出牌规则
        # 包括单张、对子、顺子、炸弹等
        combinations = []
        # 实现细节...
        return combinations
    
    def _is_valid_play(self, cards, last_play, is_new_round):
        """判断出牌是否合法"""
        if is_new_round or last_play is None:
            return True  # 新回合可以出任何合法牌型
        
        # 比较牌型大小
        current_type = self._get_card_type(cards)
        last_type = self._get_card_type(last_play)
        
        if current_type == CardType.ROCKET:
            return True
        elif current_type == CardType.BOMB and last_type != CardType.BOMB:
            return True
        elif current_type == last_type and self._compare_cards(cards, last_play):
            return True
            
        return False