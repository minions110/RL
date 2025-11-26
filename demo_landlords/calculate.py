def calculate_rewards(self, action, next_state, done):
    """计算奖励"""
    rewards = {'landlord': 0, 'farmerA': 0, 'farmerB': 0}
    current_role = self.players[self.current_player]
    
    # 即时奖励
    if done:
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