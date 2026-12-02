from functools import lru_cache
import random

class RandomAI:
    def __init__(self, environment):
        self.environment = environment

    def choose_action(self, hash):
        valid_moves = self.environment.get_valid_moves(hash)
        if not valid_moves: return None

        valid_actions = [action for action, new_hash, reward in valid_moves]
        return random.choice(valid_actions)

    def step(self, action):
        new_hash, reward = self.environment.move(action, self.environment.hash)
        self.environment.hash = new_hash
        self.environment.score += reward
        self.environment.spawn_tile()
        return self.environment.get_state(), reward

class HeuristicsAI:
    def __init__(self, environment, w1 = 1, w2 = 0.1, w3 = 0.015, w4 = 0.1):
        self.environment = environment
        self.w1 = w1
        self.w2 = w2
        self.w3 = w3
        self.w4 = w4

    @lru_cache(maxsize=100000)
    def calculate_penalties(self, hash):
        size = self.environment.board_config.size
        monotonic_penalty = 0
        smooth_penalty = 0
        merge_penalty = 0

        for i in range(size):
            row_asc = 0
            row_desc = 0
            col_asc = 0
            col_desc = 0

            last_row_num = -1
            last_col_num = -1

            for j in range(size):
                row_index = size * i + j
                col_index = size * j + i

                row_num = (hash >> (5 * row_index)) & 31
                col_num = (hash >> (5 * col_index)) & 31

                if last_row_num != -1:
                    
                    if last_row_num > row_num:
                        row_asc += last_row_num - row_num
                    else:
                        row_desc += row_num - last_row_num

                    if last_row_num != 0 and row_num != 0:
                        smooth_penalty -= abs(last_row_num - row_num)
                        if last_row_num == row_num: merge_penalty += row_num
                
                if last_col_num != -1:
                    
                    if last_col_num > col_num:
                        col_asc += last_col_num - col_num
                    else:
                        col_desc += col_num - last_col_num

                    if last_col_num != 0 and col_num != 0:
                        smooth_penalty -= abs(last_col_num - col_num)
                        if last_col_num == col_num: merge_penalty += col_num

                last_row_num = row_num
                last_col_num = col_num
            
            monotonic_penalty -= min(row_asc, row_desc)
            monotonic_penalty -= min(col_asc, col_desc)

        return monotonic_penalty, smooth_penalty, merge_penalty

    def evaluate(self, hash):
        size = self.environment.board_config.size
        empty_count = 0
        
        for i in range(size ** 2):
            tile = (hash >> (5 * i)) & 31
            if tile == 0: empty_count += 1
        
        p1 = empty_count
        p2, p3, p4 = self.calculate_penalties(hash)
        return p1 * self.w1 + p2 * self.w2 + p3 * self.w3 + p4 * self.w4

    def choose_action(self, hash):
        valid_moves = self.environment.get_valid_moves(hash)
        if not valid_moves: return None

        best_action = None
        best_value = float("-inf")

        for action, new_hash, reward in valid_moves:
            value = self.evaluate(new_hash)

            if value > best_value:
                best_value = value
                best_action = action

        return best_action

    def step(self, action):
        new_hash, reward = self.environment.move(action, self.environment.hash)
        self.environment.hash = new_hash
        self.environment.score += reward
        self.environment.spawn_tile()
        return self.environment.get_state(), reward
    
class ExpectiMaxAI(HeuristicsAI):
    def __init__(self, environment, w1 = 1, w2 = 0.1, w3 = 0.015, w4 = 0.1, depth = 2, beam_width = 4):
        super().__init__(environment, w1, w2, w3, w4)
        self.depth = depth
        self.beam_width = beam_width
        self.hits = 0
        self.transposition_table = {}
    
    def chance_node(self, hash, depth):
        if (hash, depth, "chance") in self.transposition_table:
            self.hits += 1
            return self.transposition_table[(hash, depth, "chance")]
        if depth == 0: return self.evaluate(hash)

        size = self.environment.board_config.size
        empty_coords = []
        
        for i in range(size ** 2):
            tile = (hash >> (5 * i)) & 31
            if tile == 0: empty_coords.append(i)

        N = len(empty_coords)
        if N == 0: return self.evaluate(hash)

        total = 0

        for empty_coord in empty_coords:
            next_hash =  hash | (1 << (5 * empty_coord))
            total += 0.9 * self.max_node(next_hash, depth)

            next_hash =  hash | (2 << (5 * empty_coord))
            total += 0.1 * self.max_node(next_hash, depth)
        
        result = total / N
        self.transposition_table[(hash, depth, "chance")] = result
        return result

    def max_node(self, hash, depth):
        if (hash, depth, "max") in self.transposition_table:
            self.hits += 1
            return self.transposition_table[(hash, depth, "max")]
        if depth == 0: return self.evaluate(hash)

        valid_moves = self.environment.get_valid_moves(hash)
        if not valid_moves: return self.evaluate(hash)

        beam_hashes = [(new_hash, self.evaluate(new_hash)) for action, new_hash, reward in valid_moves]
        beam_hashes.sort(key = lambda x: x[1])

        result = max(
            self.chance_node(beam_hash, depth-1)
            for beam_hash, hash_score in beam_hashes[-self.beam_width:]
        )

        self.transposition_table[(hash, depth, "max")] = result
        return result

    def choose_action(self, hash):
        valid_moves = self.environment.get_valid_moves(hash)
        if not valid_moves: return None

        best_action = None
        best_value = float("-inf")

        for action, new_hash, reward in valid_moves:
            value = self.chance_node(new_hash, self.depth - 1)

            if value > best_value:
                best_value = value
                best_action = action

        return best_action