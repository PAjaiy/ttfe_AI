from functools import lru_cache
import game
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
    def __init__(self, environment, w1 = 1, w2 = 0, w3 = 0, w4 = 0, w5 = 0):
        self.environment = environment
        self.w1 = w1
        self.w2 = w2
        self.w3 = w3
        self.w4 = w4
        self.w5 = w5

    @lru_cache(maxsize=100000)
    def calculate_parameter(self, row):
        asc = 0
        desc = 0
        smooth = 0
        merge = 0
        empty = 0

        for i in range(self.environment.board_config.size - 1):
            a = (row >> (5 * i)) & 31
            b = (row >> (5 * (i + 1))) & 31

            if a > b: asc += a - b
            else: desc += b - a

            if a and b:
                smooth += -abs(b - a) 
                if a == b: merge += a

            if b == 0: empty += 1

        if row & 31 == 0:
            empty += 1

        return -min(asc, desc), smooth, merge, empty

    def calculate_parameters(self, hash):
        size = self.environment.board_config.size

        empty_cells = 0
        monotonic_penalty = 0
        smooth_penalty = 0
        merge_penalty = 0

        for i in range(size):
            row = game.get_row(hash, i, size)
            column = game.get_column(hash, i, size)

            mono_row, smoo_row, merg_row, empt_row = self.calculate_parameter(row)
            mono_col, smoo_col, merg_col, _ = self.calculate_parameter(column)

            empty_cells += empt_row
            monotonic_penalty += mono_row + mono_col
            smooth_penalty += smoo_row + smoo_col
            merge_penalty += merg_row + merg_col

        return empty_cells, monotonic_penalty, smooth_penalty, merge_penalty

    def corner_penalty(self, hash):
        n = self.environment.board_config.size

        largest = -1
        largest_position = None

        for i in range(n * n):
            tile = (hash >> (5 * i)) & 31

            if tile > largest:
                largest = tile
                largest_position = i

        row, col = divmod(largest_position, n)

        return -min(
            row + col,
            row + (n - 1 - col),
            (n - 1 - row) + col,
            (n - 1 - row) + (n - 1 - col)
        )

    def evaluate(self, hash):
        p1, p2, p3, p4 = self.calculate_parameters(hash)
        p5 = self.corner_penalty(hash)
        return p1 * self.w1 + p2 * self.w2 + p3 * self.w3 + p4 * self.w4 + p5 * self.w5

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
    def __init__(self, environment, w1 = 1, w2 = 0, w3 = 0, w4 = 0, w5 = 0, depth = 2, beam_width = 4):
        super().__init__(environment, w1, w2, w3, w4, w5)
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