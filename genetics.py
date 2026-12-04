from dataclasses import dataclass, field
import numpy as np
import random
import game
import simple_ai

@dataclass
class GeneticOptimizer:
    board_size: int = 4

    generation: int = 1
    parameter_count: int = 5

    population_size: int = 30
    elites_size: int = 2
    immigrants_size: int = 5
    tournament_size: int = 3

    census_iteration_count: int = 4

    mutation_chance: float = 0.4

    best_individual: tuple = field(init=False)
    best_score: int = field(init=False)
    average_score: int = field(init=False)

    best_scores: list = field(init=False)
    average_scores: list = field(init=False)

    population: list[tuple[float, float, float, float, float]] = field(default_factory=list)
    seeds: list = field(init=False)
    fitness_census: dict = field(init=False)
    board_config: game.BoardConfig = field(init=False)
    environment: game.GameEnvironment = field(init=False)

    def __post_init__(self):
        self.seeds = [10 * (i+1) for i in range(self.census_iteration_count)]
        self.best_scores = []
        self.average_scores = []
        self.board_config = game.BoardConfig(size=self.board_size)
        self.environment = game.GameEnvironment(board_config=self.board_config)
        self.create_population()
        self.update_stats()
        
    def create_individual(self):
        return tuple(float(i) for i in np.random.dirichlet([1, 1, 1, 1, 1]))

    def create_population(self):
        remaining_spots = self.population_size - len(self.population)
        for _ in range(remaining_spots):
            self.population.append(self.create_individual())

    def update_stats(self):
        self.fitness_census = self.create_fitness_census()
        test_key = lambda x: self.fitness_census[x][0]
        self.population.sort(key=test_key)
        
        self.best_individual = self.population[-1]
        self.best_score = self.fitness_census[self.best_individual][0]

        self.best_scores.append(self.best_score)
        self.average_scores.append(self.average_score)

    def test_fitness(self, individual):
        individual_ai = simple_ai.HeuristicsAI(self.environment, *individual)
        total_score = 0
        highest_score = 0

        for seed in self.seeds:
            self.environment.rng.seed(seed)
            current_hash = self.environment.reset()

            while True:
                current_action = individual_ai.choose_action(current_hash)
                if current_action is None: break
                current_hash, reward = individual_ai.step(current_action)
            
            total_score += self.environment.score

            if self.environment.score > highest_score:
                highest_score = self.environment.score
        
        average_score = total_score / self.census_iteration_count
        return (average_score, highest_score)

    def create_fitness_census(self):
        fitness_record = {}
        record_count = 0

        loading_marks = 0
        total_loading_marks = 25

        total_score = 0

        print("Starting census...")
        print(f"/{"-" * total_loading_marks}\\\n|", end = "")

        for individual in self.population:
            record = self.test_fitness(individual)

            total_score += record[0]

            fitness_record[individual] = record
            record_count += 1

            record_ratio = record_count / self.population_size
            current_loading_marks = round(total_loading_marks * record_ratio)

            if current_loading_marks > loading_marks:
                extra_marks = current_loading_marks - loading_marks
                loading_marks = current_loading_marks
                print("#" * extra_marks, end = "", flush = True)

        self.average_score = total_score / self.population_size

        print(f"|\n\\{"-" * total_loading_marks}/")
        print("Census completed.")
        return fitness_record

    def choose_parent(self):
        best_parent_score = 0
        best_parent = ()

        for _ in range(self.tournament_size):
            competitor = random.choice(self.population)
            
            test_results = self.fitness_census[competitor]
            average_score = test_results[0]

            if average_score > best_parent_score:
                best_parent_score = average_score
                best_parent = competitor
        
        return best_parent

    def create_child(self):
        parent_1 = self.choose_parent()
        parent_2 = self.choose_parent()
        child = ()

        for i in range(self.parameter_count):
            parameter = random.choice((parent_1[i], parent_2[i]))
            child += (parameter,)
        
        return self.mutate_child(child)
    
    def mutate_child(self, child):
        if random.random() >= self.mutation_chance:
            return child
    
        random_individual = np.random.dirichlet([1, 1, 1, 1, 1])
        mutation_strength = random.uniform(0.1, 0.3)

        mutated = ((1 - mutation_strength) * np.array(child) + mutation_strength * random_individual)
        return tuple(float(x) for x in mutated)

    def create_next_generation(self):
        new_population = self.population[-self.elites_size:].copy()

        for _ in range(self.immigrants_size):
            new_population.append(self.create_individual())

        for _ in range(self.population_size - self.elites_size - self.immigrants_size):
            new_population.append(self.create_child())
        
        self.population = new_population
        self.update_stats()

        self.generation += 1

    def analyze_population(self):
        print("-" * 50)
        print(f"RESULTS FOR GENERATION {self.generation}:")
        print(f"Average score per individual: {round(self.average_score, 2)}")
        print(f"Best score in generation: {round(self.best_score, 2)}")
        print(f"Best individual in the generation: {tuple(round(x, 5) for x in self.best_individual)}")
        print("-" * 50)

        with open("C:/Users/HP/Downloads/stats.txt", "w") as f:
            f.write("\n".join([str(ind) for ind in self.population]))