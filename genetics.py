from dataclasses import dataclass, field
import random
import game
import simple_ai

@dataclass
class GeneticOptimizer:
    board_size: int = 4

    generation: int = 1
    parameter_count: int = 4

    population_size: int = 30
    elites_size: int = 2
    tournament_size: int = 3

    census_iteration_count: int = 5

    mutation_chance: float = 0.2
    max_mutation: float = 0.1

    best_individual: tuple = field(init=False)
    best_score: int = field(init=False)
    average_score: int = field(init=False)

    best_scores: list = field(init=False)
    average_scores: list = field(init=False)

    seeds: list = field(init=False)
    population: list = field(init=False)
    fitness_census: list = field(init=False)
    board_config: game.BoardConfig = field(init=False)
    environment: game.GameEnvironment = field(init=False)

    def __post_init__(self):
        self.seeds = [10]
        self.best_scores = []
        self.average_scores = []
        self.board_config = game.BoardConfig(size=self.board_size)
        self.environment = game.GameEnvironment(board_config=self.board_config)
        self.population = self.create_population()
        self.update_stats()
        
    def create_individual(self):
        individual = ()
        total_priority = 1

        for i in range(self.parameter_count - 1):
            priority = random.random() * total_priority
            total_priority -= priority
            individual += (priority,)
        individual += (total_priority,)

        return individual

    def create_population(self):
        population = []
        for _ in range(self.population_size):
            population.append(self.create_individual())
        return population

    def update_stats(self):
        self.fitness_census = self.create_fitness_census()
        test_key = lambda x: self.fitness_census[x][0]
        self.population.sort(key=test_key)
        
        self.best_individual = self.population[-1]
        self.best_score = self.fitness_census[self.best_individual][0]

        self.best_scores.append(self.best_score)
        self.average_scores.append(self.average_score)

    def test_fitness(self, individual, testing_size):
        individual_ai = simple_ai.HeuristicsAI(self.environment, *individual)
        total_score = 0
        total_highest_score = 0

        for seed in self.seeds:
            highest_score = 0

            for _ in range(testing_size):
                self.environment.rng.seed(seed)
                current_hash = self.environment.reset()

                while True:
                    current_action = individual_ai.choose_action(current_hash)
                    if current_action is None: break
                    current_hash, reward = individual_ai.step(current_action)
                
                total_score += self.environment.score

                if self.environment.score > highest_score:
                    highest_score = self.environment.score

            total_highest_score += highest_score
        
        average_score = total_score / (testing_size * len(self.seeds))
        average_highest_score = total_highest_score / len(self.seeds)
        return (average_score, average_highest_score)

    def create_fitness_census(self):
        fitness_record = {}
        record_count = 0

        loading_marks = 0
        total_loading_marks = 25

        total_score = 0

        print("Starting census...")
        print(f"/{"-" * total_loading_marks}\\\n|", end = "")

        for individual in self.population:
            record = self.test_fitness(individual, self.census_iteration_count)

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
        mutated_child = ()
        mutated_sum = 0
        
        for i in range(self.parameter_count):
            if random.random() < self.mutation_chance:
                mutation_scale = (2 * random.random() - 1) * self.max_mutation

                mutated_parameter = child[i] + mutation_scale
                mutated_parameter = max(0, min(1, mutated_parameter))
            else:
                mutated_parameter = child[i]

            mutated_sum += mutated_parameter
            mutated_child += (mutated_parameter,)
        
        return tuple(x / mutated_sum for x in mutated_child)

    def create_next_generation(self):
        new_population = self.population[-self.elites_size:].copy()

        for _ in range(self.population_size - self.elites_size):
            new_population.append(self.create_child())

        self.population = new_population
        self.update_stats()

        self.generation += 1

    def analyze_population(self):
        print("-" * 50)
        print(f"RESULTS FOR GENERATION {self.generation}:")
        print(f"Average score per individual: {round(self.average_score, 2)}")
        print(f"Best score in generation: {round(self.best_score, 2)}")
        print(f"Best individual in the generation: {tuple(round(x, 2) for x in self.best_individual)}")
        print("-" * 50)