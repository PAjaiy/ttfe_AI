from matplotlib import pyplot as plt
import graphics
import time
import pygame
import game
import genetics
import simple_ai
import cProfile

# NOTE: size from 1x1 to 5x5 works, but pass a 5x5 at your own risk 
BOARD_SIZE = 4

def is_float(value):
    try:
        float(value)
        return True
    except ValueError:
        return False

def safe_int_input(message, upper, lower = 1):
    while True:
        out = input(message)
        if out.isdigit() and lower <= int(out) <= upper:
            return int(out)
        print("Input either not an integer or is out of range.")
        
def safe_float_input(message, lower, upper):
    while True:
        out = input(message)
        if is_float(out) and lower <= float(out) <= upper:
            return float(out)
        print("Input either not a floating-point number or is out of range.")

ai_list = ["Random", "Raw Heuristics", "Expectimax", "Raw Heuristics / Expectimax + Genetic Optimization"]

for i in range(len(ai_list)):
    print(f"{i+1}. {ai_list[i]}")

choice_int = safe_int_input(f"Enter a choice (1 - {len(ai_list)}): ", len(ai_list))

def evaluate_ai(ttfe_ai, iteration_count):
    total_moves = 0
    total_score = 0
    highest_score = 0
    total_highest_tile = 0
    highest_tile = 0

    reached_1024 = 0
    reached_2048 = 0
    reached_4096 = 0

    best_history = []

    start = time.perf_counter()

    profiler = cProfile.Profile()
    profiler.enable()

    for iteration_index in range(iteration_count):
        current_hash = ttfe_ai.environment.reset()
        history = [(current_hash, ttfe_ai.environment.score)]

        while True:
            current_action = ttfe_ai.choose_action(current_hash)
            if current_action is None: break

            current_hash, reward = ttfe_ai.step(current_action)
            history.append((current_hash, ttfe_ai.environment.score))
            total_moves += 1

            if total_moves % 100 == 0: print(total_moves)
        
        total_score += ttfe_ai.environment.score

        if ttfe_ai.environment.score > highest_score:
            highest_score = ttfe_ai.environment.score
            best_history = history.copy()

        current_highest_tile = 1 << ttfe_ai.environment.get_highest_tile()
        total_highest_tile += current_highest_tile
        highest_tile = max(highest_tile, current_highest_tile)

        if current_highest_tile >= 1024: reached_1024 += 1
        if current_highest_tile >= 2048: reached_2048 += 1
        if current_highest_tile >= 4096: reached_4096 += 1

        print(f"iteration {iteration_index+1} done!")

    profiler.disable()
    profiler.print_stats(sort="cumulative")

    end = time.perf_counter()

    print("-------------------------RESULTS-------------------------")
    print("iterations done:", iteration_count)
    print("\ntime taken per game (in seconds):", round((end-start) / iteration_count, 2))
    print("time taken per move (in ms):", round(1000 * (end-start) / total_moves, 2))
    print("\naverage moves lasted:", round(total_moves / iteration_count, 2))
    print("average score:", round(total_score / iteration_count, 2))
    print("average highest tile per game:", round(total_highest_tile / iteration_count, 2))
    print("\nhighest score:", highest_score)
    print("highest tile reached:", highest_tile)
    print("\npercent of games with a 1024:", round(reached_1024 * 100 / iteration_count, 2))
    print("percent of games with a 2048:", round(reached_2048 * 100 / iteration_count, 2))
    print("percent of games with a 4096:", round(reached_4096 * 100 / iteration_count, 2))
    print("---------------------------------------------------------")

    option = input("Do you want to see the best play? (enter Q/q to exit)\n")
    if option.lower() != "q":
        pygame.init()

        screen_width = 600
        screen_height = 800
        screen = pygame.display.set_mode((screen_width, screen_height))

        game_object = game.Game(board_config=game.BoardConfig(size=BOARD_SIZE))
        clock = pygame.time.Clock()

        for hash, score in best_history:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    exit()

            game_object.hash = hash

            screen.fill(graphics.CERAMIC)
            game_object.draw_game(screen, score)

            pygame.display.flip()

            clock.tick(2)

        pygame.quit()

def initialize_game():
    board_config = game.BoardConfig(size=BOARD_SIZE)
    environment = game.GameEnvironment(board_config=board_config)
    iteration_count = safe_int_input("Enter the iteration count (1 - 500): ", 500)

    return environment, iteration_count

def accept_weights():
    w1 = safe_float_input("Enter the weight given for empty space (0.0 - 1.0): ", 0, 1)
    w2 = safe_float_input("Enter the weight given for monotonicity (0.0 - 1.0): ", 0, 1)
    w3 = safe_float_input("Enter the weight given for smoothness (0.0 - 1.0): ", 0, 1)
    w4 = safe_float_input("Enter the weight given for mergeability (0.0 - 1.0): ", 0, 1)
    w5 = safe_float_input("Enter the weight given for cornering the largest tile (0.0 - 1.0): ", 0, 1)

    return (w1, w2, w3, w4, w5)

match choice_int:
    case 1:
        environment, iteration_count = initialize_game()
        ttfe_ai = simple_ai.RandomAI(environment)
        evaluate_ai(ttfe_ai, iteration_count)
    
    case 2:
        individual = accept_weights()
        environment, iteration_count = initialize_game()
        ttfe_ai = simple_ai.HeuristicsAI(environment, *individual)
        evaluate_ai(ttfe_ai, iteration_count)
    
    case 3:
        individual = accept_weights()
        depth = safe_int_input("Enter the search depth (1 - 3): ", 3)
        beam_width = safe_int_input("Enter beam width (1 - 4): ", 4)

        environment, iteration_count = initialize_game()
        ttfe_ai = simple_ai.ExpectiMaxAI(environment, *individual, depth = depth, beam_width = beam_width)

        evaluate_ai(ttfe_ai, iteration_count)
    
    case 4:
        population_size = safe_int_input("Enter population size (3 - 1000): ", 1000, 3)
        elites_size = safe_int_input(f"Enter size of the elites (1 - {population_size - 1}): ", population_size - 1)
        immigrants_size = safe_int_input(f"Enter size of the immigrants (1 - {population_size - elites_size - 1}): ", population_size - elites_size - 1)
        tournament_size = safe_int_input(f"Enter size of each tournament (1 - {population_size}): ", population_size)
        census_iteration_count = safe_int_input("Enter number of iterations taken in each census (1 - 500): ", 500)
        evolution_count = safe_int_input("Enter number of evolutions (1 - 100): ", 100)

        population = []
        option = input("Do you want to pre-input weights? (enter Q/q to skip)\n")
        if option.lower() != "q":
            option = input("Do you want to load from 'stats.txt'? (enter Q/q to skip)\n")
            if option.lower() == "q":
                ind_count = safe_int_input(f"Enter number of individuals (1 - {population_size}): ", population_size)
                for i in range(ind_count):
                    print(f"Individual {i+1}:")
                    individual = accept_weights()
                    population.append(individual)
            else:
                try:
                    ind_count = safe_int_input(f"Enter number of individuals (1 - {population_size}): ", population_size)
                    with open("C:/Users/HP/Downloads/stats.txt", "r") as f:
                        for line in f.readlines():
                            individual = ()
                            clean_line = line.strip("\n()").split(",")
                            for param in clean_line:
                                individual += (float(param.strip()),)
                            population.append(individual)
                    population = population[-ind_count:]
                except FileNotFoundError:
                    raise FileNotFoundError("No file found named 'stats.txt'.")
                
        genetic_optim = genetics.GeneticOptimizer(
            population_size = population_size,
            elites_size = elites_size,
            immigrants_size = immigrants_size,
            tournament_size = tournament_size,
            census_iteration_count = census_iteration_count,
            population = population
        )
        genetic_optim.analyze_population()

        for _ in range(evolution_count):
            genetic_optim.create_next_generation()
            genetic_optim.analyze_population()

        option = input("Do you want to see a plot of the average statistics? (enter Q/q to skip)\n")
        if option.lower() != "q":
            generations = range(1, genetic_optim.generation + 1)

            plt.figure(figsize=(10, 6))
            plt.plot(generations, genetic_optim.best_scores, label="Best score", marker="o")
            plt.plot(generations, genetic_optim.average_scores, label="Average score", marker="o")

            plt.xlabel("Generation")
            plt.xticks(generations)
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.show()

        option = input("Do you want to evaluate the best AI? (enter Q/q to skip)\n")
        if option.lower() != "q":
            environment, iteration_count = initialize_game()

            option = input("Do you want to enable depth-searching (Expectimax)? (enter Q/q to skip)\n")
            if option.lower() != "q":
                depth = safe_int_input("Enter the search depth (1 - 3): ", 3)
                beam_width = safe_int_input("Enter beam width (1 - 4): ", 4)
                ttfe_ai = simple_ai.ExpectiMaxAI(environment, *genetic_optim.best_individual, depth = depth, beam_width = beam_width)
            else:
                ttfe_ai = simple_ai.HeuristicsAI(environment, *genetic_optim.best_individual)
            
            evaluate_ai(ttfe_ai, iteration_count)

    case _:
        raise ValueError("Something went wrong with the input.")