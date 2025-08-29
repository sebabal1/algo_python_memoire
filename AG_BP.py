import random
import time
import copy
from typing import List, Tuple, Dict
from instances import get_instance_par_categorie

class BinPackingGeneticAlgorithm:
    def __init__(self, items: List[int], capacite_max_boite: int, nom: str,
                 taille_population: int = 50, max_generations: int = 100,
                 probabilite_croisement_pc: float = 0.8, probabilite_mutation_pm: float = 0.1, nb_elites: int = 1):
        self.items = items
        self.capacite_max_boite = capacite_max_boite
        self.nom = nom
        self.n_items = len(items)
        self.taille_population = taille_population
        self.max_generations = max_generations
        self.probabilite_croisement_pc = probabilite_croisement_pc
        self.probabilite_mutation_pm = probabilite_mutation_pm
        self.nb_elites = nb_elites
        
        
        
        # Statistiques
        self.best_fitness_history = []
        self.avg_fitness_history = []
        self.generations_computed = 0
        
    def solve(self) -> Tuple[List[List[int]], int, Dict]:
        """
        Resout le problème de bin packing avec l'algorithme genetique
        Retourne: (solution, nombre de objets, statistiques)
        """
        start_time = time.time()
        
        print("=" * 50)
        print(self.nom)
        print()
        #print(f"Objets: {self.items}")
        # print(f"Capacite des boites: {self.capacite_max_boite}")
        # print(f"Taille de population: {self.taille_population}")
        # print(f"Generations max: {self.max_generations}")
        
        # 1. Initialisation de la population
        population = self._init_population()
        
        best_individual = None
        best_fitness = float('inf')
        
        # 2. Boucle evolutionnaire
        diversity_history = []
        for generation in range(self.max_generations):
            self.generations_computed = generation + 1

            unique_solutions = len({tuple(ind) for ind in population}) # Diversité de la population
            diversity_history.append(unique_solutions) # Historique de la diversité
            
            # 3. evaluation de la population
            fitness_scores = [self._calcul_fitness(individual) for individual in population] # La plus petite valeur est meilleure

            elite_indices = sorted(range(len(fitness_scores)), key=lambda i: fitness_scores[i])[:self.nb_elites] # Indices des meilleurs individus
            elites = [copy.deepcopy(population[i]) for i in elite_indices] # Garder les meilleurs individus
            
            # Mise à jour du meilleur individu
            current_best_idx = fitness_scores.index(min(fitness_scores)) # Index du meilleur individu actuel
            current_best_fitness = fitness_scores[current_best_idx] # Fitness du meilleur individu actuel
            
            if current_best_fitness < best_fitness:
                best_fitness = current_best_fitness
                best_individual = copy.deepcopy(population[current_best_idx])
                #print(f"Generation {generation + 1}: Nouvelle meilleure solution = {best_fitness} objets")
            
            # Statistiques
            avg_fitness = sum(fitness_scores) / len(fitness_scores)
            self.best_fitness_history.append(best_fitness)
            self.avg_fitness_history.append(avg_fitness)
            
            #if generation % 10 == 0:
                #print(f"Generation {generation + 1}: Meilleur = {best_fitness}, Moyenne = {avg_fitness:.2f}")
            
            # 4. Selection
            selected_population = self._selection(population, fitness_scores)
            
            # 5. Croisement
            descendants = self._crossover(selected_population)
            
            # 6. Mutation
            mutated_descendants = self._mutation(descendants)
            
            # 7. Remplacement (nouvelle generation)
            population = elites + mutated_descendants[:self.taille_population - self.nb_elites]
        
        end_time = time.time()
        
        # Conversion de la solution
        solution_finale = self._chromosome_to_objets(best_individual)
        
        stats = {
            'cpu_time': end_time - start_time,
            'generations': self.generations_computed,
            'objets_finaux': len(solution_finale),
            'best_fitness_history': self.best_fitness_history,
            'avg_fitness_history': self.avg_fitness_history,
            'taille_population': self.taille_population,
            'probabilite_croisement_pc': self.probabilite_croisement_pc,
            'probabilite_mutation_pm': self.probabilite_mutation_pm,
            'diversity_history': diversity_history,
            'items': self.items,
        }
        
        return solution_finale, len(solution_finale), stats
    
    def _init_population(self) -> List[List[int]]:
        """
        Initialise la population aleatoirement
        Chaque individu est represente comme une permutation des items
        """
        population = []
        
        for _ in range(self.taille_population):
            # Creer une permutation aleatoire des indices des items
            individual = list(range(self.n_items))
            random.shuffle(individual)
            population.append(individual)
        
        return population
    
    def _calcul_fitness(self, individual: List[int]) -> float:
        """
        Fitness = (MaxBinPossibles + 1) - Nombre de boites utilises
        Plus grand = meilleur
        """
        objets = self._chromosome_to_objets(individual)
        max_objets = len(self.items)  # Max possible: 1 item par bin
        return (max_objets + 1) - len(objets)
    
    def _chromosome_to_objets(self, chromosome: List[int]) -> List[List[int]]:
        """
        Convertit un chromosome (permutation) en solution de objets
        Utilise l'algorithme First Fit
        """
        objets = []
        
        for item_idx in chromosome:
            item_size = self.items[item_idx]
            placed = False
            
            # Essayer de placer dans un bin existant
            for bin_items in objets:
                current_load = sum(self.items[idx] for idx in bin_items)
                if current_load + item_size <= self.capacite_max_boite:
                    bin_items.append(item_idx)
                    placed = True
                    break
            
            # Creer un nouveau bin si necessaire
            if not placed:
                objets.append([item_idx])
        
        return objets
    
    def _selection(self, population: List[List[int]], fitness_scores: List[float]) -> List[List[int]]:
        """
        Selection par tournoi (selection basique)
        """
        selected = []
        tournament_size = 3
        
        for _ in range(self.taille_population):
            # Selection par tournoi
            tournament_indices = random.sample(range(len(population)), 
                                             min(tournament_size, len(population)))
            tournament_fitness = [fitness_scores[i] for i in tournament_indices]
            winner_idx = tournament_indices[tournament_fitness.index(min(tournament_fitness))]
            selected.append(copy.deepcopy(population[winner_idx]))
        
        return selected
    
    def _crossover(self, population: List[List[int]]) -> List[List[int]]:
        """
        Croisement en un point (Order Crossover - OX)
        Croisement basique adapte aux permutations
        """
        descendants = []
        
        for i in range(0, len(population), 2):
            parent1 = population[i]
            parent2 = population[(i + 1) % len(population)]
            
            if random.random() < self.probabilite_croisement_pc:
                enfant1, enfant2 = self._ordre_de_croisement(parent1, parent2)
                descendants.extend([enfant1, enfant2])
            else:
                descendants.extend([copy.deepcopy(parent1), copy.deepcopy(parent2)])
        
        return descendants[:self.taille_population]
    
    def _ordre_de_croisement(self, parent1: List[int], parent2: List[int]) -> Tuple[List[int], List[int]]:
        """
        Order Crossover (OX) - croisement basique pour permutations
        """
        size = len(parent1)
        
        # Choisir deux points de croisement
        start = random.randint(0, size - 1)
        end = random.randint(start + 1, size)
        
        # Creer les enfants
        enfant1 = [-1] * size
        enfant2 = [-1] * size
        
        # Copier la section entre les points de croisement
        enfant1[start:end] = parent1[start:end]
        enfant2[start:end] = parent2[start:end]
        
        # Remplir le reste avec l'ordre de l'autre parent
        self._fill_remaining(enfant1, parent2, start, end)
        self._fill_remaining(enfant2, parent1, start, end)
        
        return enfant1, enfant2
    
    def _fill_remaining(self, child: List[int], parent: List[int], start: int, end: int):
        """Remplit les positions restantes du child avec l'ordre du parent"""
        child_set = set(child[start:end])
        parent_filtered = [item for item in parent if item not in child_set]
        
        # Remplir après la section copiee
        pos = end
        for item in parent_filtered:
            if pos >= len(child):
                pos = 0
            while child[pos] != -1:
                pos = (pos + 1) % len(child)
            child[pos] = item
            pos = (pos + 1) % len(child)
    
    def _mutation(self, population: List[List[int]]) -> List[List[int]]:
        """
        Mutation par echange (swap mutation) - mutation basique
        """
        mutation_population = []
        
        for individual in population:
            mutation_individu = copy.deepcopy(individual)
            
            if random.random() < self.probabilite_mutation_pm:
                # echanger deux positions aleatoires
                pos1 = random.randint(0, len(mutation_individu) - 1)
                pos2 = random.randint(0, len(mutation_individu) - 1)
                # Permuter les deux positions 
                # Exemple: si pos1=1 et pos2=3, on permute les valeurs aux indices 1 et 3
                # On obtient ainsi une nouvelle permutation
                mutation_individu[pos1], mutation_individu[pos2] = mutation_individu[pos2], mutation_individu[pos1]
            
            mutation_population.append(mutation_individu)
        
        return mutation_population

def affichage_solution(solution: List[List[int]], items: List[int], capacite_max_boite: int):
    """Affiche la solution de manière lisible"""
    print(f"\n=== SOLUTION FINALE ===")
    print(f"Nombre d'objets utilises: {len(solution)}")
    print(f"Capacite par boite: {capacite_max_boite}")
    
    total_items = 0
    for i, bin_items in enumerate(solution):
        bin_values = [items[idx] for idx in bin_items]
        total_size = sum(bin_values)
        utilization = (total_size / capacite_max_boite) * 100
        print(f"Bin {i+1}: {bin_values} (total: {total_size}/{capacite_max_boite}, utilisation: {utilization:.1f}%)")
        total_items += len(bin_items)
    
    print(f"Total items places: {total_items}/{len(items)}")
    quality = calculate_solution_quality(solution, items, capacite_max_boite)
    print(f"Taux d'utilisation moyen : {quality:.2%}")

def calculate_solution_quality(solution: List[List[int]], items: List[int], capacite_max_boite: int) -> float:
    """Calcule le taux d'utilisation moyen des boites"""
    #Le calcul du taux d'utilisation moyen des boites permet de mesurer l'efficacité de la solution
    if not solution:
        return 0.0
    total_utilization = 0
    for bin_items in solution:
        # Calculer le poids total de la boite
        bin_weight = sum(items[idx] for idx in bin_items)
        # Ajouter le taux d'utilisation de cette boite on divise le poids total par la capacité maximale de la boite
        total_utilization += bin_weight / capacite_max_boite
    return total_utilization / len(solution)

def print_statistics(stats: Dict):
    """Affiche les statistiques de performance"""
    print(f"\n=== STATISTIQUES ===")
    print(f"Temps CPU: {stats['cpu_time']:.3f} secondes")
    print(f"Generations calculees: {stats['generations']}")
    print(f"objets dans la solution finale: {stats['objets_finaux']}")
    print(f"Taille de population: {stats['taille_population']}")
    print(f"Taux de croisement: {stats['probabilite_croisement_pc']}")
    print(f"Taux de mutation: {stats['probabilite_mutation_pm']}")
    
    if len(stats['best_fitness_history']) > 1:
        improvement = stats['best_fitness_history'][0] - stats['best_fitness_history'][-1]
        print(f"Amelioration totale: {improvement} objets")
    
    print(f"Meilleur fitness final: {stats['best_fitness_history'][-1]}")
    print(f"Fitness moyen final: {stats['avg_fitness_history'][-1]:.2f}")
    print(f"Diversite finale de la population: {stats['diversity_history'][-1]}")


# Exemple d'utilisation
if __name__ == "__main__":
    
    # Permet de charger les instance de catégorie Basic
    instances = get_instance_par_categorie('basic')


    for i, instance in enumerate(instances, 1):
        algo_genetique = BinPackingGeneticAlgorithm(
            items= instance['items'], 
            capacite_max_boite= instance['capacite_max_bac'],
            nom=instance['name'],
            taille_population=4,
            max_generations=20,
            probabilite_croisement_pc=0.7,
            probabilite_mutation_pm=0.1,
            nb_elites=2
        )
        solution, n_objets, stats = algo_genetique.solve()
        print(f"Instance: {instance['name']}, Taille: {len(instance['items'])}, Temps CPU: {stats['cpu_time']:.3f} s")
        # affichage_solution(solution, instance['items'], instance['capacite_max_bac'])
        # print_statistics(stats)
        

    # Permet de charger les instances de catégorie Hard
    instances = get_instance_par_categorie('hard')

    for i, instance in enumerate(instances, 1):
        # Contruction de l'algorithme génétique pour chaque instance
        algo_genetique = BinPackingGeneticAlgorithm(
            items= instance['items'], 
            capacite_max_boite= instance['capacite_max_bac'],
            nom=instance['name'],
            taille_population=4,
            max_generations=20,
            probabilite_croisement_pc=0.7,
            probabilite_mutation_pm=0.1,
            nb_elites=2
        )
        # Permet de récupéré la solution et les statistiques pour les afficher
        solution, n_objets, stats = algo_genetique.solve()
        print(f"Instance: {instance['name']}, Taille: {len(instance['items'])}, Temps CPU: {stats['cpu_time']:.3f} s")
        # TODO: Afficher les solutions complètes
        # affichage_solution(solution, instance['items'], instance['capacite_max_bac'])
        # print_statistics(stats)
    
    