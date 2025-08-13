mutation_individu = [10, 20, 30, 40, 50]
pos1 = 1  # valeur 20
pos2 = 3  # valeur 40

# Avant l'échange
print(mutation_individu)  # [10, 20, 30, 40, 50]

# Échange
mutation_individu[pos1], mutation_individu[pos2] = mutation_individu[pos2], mutation_individu[pos1]

# Après l'échange
print(mutation_individu)  # [10, 40, 30, 20, 50]