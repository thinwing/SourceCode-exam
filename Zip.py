A = [3, 1, 4, 2]  # サンプルの配列A
B = [3, 5, 7, 2]  # サンプルの配列B

# Aを小さい順にソートし、その順番に従ってBも並べ替える
sorted_pairs = sorted(zip(A, B))
sorted_A, sorted_B = zip(*sorted_pairs)

print("Sorted A:", sorted_A)
print("Sorted B:", sorted_B)