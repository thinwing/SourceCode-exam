import numpy as np

array1 = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10,11,12])
array2 = np.array([11, 12, 13, 14, 15, 16, 17, 18, 19, 110,111,112])

# 最後の1/6を取得
last_sixth1 = array1[-int(len(array1) / 6):]
last_sixth2 = array2[-int(len(array2) / 6):]



# 最初の5/6をランダムに4/6と1/6に振り分ける
first_five_sixths_array1 = array1[:-int(len(array1) / 6)]
first_five_sixths_array2 = array2[:-int(len(array2) / 6)]

permutation_indices_array1 = np.random.permutation(len(first_five_sixths_array1))

five_sixths_array1 = array1[permutation_indices_array1]
five_sixths_array2 = array2[permutation_indices_array1]

split_index = int(len(first_five_sixths_array1) * 4/5)

first_part1 = five_sixths_array1[:split_index]
second_part1 = five_sixths_array1[split_index:]

first_part2 = five_sixths_array2[:split_index]
second_part2 = five_sixths_array2[split_index:]

print("Original Array 1:", array1)
print("Original Array 2:", array2)
print("Last 1/6 of Array 1:", last_sixth1)
print("Last 1/6 of Array 2:", last_sixth2)
print("Shuffled First 4/6 of Array 1:", first_part1)
print("Shuffled Last 1/6 of Array 1:", second_part1)
print("Shuffled First 4/6 of Array 2:", first_part2)
print("Shuffled Last 1/6 of Array 2:", second_part2)