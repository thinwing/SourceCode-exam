import pandas as pd
import random

# タイムゾーンのリストとその順序
timezones = ["E", "C", "CM", "MC", "MC", "Mm", "M", "MP", "P", "H"]

# タイムゾーンの順序を辞書に変換
timezone_order = {tz: i for i, tz in enumerate(timezones)}

# CSVファイルを読み込む
df = pd.read_csv('ElectionData.csv')

# タイムゾーンの順序でソート
df['Order'] = df['TIME_ZONE'].map(timezone_order)
df = df.sort_values(by='Order')

# タイムゾーンごとにランダムにシャッフル
result_df = pd.DataFrame(columns=df.columns)

for tz in timezones:
    subset = df[df['TIME_ZONE'] == tz]
    shuffled_subset = subset.sample(frac=1).reset_index(drop=True)
    result_df = pd.concat([result_df, shuffled_subset], ignore_index=True)

# 'Order'列を削除
result_df = result_df.drop(columns=['Order'])

# 新しいCSVファイルに保存
result_df.to_csv('SortedElectionData.csv', index=False)
