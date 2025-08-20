import pandas as pd

# 元データの読み込み
df = pd.read_csv("h216.csv")

# 抽出する列を定義
use_cols = [
    "AGE19X",       # 年齢
    "FAMINC",       # 家計収入
    "POVCAT19",     # 貧困カテゴリ
    "OBTOTV19",     # 外来利用費
    "ERTOT19",      # 救急利用費
    "RXEXP19",      # 薬剤費
    "IPDIS19",       # 入院回数
    "TOTEXP19"
]

# 存在する列だけ選ぶ（MEPSは年度で列が微妙に違うため）
use_cols = [col for col in use_cols if col in df.columns]

# サブセットを作成
df_sub = df[use_cols]

# 新しいCSVに保存
df_sub.to_csv("meps_selected.csv", index=False)

print("選択した列だけのCSVを保存しました:", df_sub.shape)
