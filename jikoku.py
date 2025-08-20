import pandas as pd

# Parquetファイルの読み込み
df = pd.read_parquet('measure2.parquet')

# タイムスタンプのカラム名が 'timestamp' と仮定
# 必要に応じて適切なカラム名に変更してください
df['timestamp'] = pd.to_datetime(df['timestamp'])

# 'timestamp' カラムを使ってグループ化し、最初のデータを抽出
first_occurrence_df = df.groupby('timestamp').first().reset_index()

# 結果を新しいParquetファイルに保存
first_occurrence_df.to_parquet('first_occurrence.parquet', index=False)

print("抽出完了: first_occurrence.parquet")
