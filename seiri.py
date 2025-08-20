import pyarrow.parquet as pq
import pandas as pd

# Parquetファイルのパス
file_path = 'your_file.parquet'

# Parquetファイルを読み込む
parquet_file = pq.ParquetFile(file_path)

# スキーマを確認して 'timestamp' 列が存在するか確認
schema = parquet_file.schema
print("Schema:", schema)

# スキーマ内のカラム名を確認
print("Columns:", schema.names)

# 最初の100,000行を読み込むためのバッチサイズを設定
batch_size = 1000
num_rows_to_read = 50000

# 読み込んだデータを保持するためのリスト
data_frames = []

# 行数カウンタ
rows_read = 0

# 行グループを順次読み込み
for i in range(parquet_file.num_row_groups):
    if rows_read >= num_rows_to_read:
        break
    row_group = parquet_file.read_row_group(i)
    df = row_group.to_pandas()
    data_frames.append(df)
    rows_read += len(df)

# 最初の100,000行を抽出
df_combined = pd.concat(data_frames).head(num_rows_to_read)

# インデックスをリセットして 'timestamp' 列をカラムに戻す
df_combined = df_combined.reset_index()

# データフレームのカラム名を再確認
print("Columns after reset_index:", df_combined.columns)

# 'timestamp' 列が存在するか確認
if 'timestamp' not in df_combined.columns:
    raise KeyError("'timestamp' 列が存在しません")

# データフレームの最初の数行を確認
print(df_combined.head())

# 最初の100,000行を含む新しいParquetファイルに保存
df_combined.to_parquet('first_100000_rows.parquet', index=False)

print("抽出完了: first_100,000 rows.parquet")
