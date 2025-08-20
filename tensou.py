import shutil
import os
import configuration.config as config


for i in range(config.trial):
    src = "result/text/dim=3/exp_wave/sparse/outlier_rate=0.03/var_type=type5/Iter=3000/alpha=0.9/hal/trial=" + str(i+1) +  "/online/pinball_moreau/γ=0.1/step=0.003/QR/ACI.npz"

    # 新しいディレクトリパス
    dst_dir = "result/text/dim=3/exp_wave/sparse/outlier_rate=0.03/var_type=type5/Iter=5000/alpha=0.9/hal/trial=" + str(i+1) +  "/online/pinball_moreau/γ=0.1/step=0.003/QR"
    #result/text/dim=3/exp_wave/sparse/outlier_rate=0.03/var_type=type3/Iter=3000/alpha=0.9/hal/trial=2/online

# 新しいファイルのパス
    dst = os.path.join(dst_dir, "ACI.npz")

# ディレクトリが存在しない場合は作成
    os.makedirs(dst_dir, exist_ok=True)

# ファイルを転送（コピーして元を削除）
    shutil.move(src, dst)

    print(f"ファイルを {src} から {dst} に移動しました。")