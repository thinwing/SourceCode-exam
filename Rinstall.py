import rpy2.robjects.packages as rpackages
from rpy2.robjects import numpy2ri
import rpy2.robjects as r2
import rpy2.robjects.numpy2ri as npr
# Rのインストールを起動
# これらはACIのプログラムに必要
utils = rpackages.importr('utils')

# 'kernlab'パッケージをインストール
utils.install_packages('kernlab')

utils = rpackages.importr('utils')
if not r2.packages.isinstalled('quantreg'):
    #quantregパッケージをインストールする
    utils.install_packages('quantreg')