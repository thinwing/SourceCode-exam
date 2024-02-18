import rpy2.robjects.packages as rpackages
from rpy2.robjects import numpy2ri
# Rのインストールを起動
utils = rpackages.importr('utils')

# 'kernlab'パッケージをインストール
utils.install_packages('kernlab')