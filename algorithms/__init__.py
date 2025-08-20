from .online.gradient_descent import online_learning as grad
from .online.kernel_vector import Kernel
from .online.kernel_vector import RFF

from .evaluation.coverage import cov as coverage
from .evaluation.error import range_error as error
from .evaluation.ground_truth import groundandsame as ground_truth
from .evaluation.ground_truth_toy import groundandsametoy as ground_truth_toy

__all__ = ['grad', 'Kernel', 'RFF', 'coverage', 'error', 'ground_truth', 'ground_truth_toy']