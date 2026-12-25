"""Mixed Group Ranks (Melnik et al., 2004)."""

from itertools import combinations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

BRANCHES = {
    "T5": ["T1", "T2"],
    "T6": ["T1", "T2", "T3"],
    "T7": ["T1", "T2", "T4"],
}


def ranks(scores):
    return rankdata(-scores, axis=1, method="average")


def design(scores, subsets):
    """每个图像、候选类别、非空分支子集各有一个最佳名次。"""
    order = {name: ranks(x) for name, x in scores.items()}
    return np.stack([np.minimum.reduce([order[key] for key in group])
                     for group in subsets], axis=-1)


def fit(name, scores, y):
    branches = BRANCHES[name]
    subsets = [list(group) for k in range(1, len(branches) + 1)
               for group in combinations(branches, k)]
    x = design(scores, subsets)
    target = (np.arange(x.shape[1]) == y[:, None]).ravel()
    x = x.reshape(-1, len(subsets))

    # 无截距，logit = -J。把损失和梯度同时交给有非负约束的优化器。
    def objective(w):
        cost = np.einsum("ij,j->i", x, w)
        loss = np.logaddexp(0, -cost) + cost * target
        return loss.mean(), np.einsum("ij,i->j", x, target - expit(-cost)) / len(cost)

    result = minimize(objective, np.zeros(len(subsets)), method="L-BFGS-B",
                      jac=True, bounds=[(0, None)] * len(subsets),
                      options={"ftol": 1e-13, "gtol": 1e-9})
    if not result.success:
        raise RuntimeError(result.message)
    return dict(branches=branches, subsets=subsets, weights=result.x.tolist(),
                n_records=len(target), cross_entropy=float(result.fun),
                iterations=int(result.nit), convergence=str(result.message),
                ranks="average", tie_break="first in class order")


def cost(scores, model):
    return np.einsum("ijk,k->ij", design(scores, model["subsets"]), model["weights"])
