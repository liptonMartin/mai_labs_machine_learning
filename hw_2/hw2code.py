from collections import Counter
from math import ceil

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


def find_best_split(feature_vector, target_vector):
    r"""
    Под критерием Джини здесь подразумевается следующая функция:
    $$Q(R) = -\frac {|R_l|}{|R|}H(R_l) -\frac {|R_r|}{|R|}H(R_r)$$,
    $R$ — множество объектов, $R_l$ и $R_r$ — объекты, попавшие в левое и правое поддерево,
     $H(R) = 1-p_1^2-p_0^2$, $p_1$, $p_0$ — доля объектов класса 1 и 0 соответственно.

    Указания:
    * Пороги, приводящие к попаданию в одно из поддеревьев пустого множества объектов, не рассматриваются.
    * В качестве порогов нужно брать среднее двух соседних (при сортировке) значений признака.
    * Поведение функции в случае константного признака может быть любым.
    * При одинаковых приростах Джини нужно выбирать минимальный сплит.
    * За наличие в функции циклов балл будет снижен. Векторизуйте! :)

    :param feature_vector: вещественнозначный вектор значений признака
    :param target_vector: вектор классов объектов,  len(feature_vector) == len(target_vector)

    :return thresholds: отсортированный по возрастанию вектор со всеми возможными порогами, по которым объекты можно
     разделить на две различные подвыборки, или поддерева
    :return ginis: вектор со значениями критерия Джини для каждого из порогов в thresholds len(ginis) == len(thresholds)
    :return threshold_best: оптимальный порог (число)
    :return gini_best: оптимальное значение критерия Джини (число)
    """
    feature_vector = np.asarray(feature_vector, dtype=float)
    target_vector = np.asarray(target_vector)
    order = np.argsort(feature_vector)
    values = feature_vector[order]
    split_indices = np.flatnonzero(values[:-1] < values[1:])

    if split_indices.size == 0:
        return np.array([]), np.array([]), None, None

    left_values = values[split_indices]
    right_values = values[split_indices + 1]
    thresholds = (left_values + right_values) / 2

    # Накопленная сумма даёт число объектов одного класса слева от каждого порога.
    positives = np.cumsum(target_vector[order] == target_vector[0])
    left_size = split_indices + 1
    right_size = len(values) - left_size
    left_positive = positives[split_indices]
    right_positive = positives[-1] - left_positive

    # Для бинарного случая H = 2 * p * (1 - p).
    left_impurity = left_positive * (left_size - left_positive) / left_size
    right_impurity = right_positive * (right_size - right_positive) / right_size
    ginis = -2 * (left_impurity + right_impurity) / len(values)

    best = np.isclose(ginis, ginis.max(), rtol=0, atol=1e-15).argmax()
    return thresholds, ginis, thresholds[best], ginis[best]


class DecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if any(kind not in ("real", "categorical") for kind in feature_types):
            raise ValueError("There is unknown feature type")

        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        node["type"] = "terminal"
        node["class"] = Counter(sub_y).most_common(1)[0][0]

        if np.all(sub_y == sub_y[0]) or len(sub_y) < self._min_samples_split:
            return
        if self.max_depth is not None and depth >= self.max_depth:
            return
        if len(sub_y) < 2 * self._min_samples_leaf:
            return

        feature_best = None
        gini_best = -np.inf
        for feature, feature_type in enumerate(self.feature_types):
            column = sub_X[:, feature]
            if feature_type == "categorical":
                counts = Counter(column)
                positive_counts = Counter(column[sub_y == self.classes_[-1]])
                categories = sorted(counts, key=lambda category: positive_counts[category] / counts[category])
                ranks = {category: rank for rank, category in enumerate(categories)}
                feature_vector = np.array([ranks[category] for category in column])
            else:
                feature_vector = column.astype(float)

            thresholds, ginis, threshold, gini = find_best_split(feature_vector, sub_y)
            if threshold is None:
                continue

            if self._min_samples_leaf > 1:
                left_sizes = np.searchsorted(np.sort(feature_vector), thresholds)
                valid = (left_sizes >= self._min_samples_leaf) & (len(sub_y) - left_sizes >= self._min_samples_leaf)
                if not valid.any():
                    continue
                thresholds, ginis = thresholds[valid], ginis[valid]
                best = np.isclose(ginis, ginis.max(), rtol=0, atol=1e-15).argmax()
                threshold, gini = thresholds[best], ginis[best]

            if gini > gini_best:
                feature_best = feature
                gini_best = gini
                split = feature_vector < threshold
                threshold_best = threshold
                if feature_type == "categorical":
                    categories_best = {category for category in categories if ranks[category] < threshold}

        if feature_best is None:
            return

        del node["class"]
        node["type"] = "nonterminal"
        node["feature_split"] = feature_best
        if self.feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        else:
            node["categories_split"] = categories_best

        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split], sub_y[split], node["left_child"], depth + 1)
        self._fit_node(sub_X[~split], sub_y[~split], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        if node["type"] == "terminal":
            return node["class"]

        feature = node["feature_split"]
        if self.feature_types[feature] == "real":
            go_left = float(x[feature]) < node["threshold"]
        else:
            go_left = x[feature] in node["categories_split"]
        child = node["left_child"] if go_left else node["right_child"]
        return self._predict_node(x, child)

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        if X.ndim != 2 or X.shape[1] != len(self.feature_types):
            raise ValueError("X must have one column per feature type")
        if y.ndim != 1 or len(y) == 0 or len(X) != len(y):
            raise ValueError("y must contain one label per object")

        self.classes_ = np.unique(y)
        if len(self.classes_) > 2:
            raise ValueError("DecisionTree supports binary classification")

        self._min_samples_split = self.min_samples_split if self.min_samples_split is not None else 2
        self._min_samples_leaf = self.min_samples_leaf if self.min_samples_leaf is not None else 1
        # Доли переводятся в количество объектов по размеру всей обучающей выборки.
        if isinstance(self._min_samples_split, (float, np.floating)):
            self._min_samples_split = ceil(self._min_samples_split * len(y))
        if isinstance(self._min_samples_leaf, (float, np.floating)):
            self._min_samples_leaf = ceil(self._min_samples_leaf * len(y))

        self._tree = {}
        self._fit_node(X, y, self._tree)
        return self

    def predict(self, X):
        return np.array([self._predict_node(x, self._tree) for x in np.asarray(X)], dtype=self.classes_.dtype)
