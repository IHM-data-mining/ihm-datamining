"""Backend du KNN (calculs uniquement, aucune interface)."""
from .classifier import KNNClassifier, find_best_k
from .service import check_features, create_model, k_curve, neighbors_table, predict_one, train

__all__ = ["KNNClassifier", "find_best_k", "check_features", "create_model", "train",
           "k_curve", "predict_one", "neighbors_table"]
