"""Interface du KNN (composants Streamlit). Les calculs sont dans knn.backend."""
from .components import k_search, neighbors, plot_k_curve, settings

__all__ = ["settings", "k_search", "plot_k_curve", "neighbors"]
