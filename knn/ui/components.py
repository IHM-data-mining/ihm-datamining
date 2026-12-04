"""Interface KNN : composants Streamlit. Affichage et saisie seulement.

Aucun calcul ici : tout passe par knn.backend. Les composants utilisent les
éléments Streamlit standard, pour que l'IHM principale puisse les habiller à sa façon.
Chaque composant prend un préfixe `key` : deux KNN sur une même page ne se mélangent pas.
"""
import matplotlib

matplotlib.use("Agg")  # backend sans fenêtre, adapté à un serveur
import matplotlib.pyplot as plt
import streamlit as st

from ..backend import service

DISTANCES = {"euclidean": "Euclidienne", "manhattan": "Manhattan", "minkowski": "Minkowski"}
WEIGHTS = {"uniform": "Uniforme", "distance": "Pondérée par la distance"}


def settings(key: str = "knn") -> dict:
    """Réglages du KNN. Renvoie les paramètres à passer au backend."""
    S = st.session_state
    k_key = f"{key}_k"
    # Streamlit oublie l'état d'un widget quand la page change : on garde k à part.
    # La recherche du meilleur k (k_search) modifie aussi cette valeur.
    if k_key not in S:
        S[k_key] = S.get(f"{key}_k_saved", 5)
    left, right = st.columns(2)
    params = {
        "k": left.slider("Nombre de voisins (k)", 1, 50, key=k_key,
                         help="Plus k est grand, plus la frontière est lisse."),
        "weights": right.selectbox("Pondération des voisins", list(WEIGHTS), format_func=WEIGHTS.get,
                                   key=f"{key}_weights", help="« Pondérée » : les voisins proches comptent plus."),
        "metric": left.selectbox("Distance", list(DISTANCES), format_func=DISTANCES.get, key=f"{key}_metric"),
    }
    S[f"{key}_k_saved"] = params["k"]
    if params["metric"] == "minkowski":
        params["p"] = right.number_input("Puissance p (Minkowski)", 1.0, 10.0, 3.0, 0.5, key=f"{key}_p",
                                         help="p = 1 donne Manhattan, p = 2 l'euclidienne.")
    return params


def k_search(params: dict, get_train_data, signature=None, key: str = "knn"):
    """Bouton « Trouver le meilleur k », courbe accuracy = f(k), et curseur k placé sur le meilleur.

    get_train_data : fonction sans argument qui renvoie (X_train, y_train) DÉJÀ prétraités.
                     Elle n'est appelée qu'au clic, pour ne pas recalculer à chaque affichage.
    signature      : tout ce dont dépendent les données (jeu, cible, prétraitement, découpage).
                     Si elle change, la courbe affichée est signalée comme périmée.
    """
    S = st.session_state
    curve_key = f"{key}_curve"
    current = (signature, params["metric"], params.get("p"), params["weights"])

    def run():  # callback : exécuté avant le réaffichage, il peut donc déplacer le curseur k
        try:
            X_train, y_train = get_train_data()
            result = service.k_curve(X_train, y_train, params)
        except Exception as error:
            S[curve_key] = {"signature": current, "error": str(error)}
            return
        S[curve_key] = {"signature": current, **result}
        S[f"{key}_k"] = S[f"{key}_k_saved"] = result["best_k"]

    st.button("Trouver le meilleur k", key=f"{key}_k_btn", icon=":material/query_stats:", on_click=run,
              help="Validation croisée à 5 plis sur le Train uniquement : le Test reste inédit.")
    curve = S.get(curve_key)
    if not curve:
        return
    if curve["signature"] != current:
        st.caption("Les réglages ont changé depuis la dernière recherche : relancez-la.")
    elif "error" in curve:
        st.error(f"Recherche impossible : {curve['error']}")
    else:
        plot_k_curve(curve["scores"], curve["best_k"], params["k"])
        st.caption(f"Meilleur k : {curve['best_k']} (accuracy en validation croisée : "
                   f"{curve['scores'][curve['best_k']]:.1%}). Le curseur k a été placé sur cette valeur.")


def plot_k_curve(scores: dict, best_k: int, current_k: int = None):
    """Courbe accuracy en validation croisée selon k."""
    ks, accs = list(scores), list(scores.values())
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    ax.plot(ks, accs, linewidth=2.2, marker="o", markersize=3.5)
    ax.scatter([best_k], [scores[best_k]], s=110, color="#FFB000", edgecolor="#0D1B2A", zorder=3,
               label=f"Meilleur k = {best_k}")
    if current_k in scores and current_k != best_k:
        ax.axvline(current_k, color="#64748B", linestyle="--", linewidth=1.2, label=f"k choisi = {current_k}")
    ax.set_xlabel("k (nombre de voisins)")
    ax.set_ylabel("Accuracy (validation croisée)")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)  # libère la mémoire


def neighbors(table, title: str = None):
    """Tableau des voisins qui ont voté (sortie de backend.neighbors_table)."""
    st.markdown(f"**{title or f'Les {len(table)} voisins qui ont voté'}**")
    st.dataframe(table, hide_index=True,
                 column_config={"Distance": st.column_config.NumberColumn(format="%.4f"),
                                "Poids du vote": st.column_config.NumberColumn(format="%.3g")})
