"""Validação estatística: Benchmark ML Out-of-Time, GroupKFold por RA e Permutation Importance."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from src.config import CAT_COLS_ML, FEATURES_ML_LIMPAS, PERIODOS_OOT
from src.metrics import metricas_binarias


def preparar_cats_seguro(
    X_tr_in: pd.DataFrame, X_te_in: pd.DataFrame, cols_cat: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Alinha categorias de treino e teste evitando categorias desconhecidas no OOT/fold."""
    X_tr_o, X_te_o = X_tr_in.copy(), X_te_in.copy()
    for c in cols_cat:
        if c in X_tr_o.columns:
            cats = pd.Index(X_tr_o[c].astype(str).unique())
            X_tr_o[c] = pd.Categorical(X_tr_o[c].astype(str), categories=cats)
            s_te = X_te_o[c].astype(str)
            X_te_o[c] = pd.Categorical(s_te.where(s_te.isin(cats)), categories=cats)
    return X_tr_o, X_te_o


def avaliar_score_vs_ml_oot(
    df_hist_scored: pd.DataFrame,
    segmentos_presentes: list[str],
    features_ml: Optional[list[str]] = None,
    cat_cols: Optional[list[str]] = None,
    periodos_oot: Optional[list[str]] = None,
) -> tuple[pd.DataFrame, dict]:
    """Compara Score Calibrado vs. HistGradientBoostingClassifier em OOT (global e por segmento)."""
    feats = features_ml or FEATURES_ML_LIMPAS
    cats = cat_cols or CAT_COLS_ML
    oot = periodos_oot or PERIODOS_OOT

    res_val = []
    artefatos_globais = {
        "modelo_global_ml": None,
        "X_oot_global_ml": None,
        "y_oot_global_ml": None,
        "feats_global_ml": None,
    }

    for seg in ["GLOBAL"] + segmentos_presentes:
        sub = (
            df_hist_scored
            if seg == "GLOBAL"
            else df_hist_scored[df_hist_scored["SEGMENTO_MODELO"] == seg]
        )
        mask_oot = sub["PERIODO_LETIVO"].isin(oot)

        auc_h, _, ks_h = metricas_binarias(sub["TARGET_EVASAO"], sub["SCORE_EVASAO"])
        auc_o, _, ks_o = metricas_binarias(
            sub.loc[mask_oot, "TARGET_EVASAO"], sub.loc[mask_oot, "SCORE_EVASAO"]
        )

        auc_ml, ks_ml = np.nan, np.nan
        sub_tr = sub[~mask_oot]
        sub_te = sub[mask_oot]

        if (
            len(sub_tr) >= 200
            and len(sub_te) >= 50
            and sub_tr["TARGET_EVASAO"].nunique() == 2
            and sub_te["TARGET_EVASAO"].nunique() == 2
        ):
            feats_seg = [c for c in feats if sub_tr[c].dropna().nunique() > 1]
            X_tr, X_te = preparar_cats_seguro(
                sub_tr[feats_seg],
                sub_te[feats_seg],
                [c for c in cats if c in feats_seg],
            )
            clf = HistGradientBoostingClassifier(
                max_iter=200,
                max_depth=5,
                learning_rate=0.06,
                min_samples_leaf=40,
                categorical_features="from_dtype",
                random_state=42,
            )
            clf.fit(X_tr, sub_tr["TARGET_EVASAO"])
            p_te = clf.predict_proba(X_te)[:, 1]
            auc_ml, _, ks_ml = metricas_binarias(sub_te["TARGET_EVASAO"], p_te)
            if seg == "GLOBAL":
                artefatos_globais["modelo_global_ml"] = clf
                artefatos_globais["X_oot_global_ml"] = X_te
                artefatos_globais["y_oot_global_ml"] = sub_te["TARGET_EVASAO"]
                artefatos_globais["feats_global_ml"] = feats_seg

        ef_pct = (
            round((auc_o / auc_ml) * 100, 1)
            if pd.notna(auc_o) and pd.notna(auc_ml) and auc_ml > 0
            else np.nan
        )
        res_val.append(
            {
                "SEGMENTO": seg,
                "N_HIST_LIMPO": len(sub),
                "HAZARD_%": round(sub["TARGET_EVASAO"].mean() * 100, 2),
                "AUC_HIST": auc_h,
                "KS_HIST": ks_h,
                "N_OOT": int(mask_oot.sum()),
                "AUC_OOT_SCORE": auc_o,
                "KS_OOT_SCORE": ks_o,
                "AUC_OOT_ML": auc_ml,
                "KS_OOT_ML": ks_ml,
                "EFICIENCIA_VS_ML_%": ef_pct,
            }
        )

    return pd.DataFrame(res_val), artefatos_globais


def executar_group_kfold_ra(
    df_hist_scored: pd.DataFrame,
    feats_global_ml: list[str],
    cat_cols: Optional[list[str]] = None,
    n_splits: int = 5,
) -> list[float]:
    """Executa GroupKFold agrupado por RA para validação sem vazamento de aluno."""
    cats = cat_cols or CAT_COLS_ML
    gkf = GroupKFold(n_splits=n_splits)
    X_base_gkf = df_hist_scored[feats_global_ml]
    y_gkf = df_hist_scored["TARGET_EVASAO"].values
    groups_ra = df_hist_scored["RA"].values
    aucs_gkf: list[float] = []

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X_base_gkf, y_gkf, groups=groups_ra)):
        X_tr_f, X_va_f = preparar_cats_seguro(
            X_base_gkf.iloc[tr_idx],
            X_base_gkf.iloc[va_idx],
            [c for c in cats if c in feats_global_ml],
        )
        clf_f = HistGradientBoostingClassifier(
            max_iter=150,
            max_depth=5,
            learning_rate=0.06,
            min_samples_leaf=40,
            categorical_features="from_dtype",
            random_state=42 + fold,
        )
        clf_f.fit(X_tr_f, y_gkf[tr_idx])
        p_va = clf_f.predict_proba(X_va_f)[:, 1]
        aucs_gkf.append(float(roc_auc_score(y_gkf[va_idx], p_va)))

    return aucs_gkf


def calcular_permutation_importance_oot(
    modelo_global_ml,
    X_oot_global_ml: pd.DataFrame,
    y_oot_global_ml: pd.Series,
    feats_global_ml: list[str],
    n_repeats: int = 5,
) -> pd.DataFrame:
    """Calcula Permutation Importance (queda de AUC-ROC) no recorte OOT."""
    perm = permutation_importance(
        modelo_global_ml,
        X_oot_global_ml,
        y_oot_global_ml,
        n_repeats=n_repeats,
        random_state=42,
        scoring="roc_auc",
        n_jobs=-1,
    )
    return pd.DataFrame(
        {"Variavel": feats_global_ml, "Importancia_AUC": perm.importances_mean}
    ).sort_values("Importancia_AUC", ascending=False)
