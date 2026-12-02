"""Funções estatísticas analíticas: tabelas de evasão/lift, Information Value (IV) e ROC/Gini/KS."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, roc_curve


def tabela_evasao_por_dimensao(
    df_base: pd.DataFrame, col: str, min_qtd: int = 20
) -> pd.DataFrame:
    """Volume, participação, Hazard Rate semestral e Lift frente à média da base."""
    media_global = df_base["TARGET_EVASAO"].mean()
    tab = (
        df_base.groupby(col, dropna=False, as_index=False)
        .agg(
            QTD_REGISTROS=("RA", "count"),
            EVADIDOS=("TARGET_EVASAO", "sum"),
            TAXA_EVASAO=("TARGET_EVASAO", "mean"),
        )
    )
    tab = tab[tab["QTD_REGISTROS"] >= min_qtd].copy()
    tab["SHARE_%"] = (tab["QTD_REGISTROS"] / len(df_base) * 100).round(2)
    tab["TAXA_EVASAO_%"] = (tab["TAXA_EVASAO"] * 100).round(2)
    tab["LIFT"] = (
        (tab["TAXA_EVASAO"] / media_global).round(2) if media_global > 0 else np.nan
    )
    return tab.sort_values("TAXA_EVASAO", ascending=False).drop(columns=["TAXA_EVASAO"])


def calcular_iv(
    df_base: pd.DataFrame,
    feature: str,
    target: str = "TARGET_EVASAO",
    bins: int = 10,
) -> float:
    """Information Value (IV) com suavização de Laplace, MISSING explícito e anti-inflação de zeros."""
    s = df_base[[feature, target]].copy()
    if len(s) < 50 or s[target].nunique() < 2:
        return 0.0

    is_na = s[feature].isna()
    if pd.api.types.is_numeric_dtype(s[feature]):
        n_uniq = s.loc[~is_na, feature].nunique()
        zero_share = (s.loc[~is_na, feature] == 0).mean() if (~is_na).any() else 0.0

        if n_uniq > bins and zero_share > 0.35:
            pos_mask = (~is_na) & (s[feature] > 0)
            neg_mask = (~is_na) & (s[feature] < 0)
            bucket = pd.Series("MISSING", index=s.index, dtype=object)
            bucket.loc[(~is_na) & (s[feature] == 0)] = "0"
            if neg_mask.any():
                bucket.loc[neg_mask] = "<0"
            if pos_mask.any():
                pos_vals = s.loc[pos_mask, feature]
                is_int_like = np.all(np.isclose(pos_vals, np.round(pos_vals)))
                if is_int_like and pos_vals.nunique() <= 5:
                    bucket.loc[pos_mask] = pos_vals.round().astype(int).astype(str)
                elif is_int_like:
                    bucket.loc[pos_mask] = np.where(
                        pos_vals == 1, "1", np.where(pos_vals == 2, "2", "3+")
                    )
                else:
                    q_pos = min(5, pos_vals.nunique())
                    if q_pos >= 2:
                        try:
                            bucket.loc[pos_mask] = pd.qcut(
                                pos_vals, q=q_pos, duplicates="drop"
                            ).astype(str)
                        except Exception:
                            bucket.loc[pos_mask] = ">0"
                    else:
                        bucket.loc[pos_mask] = ">0"
            s["bucket"] = bucket
        elif n_uniq > bins:
            bucket = pd.Series("MISSING", index=s.index, dtype=object)
            try:
                bucket.loc[~is_na] = pd.qcut(
                    s.loc[~is_na, feature], q=bins, duplicates="drop"
                ).astype(str)
            except Exception:
                bucket.loc[~is_na] = s.loc[~is_na, feature].astype(str)
            s["bucket"] = bucket
        else:
            s["bucket"] = np.where(is_na, "MISSING", s[feature].astype(str))
    else:
        s["bucket"] = np.where(is_na, "MISSING", s[feature].astype(str))

    g = s.groupby("bucket")[target].agg(["count", "sum"])
    g["non_event"] = g["count"] - g["sum"]
    tot_ev, tot_nev = g["sum"].sum(), g["non_event"].sum()
    dist_ev = (g["sum"] + 0.5) / (tot_ev + 0.5 * len(g))
    dist_nev = (g["non_event"] + 0.5) / (tot_nev + 0.5 * len(g))
    woe = np.log(dist_ev / dist_nev)
    return float(((dist_ev - dist_nev) * woe).sum())


def metricas_binarias(y_true, y_score) -> tuple[float, float, float]:
    """Retorna (AUC-ROC, Gini, KS)."""
    if len(y_true) < 30 or pd.Series(y_true).nunique() < 2:
        return np.nan, np.nan, np.nan
    auc = roc_auc_score(y_true, y_score)
    fpr, tpr, _ = roc_curve(y_true, y_score)
    ks = float(np.max(tpr - fpr))
    return round(auc, 4), round(2 * auc - 1, 4), round(ks, 4)


def metricas_calibracao(y_true, y_prob, n_bins: int = 10) -> dict[str, float]:
    """Avalia qualidade probabilística: AUC, Brier Score, Brier Skill Score (%), Log-Loss e ECE (p.p.)."""
    y_arr = np.asarray(y_true, dtype=float)
    p_arr = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    if len(y_arr) < 30 or len(np.unique(y_arr)) < 2:
        return {
            "AUC": np.nan,
            "Brier": np.nan,
            "BSS_%": np.nan,
            "LogLoss": np.nan,
            "ECE_pp": np.nan,
            "Prob_Media_%": np.nan,
            "Taxa_Real_%": np.nan,
            "Erro_Media_pp": np.nan,
        }

    brier = float(brier_score_loss(y_arr, p_arr))
    brier_base = float(brier_score_loss(y_arr, np.full_like(y_arr, y_arr.mean())))
    bss_pct = (1.0 - brier / brier_base) * 100.0 if brier_base > 0 else np.nan
    ll = float(log_loss(y_arr, p_arr))
    auc = float(roc_auc_score(y_arr, p_arr))

    df_tmp = pd.DataFrame({"y": y_arr, "p": p_arr})
    df_tmp["bin"] = pd.qcut(df_tmp["p"], q=n_bins, duplicates="drop")
    g = df_tmp.groupby("bin", observed=False).agg(
        n=("y", "count"), p_mean=("p", "mean"), y_mean=("y", "mean")
    )
    ece_pp = float((g["n"] / len(df_tmp) * (g["p_mean"] - g["y_mean"]).abs()).sum() * 100.0)

    return {
        "AUC": round(auc, 4),
        "Brier": round(brier, 4),
        "BSS_%": round(bss_pct, 1),
        "LogLoss": round(ll, 4),
        "ECE_pp": round(ece_pp, 2),
        "Prob_Media_%": round(float(p_arr.mean() * 100.0), 2),
        "Taxa_Real_%": round(float(y_arr.mean() * 100.0), 2),
        "Erro_Media_pp": round(float((p_arr.mean() - y_arr.mean()) * 100.0), 2),
    }
