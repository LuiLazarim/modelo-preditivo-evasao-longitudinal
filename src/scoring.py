"""Motor do Score Calibrado (0–100), Probabilidade Estimada, Motivo Acionável, Early Warning e migração."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from src.config import JANELA_CALIBRACAO_PERIODOS


def calibrar_pesos_por_segmento(mat_iv_df: pd.DataFrame) -> pd.DataFrame:
    """Converte a matriz de IV por segmento em pesos inteiros por pilar (soma = 100 pts)."""
    col_req_iv = (
        "QTD_ATEND_CONTEUDO_PROG_44_PER"
        if "QTD_ATEND_CONTEUDO_PROG_44_PER" in mat_iv_df.index
        else "QTD_ATEND_SINAIS_EVASAO_PER"
    )
    pilares_vars = {
        "W_ACADEMICO":   ["MEDIA_PER", "TAXA_REPROVACAO_PER", "DELTA_MEDIA_PER"],
        "W_DOCUMENTAL":  ["QTD_DOCS_PENDENTES"],
        "W_JORNADA":     ["SEMESTRE_PER", "QTD_EVASOES_INST_ANT"],
        "W_FINANCEIRO":  [
            "DELTA_PCT_DESCONTO_PER",
            "VAR_TICKET_LIQ_PER",
            "QTD_BOLSAS_PER",
            "TAXA_PAGAMENTO_PER",
            "INDICE_INADIMPLENCIA_PER",
        ],
        "W_ENGAJAMENTO": [
            "MEDIA_FALTAS_POR_DISC_PER",
            col_req_iv,
            "QTD_ATENDIMENTOS_PER",
        ],
    }
    limites = {
        "W_ACADEMICO":   (25, 40),
        "W_DOCUMENTAL":  (6,  14),
        "W_JORNADA":     (14, 26),
        "W_FINANCEIRO":  (20, 34),
        "W_ENGAJAMENTO": (6,  16),
    }

    registros = []
    for seg in mat_iv_df.columns:
        raw_scores = {}
        for p, vlist in pilares_vars.items():
            if p == "W_ENGAJAMENTO" and seg in ["EaD", "Semidigital"]:
                vlist_use = [col_req_iv, "QTD_ATENDIMENTOS_PER"]
            else:
                vlist_use = vlist
            raw_scores[p] = float(mat_iv_df.loc[vlist_use, seg].clip(upper=1.5).mean())

        tot = sum(raw_scores.values()) or 1.0
        pesos = {p: (v / tot) * 100.0 for p, v in raw_scores.items()}

        for _ in range(10):
            for p, (lo, hi) in limites.items():
                pesos[p] = min(max(pesos[p], lo), hi)
            diff = 100.0 - sum(pesos.values())
            if abs(diff) < 1e-6:
                break
            ajustaveis = [
                p
                for p, (lo, hi) in limites.items()
                if (diff > 0 and pesos[p] < hi) or (diff < 0 and pesos[p] > lo)
            ]
            if not ajustaveis:
                break
            for p in ajustaveis:
                pesos[p] += diff / len(ajustaveis)

        pesos_int = {p: int(round(v)) for p, v in pesos.items()}
        pesos_int["W_ACADEMICO"] += 100 - sum(pesos_int.values())
        pesos_int["SEGMENTO_MODELO"] = seg
        registros.append(pesos_int)

    cols = [
        "SEGMENTO_MODELO",
        "W_ACADEMICO",
        "W_DOCUMENTAL",
        "W_JORNADA",
        "W_FINANCEIRO",
        "W_ENGAJAMENTO",
    ]
    df_p = pd.DataFrame(registros)[cols]

    if (
        "Semipresencial" in df_p["SEGMENTO_MODELO"].values
        and "Presencial (Demais)" in df_p["SEGMENTO_MODELO"].values
    ):
        w_pres = df_p.loc[df_p["SEGMENTO_MODELO"] == "Presencial (Demais)", cols[1:]].values[0]
        df_p.loc[df_p["SEGMENTO_MODELO"] == "Semipresencial", cols[1:]] = w_pres

    df_p["TOTAL"] = df_p[cols[1:]].sum(axis=1)
    df_p["OBSERVACAO"] = np.where(
        df_p["SEGMENTO_MODELO"] == "Semipresencial",
        "Em maturação (herda pesos de Presencial)",
        "Calibrado via IV limpo",
    )
    return df_p


def calcular_score_segmentado(df_in: pd.DataFrame, df_pesos: pd.DataFrame) -> pd.DataFrame:
    """Calcula o Score de Risco (0 a 100), Motivo Acionável e alertas Early Warning."""
    d = df_in.copy()
    mapa_pesos = df_pesos.set_index("SEGMENTO_MODELO").to_dict(orient="index")
    peso_default = df_pesos.set_index("SEGMENTO_MODELO").mean(numeric_only=True).to_dict()

    # 1. Acadêmico (nota 55% + reprovação 30% + queda consecutiva 15%)
    nota = d["NOTA_REF_PER"]
    sev_nota = np.select(
        [nota.isna(), nota < 3.0, nota < 6.0, nota < 7.5],
        [0.35, 1.00, 0.70, 0.25],
        default=0.0,
    )
    rep = d["TAXA_REPROVACAO_PER"]
    sev_rep = np.select(
        [rep.isna(), rep > 0.50, rep > 0.25, rep > 0.0],
        [0.20, 1.00, 0.65, 0.30],
        default=0.0,
    )
    delta_m = d["DELTA_MEDIA_PER"]
    sev_dm = np.select(
        [delta_m.notna() & (delta_m <= -2.0), delta_m.notna() & (delta_m <= -1.0)],
        [1.00, 0.55],
        default=0.0,
    )
    sev_acad = (0.55 * sev_nota + 0.30 * sev_rep + 0.15 * sev_dm).clip(0, 1)

    # 2. Documental (reconstruído via DTENTREGA > DT_CORTE)
    docs = d["QTD_DOCS_PENDENTES"].fillna(0)
    sev_doc = np.select([docs >= 4, docs >= 2, docs == 1], [1.00, 0.75, 0.45], default=0.0)

    # 3. Jornada & Trajetória (Semestre 80% + Reincidência Institucional/Retomada 20%)
    sem = d["SEMESTRE_PER"].fillna(1)
    sev_sem = np.where(
        d["SEGMENTO_MODELO"] == "Medicina",
        np.select([sem <= 3, sem <= 6, sem <= 8], [1.00, 0.55, 0.25], default=0.0),
        np.select([sem <= 2, sem <= 4, sem <= 6], [1.00, 0.55, 0.25], default=0.0),
    )
    ev_inst = d["QTD_EVASOES_INST_ANT"].fillna(0)
    retom = d["FLAG_RETOMADA_VINCULO"].fillna(0)
    sev_reinc = np.select(
        [ev_inst >= 2, (ev_inst == 1) | (retom == 1)],
        [1.00, 0.60],
        default=0.0,
    )
    sev_jor = (0.80 * sev_sem + 0.20 * sev_reinc).clip(0, 1)

    # 4. Financeiro & Choque (nunca pontua NaN)
    delta_d = d["DELTA_PCT_DESCONTO_PER"]
    sev_desc = np.select(
        [delta_d.notna() & (delta_d <= -0.15), delta_d.notna() & (delta_d <= -0.05)],
        [1.00, 0.60],
        default=0.0,
    )
    var_tkt = d["VAR_TICKET_LIQ_PER"]
    sev_tkt = np.select(
        [
            var_tkt.notna() & (var_tkt > 0.50),
            var_tkt.notna() & (var_tkt > 0.20),
            var_tkt.notna() & (var_tkt > 0.05),
        ],
        [1.00, 0.65, 0.30],
        default=0.0,
    )
    bolsas = d["QTD_BOLSAS_PER"].fillna(0)
    sev_bol = np.select([bolsas >= 3, bolsas == 2, bolsas == 0], [1.00, 0.70, 0.35], default=0.0)
    tx_pag = d["TAXA_PAGAMENTO_PER"]
    inad = d["INDICE_INADIMPLENCIA_PER"].fillna(0)
    sev_pag = np.select(
        [
            (tx_pag.notna() & (tx_pag < 0.50)) | (inad > 0.30),
            (tx_pag.notna() & (tx_pag < 0.80)) | (inad > 0.10),
        ],
        [1.00, 0.55],
        default=0.0,
    )
    sev_fin = (0.35 * sev_desc + 0.20 * sev_tkt + 0.20 * sev_bol + 0.25 * sev_pag).clip(0, 1)

    # 5. Engajamento (Catraca somente Base Ativa; Secretaria calibrada pelo desmembramento 35/44/49)
    is_fisico = d["SEGMENTO_MODELO"].isin(["Medicina", "Presencial (Demais)", "Semipresencial"])
    faltas = d["MEDIA_FALTAS_POR_DISC_PER"].fillna(0)
    cat = d["DIAS_SEM_ACESSO_CATRACA"]
    sev_fis = np.select(
        [
            (faltas >= 4.0) | (cat.notna() & (cat >= 60)),
            (faltas >= 1.5) | (cat.notna() & (cat >= 30)),
        ],
        [1.00, 0.55],
        default=0.0,
    )
    if {
        "QTD_ATEND_CONTEUDO_PROG_44_PER",
        "QTD_ATEND_HIST_PARCIAL_35_PER",
        "QTD_ATEND_HIST_ESCOLAR_49_PER",
    }.issubset(d.columns):
        req_44 = d["QTD_ATEND_CONTEUDO_PROG_44_PER"].fillna(0)
        req_35 = d["QTD_ATEND_HIST_PARCIAL_35_PER"].fillna(0)
        req_49 = d["QTD_ATEND_HIST_ESCOLAR_49_PER"].fillna(0)
        combo_transf = (req_44 >= 1) & ((req_35 >= 1) | (req_49 >= 1))
        is_med = d["SEGMENTO_MODELO"] == "Medicina"
        is_pres = d["SEGMENTO_MODELO"].isin(["Presencial (Demais)", "Semipresencial"])
        sev_sec = np.select(
            [
                combo_transf | (req_44 >= 2),
                req_44 == 1,
                is_med & ((req_35 >= 1) | (req_49 >= 1)),
                is_pres & (req_49 >= 1),
            ],
            [1.00, 0.75, 0.50, 0.30],
            default=0.0,
        )
    else:
        sinais_per = d["QTD_ATEND_SINAIS_EVASAO_PER"].fillna(0)
        sev_sec = np.where(
            d["SEGMENTO_MODELO"] == "Medicina",
            np.select([sinais_per >= 2, sinais_per == 1], [1.00, 0.50], default=0.0),
            np.select([sinais_per >= 2], [0.75], default=0.0),
        )
    atd_per = d["QTD_ATENDIMENTOS_PER"].fillna(0)
    sev_silencio = np.where((d["QTD_PERIODOS_CURSADOS"] >= 2) & (atd_per == 0), 0.45, 0.0)
    sev_eng = np.where(
        is_fisico,
        (0.45 * sev_fis + 0.35 * sev_sec + 0.20 * sev_silencio),
        (0.55 * sev_sec + 0.45 * sev_silencio),
    ).clip(0, 1)

    w_acad = d["SEGMENTO_MODELO"].map(lambda s: mapa_pesos.get(s, peso_default)["W_ACADEMICO"])
    w_doc  = d["SEGMENTO_MODELO"].map(lambda s: mapa_pesos.get(s, peso_default)["W_DOCUMENTAL"])
    w_jor  = d["SEGMENTO_MODELO"].map(lambda s: mapa_pesos.get(s, peso_default)["W_JORNADA"])
    w_fin  = d["SEGMENTO_MODELO"].map(lambda s: mapa_pesos.get(s, peso_default)["W_FINANCEIRO"])
    w_eng  = d["SEGMENTO_MODELO"].map(lambda s: mapa_pesos.get(s, peso_default)["W_ENGAJAMENTO"])

    d["PTS_ACADEMICO"]   = (sev_acad * w_acad).round(2)
    d["PTS_DOCUMENTAL"]  = (sev_doc  * w_doc).round(2)
    d["PTS_JORNADA"]     = (sev_jor  * w_jor).round(2)
    d["PTS_FINANCEIRO"]  = (sev_fin  * w_fin).round(2)
    d["PTS_ENGAJAMENTO"] = (sev_eng  * w_eng).round(2)

    d["SCORE_EVASAO"] = (
        d["PTS_ACADEMICO"]
        + d["PTS_DOCUMENTAL"]
        + d["PTS_JORNADA"]
        + d["PTS_FINANCEIRO"]
        + d["PTS_ENGAJAMENTO"]
    ).clip(0, 100).round(1)

    d["FAIXA_RISCO"] = pd.cut(
        d["SCORE_EVASAO"],
        bins=[-0.1, 25.0, 45.0, 65.0, 100.0],
        labels=["1. Baixo (0-25)", "2. Médio (26-45)", "3. Alto (46-65)", "4. Crítico (66-100)"],
    ).astype(str)

    # Motivo Principal Acionável (exclui piso estático de Jornada)
    pts_acionaveis = pd.DataFrame(
        {
            "Acadêmico":   d["PTS_ACADEMICO"],
            "Documental":  d["PTS_DOCUMENTAL"],
            "Financeiro":  d["PTS_FINANCEIRO"],
            "Engajamento": d["PTS_ENGAJAMENTO"],
        },
        index=d.index,
    )
    d["MOTIVO_PRINCIPAL_RISCO"] = np.where(
        pts_acionaveis.max(axis=1) > 0,
        pts_acionaveis.idxmax(axis=1),
        "Jornada (Isolado)",
    )

    # Referência 5 pilares para auditoria comparativa
    pts_5 = pts_acionaveis.assign(Jornada=d["PTS_JORNADA"])
    d["MOTIVO_PRINCIPAL_5_PILARES"] = pts_5.idxmax(axis=1)

    # Camada operacional Early Warning (renegociação >= 1, Conteúdo Prog. 44 >= 1 e DP pendente >= 2 na ativa)
    reneg = d["QTD_PARC_RENEG_PER"].fillna(0)
    alerta_req = (
        (d["QTD_ATEND_CONTEUDO_PROG_44_PER"].fillna(0) >= 1).astype(int)
        if "QTD_ATEND_CONTEUDO_PROG_44_PER" in d.columns
        else (d["QTD_ATEND_SINAIS_EVASAO_PER"].fillna(0) >= 2).astype(int)
    )
    alerta_dp_ativa = (
        (d["QTD_DP_PEND_ATIVA"].fillna(0) >= 2).astype(int)
        if "QTD_DP_PEND_ATIVA" in d.columns
        else 0
    )
    d["QTD_ALERTAS_EW"] = (
        (d["INDICE_INADIMPLENCIA_PER"].fillna(0) > 0.30).astype(int)
        + (d["TAXA_PAGAMENTO_PER"].fillna(1) < 0.50).astype(int)
        + (reneg >= 1).astype(int)
        + (d["QTD_DOCS_PENDENTES"].fillna(0) >= 2).astype(int)
        + alerta_req
        + alerta_dp_ativa
        + (d["DIAS_SEM_ACESSO_CATRACA"].fillna(-1) >= 30).astype(int)
        + (d["QTD_EVASOES_INST_ANT"].fillna(0) >= 1).astype(int)
    )
    d["FLAG_EARLY_WARNING"] = (
        (d["QTD_ALERTAS_EW"] >= 3)
        & (d["FAIXA_RISCO"].isin(["1. Baixo (0-25)", "2. Médio (26-45)"]))
    ).astype(int)

    d["MODALIDADE_EM_MATURACAO"] = (d["SEGMENTO_MODELO"] == "Semipresencial").astype(int)
    return d


def ajustar_calibrador_probabilidade(
    df_hist_scored: pd.DataFrame,
    segmentos_presentes: list[str],
    n_ultimos_periodos: int = JANELA_CALIBRACAO_PERIODOS,
) -> tuple[dict[str, IsotonicRegression], list[str]]:
    """Ajusta Regressão Isotônica por segmento (SCORE_EVASAO -> P(evasão)) nos últimos N semestres fechados."""
    seqs_ordenados = sorted(df_hist_scored["SEQ_PERLET"].dropna().unique())
    seqs_janela = seqs_ordenados[-n_ultimos_periodos:] if n_ultimos_periodos > 0 else seqs_ordenados
    df_jan = df_hist_scored[df_hist_scored["SEQ_PERLET"].isin(seqs_janela)].copy()
    periodos_usados = sorted(df_jan["PERIODO_LETIVO"].dropna().unique().tolist())

    # Fallback global caso algum segmento inédito apareça
    iso_global = IsotonicRegression(y_min=0.001, y_max=0.999, out_of_bounds="clip")
    iso_global.fit(df_jan["SCORE_EVASAO"].values, df_jan["TARGET_EVASAO"].values)

    calibradores: dict[str, IsotonicRegression] = {"_GLOBAL_": iso_global}
    for seg in segmentos_presentes:
        sub = df_jan[df_jan["SEGMENTO_MODELO"] == seg]
        if seg == "Semipresencial" or len(sub) < 200 or sub["TARGET_EVASAO"].nunique() < 2:
            sub_fallback = df_jan[df_jan["SEGMENTO_MODELO"] == "Presencial (Demais)"]
            sub = sub_fallback if len(sub_fallback) >= 200 else df_jan
        iso = IsotonicRegression(y_min=0.001, y_max=0.999, out_of_bounds="clip")
        iso.fit(sub["SCORE_EVASAO"].values, sub["TARGET_EVASAO"].values)
        calibradores[seg] = iso

    return calibradores, periodos_usados


def aplicar_probabilidade_evasao(
    df_scored: pd.DataFrame, calibradores: dict[str, IsotonicRegression]
) -> pd.DataFrame:
    """Aplica os calibradores isotônicos por segmento gerando PROB_EVASAO_EST e RECEITA_ESPERADA_RISCO."""
    d = df_scored.copy()
    probs = pd.Series(index=d.index, dtype="float64")
    iso_default = calibradores.get("Presencial (Demais)", calibradores["_GLOBAL_"])

    for seg in d["SEGMENTO_MODELO"].dropna().unique():
        mask = d["SEGMENTO_MODELO"] == seg
        iso = calibradores.get(seg, iso_default)
        probs.loc[mask] = iso.predict(d.loc[mask, "SCORE_EVASAO"].values)

    d["PROB_EVASAO_EST"] = probs.clip(0.001, 0.999).round(4)
    d["RECEITA_ESPERADA_RISCO"] = (
        d["PROB_EVASAO_EST"] * d["TICKET_MEDIO_LIQ_PER"].fillna(0.0)
    ).round(2)
    return d


def montar_painel_com_migracao(
    df_hist_all_scored: pd.DataFrame, df_escoragem_scored: pd.DataFrame
) -> pd.DataFrame:
    """Consolida painel completo e calcula migração de risco blindada por FLAG_PER_CONSECUTIVO."""
    df_painel = pd.concat([df_hist_all_scored, df_escoragem_scored], ignore_index=True)
    df_painel = df_painel.sort_values(["RA", "CODCURSO", "SEQ_PERLET"]).reset_index(drop=True)

    faixa_shift = df_painel.groupby(["RA", "CODCURSO"])["FAIXA_RISCO"].shift(1)
    score_shift = df_painel.groupby(["RA", "CODCURSO"])["SCORE_EVASAO"].shift(1)

    df_painel["FAIXA_RISCO_ANT"] = np.where(
        df_painel["FLAG_PER_CONSECUTIVO"] == 1, faixa_shift, np.nan
    )
    df_painel["SCORE_EVASAO_ANT"] = np.where(
        df_painel["FLAG_PER_CONSECUTIVO"] == 1, score_shift, np.nan
    )
    df_painel["DELTA_SCORE_PER"] = np.where(
        df_painel["FLAG_PER_CONSECUTIVO"] == 1,
        (df_painel["SCORE_EVASAO"] - df_painel["SCORE_EVASAO_ANT"]).round(1),
        np.nan,
    )
    return df_painel
