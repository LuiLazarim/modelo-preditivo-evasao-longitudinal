"""Ingestão, auditoria de qualidade, pré-processamento e segmentação da base longitudinal."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.config import CHAVE_PK, DTYPES_LEITURA, ORDEM_SEGMENTOS


COLS_TEXTO_RAW = {
    "RA",
    "CODCURSO",
    "CURSO",
    "PERIODO_LETIVO",
    "TIPO_SAFRA_ATIVA",
    "STATUS_DESC",
    "UNIDADE",
    "MODALIDADE",
    "TURNO",
    "FORMA_INGRESSO",
    "PERIODO_INGRESSO_BASE",
    "SEXO",
    "CEP_REGIAO",
    "CIDADE",
    "UF",
    "ULTIMO_ACESSO_CATRACA",
}


def _normalizar_numericas_locale(df: pd.DataFrame) -> pd.DataFrame:
    """Converte colunas numéricas exportadas com vírgula decimal (ex.: VS Code MSSQL PT-BR)."""
    for col in df.columns:
        if col in COLS_TEXTO_RAW:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        s = (
            df[col]
            .astype("string")
            .str.strip()
            .replace({"": pd.NA, "NULL": pd.NA, "null": pd.NA, "None": pd.NA})
            .str.replace(",", ".", regex=False)
        )
        df[col] = pd.to_numeric(s, errors="coerce").astype("float64")
    return df


def carregar_base_bruta(filepath_raw: Path | str) -> tuple[pd.DataFrame, str]:
    """Carrega o CSV extraído do SQL com detecção automática de separador, ajuste decimal e validação da PK."""
    filepath = Path(filepath_raw)
    with open(filepath, "r", encoding="utf-8-sig") as f:
        primeira_linha = f.readline()
    sep_detectado = ";" if primeira_linha.count(";") > primeira_linha.count(",") else ","

    df_raw = pd.read_csv(
        filepath,
        sep=sep_detectado,
        dtype=DTYPES_LEITURA,
        na_values=["NULL", "null", ""],
        keep_default_na=True,
        low_memory=False,
    )
    df_raw = _normalizar_numericas_locale(df_raw)
    n_dups = int(df_raw.duplicated(subset=CHAVE_PK).sum())
    assert n_dups == 0, f"Existem {n_dups} duplicidades na chave primária {CHAVE_PK}!"
    return df_raw, sep_detectado


def gerar_perfil_colunas(df_raw: pd.DataFrame, utils: Optional[Any] = None) -> pd.DataFrame:
    """Gera o perfil de tipos, nulos e cardinalidade das colunas."""
    if utils is not None and hasattr(utils, "perfil_colunas"):
        return utils.perfil_colunas(df_raw)

    return pd.DataFrame(
        {
            "Dtype": df_raw.dtypes.astype(str),
            "Preenchidos": df_raw.notna().sum(),
            "Nulls": df_raw.isna().sum(),
            "Null_%": (df_raw.isna().mean() * 100).round(2),
            "N_Unique": df_raw.nunique(dropna=True),
        }
    ).sort_values("Null_%", ascending=False)


def preprocessar_e_segmentar(df_in: pd.DataFrame) -> pd.DataFrame:
    """Limpeza estrutural, tipagem, segmentação isolando Medicina e criação de faixas."""
    d = df_in.copy()

    # 1. Chaves e datas
    d["RA"] = d["RA"].astype(str).str.strip()
    d["CODCURSO"] = d["CODCURSO"].astype(str).str.strip()
    d["ULTIMO_ACESSO_CATRACA"] = pd.to_datetime(d["ULTIMO_ACESSO_CATRACA"], errors="coerce")

    # 2. Isolamento seguro de Medicina (exclui Medicina Veterinária e Biomedicina)
    curso_norm = d["CURSO"].fillna("").astype(str).str.strip().str.upper()
    is_medicina = (
        (curso_norm == "MEDICINA")
        | (curso_norm.str.startswith("MEDICINA ") & ~curso_norm.str.contains("VET"))
    )
    d["IS_MEDICINA"] = is_medicina.astype(int)
    d["SEGMENTO_MODELO"] = np.where(
        is_medicina,
        "Medicina",
        np.where(d["MODALIDADE"] == "Presencial", "Presencial (Demais)", d["MODALIDADE"]),
    )

    # 3. Geografia e categóricas
    cep_limpo = (
        d["CEP_REGIAO"].fillna("").astype(str)
        .str.replace(r"\.0$", "", regex=True)
        .str.replace(r"\D", "", regex=True)
    )
    d["CEP_REGIAO"] = np.where(cep_limpo.str.len() > 0, cep_limpo.str.zfill(5).str[:5], np.nan)
    d["CEP_PREFIXO_2"] = pd.Series(d["CEP_REGIAO"], index=d.index).str[:2].fillna("NAO_INF")

    ufs_validas = {
        "AC", "AL", "AP", "AM", "BA", "CE", "DF", "ES", "GO", "MA", "MT", "MS", "MG",
        "PA", "PB", "PR", "PE", "PI", "RJ", "RN", "RS", "RO", "RR", "SC", "SP", "SE", "TO",
    }
    uf_norm = d["UF"].fillna("").astype(str).str.strip().str.upper()
    d["UF_TRATADA"] = np.where(uf_norm.isin(ufs_validas), uf_norm, "OUTROS")

    cidade_norm = d["CIDADE"].fillna("").astype(str).str.strip().str.upper()
    d["IS_CAPITAL_SP"] = np.where(cidade_norm.isin(["SÃO PAULO", "SAO PAULO"]), 1, 0)

    for col_cat in ["FORMA_INGRESSO", "SEXO", "TURNO"]:
        d[col_cat] = d[col_cat].fillna("NAO_INFORMADO")

    # 4. Indicador acadêmico unificado (Base Ativa prioriza parcial com >= 2 etapas)
    aprov_10 = pd.Series(
        np.where(d["QTD_ETAPAS_LANCADAS_PER"] >= 2, d["PERC_APROVEITAMENTO_PER"] * 10.0, np.nan),
        index=d.index,
    )
    d["NOTA_REF_PER"] = np.where(
        (d["FLAG_SAFRA_ATIVA"] == 1) & aprov_10.notna(),
        aprov_10,
        d["MEDIA_PER"].fillna(aprov_10),
    )
    d["FLAG_SEM_NOTA_PER"] = d["NOTA_REF_PER"].isna().astype(int)

    # 5. Faixas legíveis para EDA e provas estatísticas
    d["FAIXA_SEMESTRE"] = pd.cut(
        d["SEMESTRE_PER"],
        bins=[0, 1, 2, 4, 6, 20],
        labels=["1º Sem", "2º Sem", "3º-4º Sem", "5º-6º Sem", "7º+ Sem"],
    ).astype(object).fillna("NAO_INF")

    d["FAIXA_NOTA_PER"] = pd.cut(
        d["NOTA_REF_PER"],
        bins=[-0.01, 3.0, 5.99, 7.5, 10.0],
        labels=["0.0-3.0 (Critica)", "3.0-5.9 (Reprov)", "6.0-7.5 (Regular)", "7.5-10.0 (Alta)"],
    ).astype(object).fillna("SEM_NOTA")

    d["FAIXA_VAR_TICKET"] = pd.cut(
        d["VAR_TICKET_LIQ_PER"],
        bins=[-1.01, -0.10, 0.05, 0.20, 0.50, 100.0],
        labels=["Caiu >10%", "Estavel (-10% a +5%)", "Subiu 5% a 20%", "Subiu 20% a 50%", "Subiu >50%"],
    ).astype(object).fillna("SEM_VAR")

    d["FAIXA_DELTA_DESC"] = pd.cut(
        d["DELTA_PCT_DESCONTO_PER"],
        bins=[-1.01, -0.15, -0.05, 0.05, 1.01],
        labels=["Perdeu >15 p.p.", "Perdeu 5-15 p.p.", "Estavel (-5 a +5 p.p.)", "Ganhou >5 p.p."],
    ).astype(object).fillna("SEM_VAR")

    return d


def separar_populacoes(
    df_prep: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """Separa Histórico Total, Histórico Limpo (com nota), Base Ativa e segmentos presentes."""
    df_hist_all = df_prep[
        (df_prep["FLAG_SAFRA_ATIVA"] == 0) & (df_prep["TARGET_EVASAO"].notna())
    ].copy()
    df_hist_all["TARGET_EVASAO"] = df_hist_all["TARGET_EVASAO"].astype(int)

    df_hist = df_hist_all[df_hist_all["MEDIA_PER"].notna()].copy()
    df_escoragem = df_prep[df_prep["FLAG_SAFRA_ATIVA"] == 1].copy()

    segmentos_presentes = [
        s for s in ORDEM_SEGMENTOS if s in df_hist["SEGMENTO_MODELO"].unique()
    ]
    return df_hist_all, df_hist, df_escoragem, segmentos_presentes
