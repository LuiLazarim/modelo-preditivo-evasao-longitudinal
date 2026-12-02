"""Configurações de diretórios, constantes de negócio e visualização do projeto."""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path
from typing import Any, Optional

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from dotenv import load_dotenv

# Raiz do projeto resolvida a partir de src/config.py (independente do diretório de trabalho)
DIR_PROJETO        = Path(__file__).resolve().parents[1]
DIR_UTILS          = DIR_PROJETO / "_utils"
DIR_DATA_RAW       = DIR_PROJETO / "data" / "raw"
DIR_PROCESSED      = DIR_PROJETO / "data" / "processed"
DIR_EXPORTS        = DIR_PROJETO / "exports"
DIR_EXPORTS_BI     = DIR_EXPORTS / "powerbi"
DIR_EXPORTS_TABLES = DIR_EXPORTS / "tables"
DIR_REPORTS        = DIR_PROJETO / "reports"
DIR_FIGURES        = DIR_REPORTS / "figures"
DIR_ARCHIVE        = DIR_PROJETO / "archive"

# Diretórios externos opcionais (parametrizáveis via .env)
DIRETORIO_REDE_RAIZ = os.getenv("EVASAO_REDE_DIR", "")
DIRETORIO_LOCAL_PC  = os.getenv("EVASAO_LOCAL_DIR", "")
BASE_PROJETO_DADOS  = Path(os.getenv("EVASAO_BASE_DADOS", str(DIR_PROJETO)))

# Paleta corporativa FAM
COR_LARANJA = "#EF8022"
COR_SLATE   = "#2B2D42"
COR_AZUL    = "#1F4E78"
COR_CINZA   = "#8D99AE"
COR_ALERTA  = "#D62828"
COR_OK      = "#2A9D8F"
COR_AMARELO = "#E9C46A"

# Constantes de modelagem e negócio
CHAVE_PK = ["RA", "CODCURSO", "PERIODO_LETIVO"]

DTYPES_LEITURA = {
    "RA": str,
    "CODCURSO": str,
    "CEP_REGIAO": str,
    "ULTIMO_ACESSO_CATRACA": str,
    "TIPO_SAFRA_ATIVA": str,
}

ORDEM_SEGMENTOS = [
    "Medicina",
    "Presencial (Demais)",
    "EaD",
    "Semipresencial",
    "Semidigital",
]

PERIODOS_OOT = ["2025/2", "2026/1"]
JANELA_CALIBRACAO_PERIODOS = 4

CODSTATUS_EVASAO = {
    6, 7, 12, 13, 28, 29, 30, 64, 68, 70, 71, 73, 119, 137, 148,
    158, 159, 161, 165, 195, 198, 205, 207, 217, 270, 276, 280, 287,
}

FEATURES_ML_LIMPAS = [
    "SEMESTRE_PER", "QTD_PERIODOS_CURSADOS", "FLAG_RETOMADA_VINCULO",
    "FLAG_MATRICULA_DP_ADAP_PER",
    "QTD_EVASOES_ANTERIORES", "QTD_EVASOES_INST_ANT",
    "IDADE_INGRESSO", "POSSUI_PENDENCIA_DOC", "QTD_DOCS_PENDENTES",
    "MEDIA_PER", "PERC_APROVEITAMENTO_PER", "TAXA_REPROVACAO_PER", "DELTA_MEDIA_PER",
    "MEDIA_FALTAS_POR_DISC_PER",
    "QTD_BOLSAS_PER", "POSSUI_ACORDO_PER", "QTD_PARC_RENEG_PER",
    "TICKET_MEDIO_LIQ_PER", "PCT_DESCONTO_PER",
    "DELTA_PCT_DESCONTO_PER", "FLAG_REDUCAO_DESCONTO", "VAR_TICKET_LIQ_PER",
    "TAXA_PAGAMENTO_PER", "INDICE_INADIMPLENCIA_PER",
    "QTD_ATENDIMENTOS_PER", "QTD_ATEND_SINAIS_EVASAO_PER",
    "QTD_ATEND_HIST_PARCIAL_35_PER", "QTD_ATEND_CONTEUDO_PROG_44_PER",
    "QTD_ATEND_HIST_ESCOLAR_49_PER",
    "QTD_ATEND_FINANCEIRO_PER", "QTD_ATEND_TRANSF_INT_PER", "QTD_ATEND_ACADEMICO_PER",
    "FORMA_INGRESSO", "TURNO",
]

CAT_COLS_ML = ["FORMA_INGRESSO", "TURNO"]

COLS_EXPORT_BI = [
    "RA", "CODCURSO", "CURSO", "PERIODO_LETIVO", "SEQ_PERLET",
    "FLAG_SAFRA_ATIVA", "TIPO_SAFRA_ATIVA",
    "TARGET_EVASAO", "CODSTATUS", "STATUS_DESC", "UNIDADE", "MODALIDADE",
    "SEGMENTO_MODELO", "IS_MEDICINA", "MODALIDADE_EM_MATURACAO", "TURNO",
    "SEMESTRE_PER", "QTD_PERIODOS_CURSADOS", "FLAG_PER_CONSECUTIVO",
    "FLAG_RETOMADA_VINCULO", "FLAG_MATRICULA_DP_ADAP_PER",
    "QTD_EVASOES_ANTERIORES", "QTD_EVASOES_INST_ANT",
    "POSSUI_PENDENCIA_DOC", "QTD_DOCS_PENDENTES",
    "MEDIA_PER", "PERC_APROVEITAMENTO_PER", "TAXA_REPROVACAO_PER", "DELTA_MEDIA_PER",
    "MEDIA_FALTAS_POR_DISC_PER", "QTD_DP_PEND_ATIVA", "QTD_ADAP_PEND_ATIVA",
    "DIAS_SEM_ACESSO_CATRACA",
    "QTD_BOLSAS_PER", "QTD_PARC_RENEG_PER", "TICKET_MEDIO_LIQ_PER", "VAR_TICKET_LIQ_PER",
    "PCT_DESCONTO_PER", "DELTA_PCT_DESCONTO_PER", "FLAG_REDUCAO_DESCONTO",
    "TAXA_PAGAMENTO_PER", "INDICE_INADIMPLENCIA_PER",
    "QTD_ATENDIMENTOS_PER", "QTD_ATEND_SINAIS_EVASAO_PER",
    "QTD_ATEND_HIST_PARCIAL_35_PER", "QTD_ATEND_CONTEUDO_PROG_44_PER",
    "QTD_ATEND_HIST_ESCOLAR_49_PER",
    "PTS_ACADEMICO", "PTS_DOCUMENTAL", "PTS_JORNADA", "PTS_FINANCEIRO", "PTS_ENGAJAMENTO",
    "SCORE_EVASAO", "SCORE_EVASAO_ANT", "DELTA_SCORE_PER",
    "PROB_EVASAO_EST", "RECEITA_ESPERADA_RISCO",
    "FAIXA_RISCO", "FAIXA_RISCO_ANT", "MOTIVO_PRINCIPAL_RISCO",
    "QTD_ALERTAS_EW", "FLAG_EARLY_WARNING",
]


def garantir_diretorios() -> None:
    """Garante que todas as pastas de entrada, saída e relatórios existam."""
    for pasta in (
        DIR_DATA_RAW,
        DIR_PROCESSED,
        DIR_EXPORTS_BI,
        DIR_EXPORTS_TABLES,
        DIR_FIGURES,
        DIR_ARCHIVE,
    ):
        pasta.mkdir(parents=True, exist_ok=True)


def configurar_ambiente() -> tuple[Optional[str], Any]:
    """Configura pandas, seaborn, matplotlib, variáveis de ambiente e _utils opcional."""
    pd.options.mode.chained_assignment = None
    warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")
    warnings.filterwarnings("ignore", message="pandas only supports SQLAlchemy")
    pd.set_option("display.max_rows", 150)
    pd.set_option("display.max_columns", None)
    pd.options.display.float_format = "{:.4f}".format

    sns.set_theme(style="whitegrid", palette=[COR_SLATE, COR_LARANJA, COR_OK, COR_CINZA])
    plt.rcParams["figure.figsize"] = (11.5, 5.0)
    plt.rcParams["axes.titlesize"] = 12
    plt.rcParams["axes.titleweight"] = "bold"

    garantir_diretorios()

    diretorio_rede = (
        DIRETORIO_REDE_RAIZ
        if DIRETORIO_REDE_RAIZ and os.path.exists(DIRETORIO_REDE_RAIZ)
        else (DIRETORIO_LOCAL_PC if DIRETORIO_LOCAL_PC and os.path.exists(DIRETORIO_LOCAL_PC) else None)
    )

    # Carrega primeiro o .env externo (se configurado) e depois o .env local da raiz (prioridade)
    for dotenv_path in (BASE_PROJETO_DADOS / ".env", DIR_PROJETO / ".env"):
        if dotenv_path.exists():
            load_dotenv(dotenv_path=dotenv_path, override=True)

    # Garante a raiz no sys.path para imports opcionais
    if str(DIR_PROJETO) not in sys.path:
        sys.path.insert(0, str(DIR_PROJETO))

    utils = None
    pastas_utils = [DIR_UTILS]
    if BASE_PROJETO_DADOS != DIR_PROJETO:
        pastas_utils.append(BASE_PROJETO_DADOS / "_utils")
    for pasta_utils in pastas_utils:
        if pasta_utils.exists():
            try:
                if pasta_utils == DIR_UTILS:
                    from _utils.utilidades import Utilidades  # type: ignore
                else:
                    if str(pasta_utils) not in sys.path:
                        sys.path.append(str(pasta_utils))
                    from utilidades import Utilidades  # type: ignore

                utils = Utilidades()
                print("Módulo auxiliar Utilidades carregado com sucesso.")
                break
            except Exception as e:
                print(f"Aviso ao importar _utils: {e}")

    return diretorio_rede, utils


def resolver_base_raw(caminho_explicitado: Optional[str | Path] = None) -> Path:
    """Resolve o CSV bruto na ordem: argumento explícito -> EVASAO_RAW_CSV -> mais recente em data/raw/*.csv."""
    if caminho_explicitado is not None:
        p = Path(caminho_explicitado)
        if p.exists():
            return p
        raise FileNotFoundError(f"Base bruta não encontrada em: {p}")

    env_path = os.getenv("EVASAO_RAW_CSV")
    if env_path:
        p_env = Path(env_path)
        if p_env.exists():
            return p_env

    candidatos_raw = sorted(
        DIR_DATA_RAW.glob("*.csv"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if candidatos_raw:
        return candidatos_raw[0]

    raise FileNotFoundError(
        "Nenhum arquivo bruto '.csv' encontrado em data/raw/ ou na variável EVASAO_RAW_CSV."
    )
