# Modelo Preditivo & Score de Risco de Evasão — Painel Longitudinal

Arquitetura completa de **Análise de Sobrevivência em Tempo Discreto (*Discrete-Time Survival Analysis*)** para predição de evasão no Ensino Superior, combinando extração SQL anti-leakage (70 colunas), calibração estatística via *Information Value* (IV), motor transparente de Score (`0–100`) em 5 pilares, calibração probabilística via **Regressão Isotônica por Segmento**, camada operacional de **Early Warning** e benchmark de Machine Learning (*Out-of-Time* + `GroupKFold` por aluno).

---

## Destaques Técnicos

- **Painel Longitudinal em Tempo Discreto (`RA + CODCURSO + PERIODO_LETIVO`):**
  - Transição $t \rightarrow t+1$ com distinção explícita entre evasão formal, conclusão real do curso e rematrícula ativa em $t+1$.
  - Eliminação de *Semestre Fantasma* na origem e isolamento acadêmico/financeiro por curso (evitando contaminação em segundas graduações e transferências internas).
- **Engenharia Anti-Leakage:**
  - Reconstrução temporal de documentos pendentes comparando primeira data de entrega contra a data de corte (`DT_CORTE`) de cada semestre.
  - Restrição de variáveis de *snapshot* (catraca física e pendências de DP/ADAP na matriz) exclusivamente à safra ativa (`NULL` em todo o histórico fechado).
  - Reincidência institucional calculada com janela estritamente passada (`ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING`) e *lags* financeiros/acadêmicos travados em períodos consecutivos (`FLAG_PER_CONSECUTIVO = 1`).
  - Avaliação e calibração sobre a **Base Limpa** (`MEDIA_PER.notna()`), removendo o atalho trivial *sem nota = evadiu*.
- **Explicabilidade + Probabilidade Calibrada:**
  - **5 Pilares Segmentados** (*Acadêmico*, *Documental*, *Jornada*, *Financeiro*, *Engajamento*) com pesos derivados de IV anti-inflação de zeros e isolamento de *Medicina*.
  - **`MOTIVO_PRINCIPAL_RISCO` Acionável:** exclui o piso estático de *Jornada* para direcionar a ação da equipe de retenção.
  - **`PROB_EVASAO_EST` e `RECEITA_ESPERADA_RISCO`:** Regressão Isotônica por segmento ajustada em janela recente (4 semestres fechados), reduzindo o erro de calibração (ECE) em **60%** no *Out-of-Time* (`6,14 → 2,44 p.p.`).
  - **Camada *Early Warning*:** monitora o acúmulo de `>= 3` sinais não-acadêmicos simultâneos em alunos ainda nas faixas Baixo/Médio.

---

## Principais Métricas de Validação (Base Limpa)

| Dimensão | Métrica | Resultado |
|---|---|---|
| **Score Global (2020/1–2026/1)** | AUC-ROC / Gini / KS | `0,8172` / `0,6344` / `0,5209` |
| **Estabilidade Temporal (OOT 2025/2–2026/1)** | AUC-ROC / Gini / KS | `0,8112` / `0,6224` / `0,5133` |
| **Calibração Probabilística OOT (`PROB_EVASAO_EST`)** | AUC / Brier / ECE | `0,8228` / `0,1132` / `2,44 p.p.` |
| **Benchmark ML (`HistGradientBoostingClassifier`)** | OOT Global / GroupKFold 5x (por RA) | `0,8914` / `0,8964 ± 0,0006` |

---

## Estrutura de Pastas

```text
.
├── sql/
│   └── etl_painel_longitudinal.sql              # Template SQL sanitizado em 7 blocos (70 colunas)
├── src/
│   ├── config.py                                # Caminhos, constantes de negócio e resolução de entrada
│   ├── preprocessing.py                         # Ingestão validada (PK única, locale PT-BR) e segmentação
│   ├── metrics.py                               # Tabelas de Lift, IV anti-inflação de zeros, ROC/KS e calibração
│   ├── scoring.py                               # Pesos por IV, Score 0–100, Isotônica, Early Warning e migração
│   └── validation.py                            # Benchmark ML Out-of-Time, GroupKFold por RA e Permutation Importance
├── notebooks/
│   └── modelo_evasao_longitudinal_FAM-v2.ipynb  # Orquestração completa (EDA, calibração, validação e exportação)
├── data/
│   ├── raw/                                     # Extração CSV de entrada (não versionada)
│   └── processed/                               # Bases intermediárias (não versionadas)
├── exports/
│   ├── powerbi/                                 # Saídas Star Schema para Power BI (não versionadas)
│   └── tables/                                  # Tabelas de governança e resumo executivo (não versionadas)
├── reports/
│   └── figures/                                 # Gráficos PNG gerados pelo notebook (não versionados)
├── .env.example                                 # Modelo de variáveis de ambiente
├── requirements.txt                             # Dependências Python
└── README.md
```

---

## Como Executar

1. **Instale as dependências:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Prepare os dados de entrada:**
   - Adapte os placeholders de servidor em `sql/etl_painel_longitudinal.sql` para o seu ambiente de banco de dados e salve o CSV extraído em `data/raw/` (ou aponte o caminho em `.env` a partir de `.env.example` via `EVASAO_RAW_CSV`).
3. **Execute o notebook:**
   - Abra `notebooks/modelo_evasao_longitudinal_FAM-v2.ipynb` e rode todas as células. O pipeline gera automaticamente as tabelas Star Schema em `exports/powerbi/`, resumos de governança em `exports/tables/` e os gráficos de auditoria em `reports/figures/`.

---

> **Nota de Privacidade (LGPD):** Nenhum dado real de alunos, credenciais de banco ou informações financeiras institucionais é versionado neste repositório. Todas as pastas de dados, exportações, conectores corporativos e arquivos `.env` estão protegidos via `.gitignore`.
