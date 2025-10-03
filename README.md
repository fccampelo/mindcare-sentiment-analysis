# MindCare Sentiment Analysis

Análise de sentimento aplicada à **saúde mental** usando NLP (Processamento de Linguagem Natural).  
Este repositório segue as entregas da **Etapa 2** do Projeto Aplicado II: bibliotecas, EDA inicial, tratamento dos dados e definição de métricas.

## 🔍 Objetivo
Treinar modelos de classificação de texto para identificar **sentimentos** em postagens relacionadas à saúde mental, apoiando insights de bem‑estar e sofrimento emocional.

## Base de dados
https://www.kaggle.com/datasets/infamouscoder/mental-health-social-media

## 📂 Estrutura do Repositório
```
projeto-aplicado-2/
├─ data_base.csv              # dados brutos
├─ preprocess.py              # script principal (REFATORADO)
├─ text_processor.py          # processamento de texto
├─ data_validator.py          # validação de dados
├─ data_splitter.py           # divisão treino/teste
├─ report_generator.py        # geração de relatórios
├─ config.py                  # configurações do sistema
├─ run_preprocess.py          # script de execução simplificado
├─ requirements.txt           # dependências do projeto
├─ README.md                  # este arquivo
└─ data/cleaned/              # saídas do pré-processamento
    ├─ cleaned_data.csv       # base completa, já tratada
    ├─ train.csv              # divisão de treino (estratificada)
    ├─ test.csv               # divisão de teste (estratificada)
    ├─ preprocess_report.json # relatório detalhado do processamento
    └─ preprocess.log         # log detalhado da execução
```

## 🧰 Dependências

### Instalação Completa
```bash
pip install -r requirements.txt
```

## 🧪 Pipeline de Tratamento Melhorado

### 1. **Validação de Dados**
- Verificação de colunas obrigatórias (`post_text`, `label`)
- Validação de tipos de dados
- Detecção de valores nulos
- Verificação de integridade

### 2. **Limpeza de Texto Avançada**
- Normalização Unicode (remoção de acentos)
- Remoção de URLs, menções (@), RT, emojis
- Preservação de hashtags (sem o símbolo #)
- Colapso de espaços múltiplos
- Remoção de pontuação

### 3. **Processamento Otimizado**
- Processamento em lote para melhor performance
- Remoção de stopwords em português e inglês
- Filtragem por comprimento mínimo de texto
- Remoção de duplicados

### 4. **Divisão Inteligente**
- Divisão estratificada (preserva proporção de classes)
- Fallback para divisão simples se necessário
- Configuração flexível de tamanho do teste

## ▶️ Como Executar

### Método 1: Script Simplificado (Recomendado)
```bash
python run_preprocess.py
```

### Método 2: Linha de Comando Completa
```bash
python preprocess.py \
  --input "data_base.csv" \
  --outdir "data/cleaned" \
  --test-size 0.2 \
  --seed 42 \
  --min-text-length 3 \
  --verbose
```

### Opções Disponíveis
- `--input`: Caminho para o arquivo CSV de entrada
- `--outdir`: Diretório de saída (padrão: `data/cleaned`)
- `--test-size`: Proporção do conjunto de teste (0.0-1.0)
- `--seed`: Seed para reprodutibilidade
- `--min-text-length`: Comprimento mínimo do texto após limpeza
- `--no-stopwords`: Não remover stopwords
- `--verbose`: Modo verboso com logging detalhado

## 📊 Saídas Geradas

### Arquivos de Dados
- `cleaned_data.csv`: Base completa processada
- `train.csv`: Conjunto de treino (80% por padrão)
- `test.csv`: Conjunto de teste (20% por padrão)

### Arquivos de Relatório
- `preprocess_report.json`: Estatísticas detalhadas
- `preprocess.log`: Log completo da execução

### Exemplo de Relatório JSON
```json
{
  "input_rows": 23077,
  "cleaned_rows": 18543,
  "removed_rows": 4534,
  "classes": {"0": 9251, "1": 9292},
  "train_rows": 14834,
  "test_rows": 3709,
  "test_size": 0.2,
  "seed": 42,
  "stopwords_removed": true,
  "min_text_length": 3
}
```

## 📏 Métricas Sugeridas (para a fase de modelagem)
- **Acurácia**
- **Precisão, Recall, F1-score** (macro/micro)
- **Matriz de confusão**
- **AUC-ROC** (para classificação binária)

## 📈 Próximos Passos (Etapa 3)
- Treinar modelos base (Naive Bayes, SVM)
- Comparar com modelos avançados (LSTM/Transformers)
- Análise exploratória de dados (EDA)
- Storytelling com gráficos e insights
- Validação cruzada e tuning de hiperparâmetros

## 🐛 Solução de Problemas

### Erro: "Arquivo não encontrado"
- Verifique se `data_base.csv` está no diretório correto
- Use caminho absoluto se necessário

### Erro: "Coluna obrigatória ausente"
- Verifique se o CSV possui as colunas `post_text` e `label`
- Verifique se os nomes das colunas estão corretos

### Erro: "Nenhum dado válido restou"
- Ajuste `--min-text-length` para um valor menor
- Verifique se os dados de entrada não estão muito sujos

### Performance Lenta
- Use `--no-stopwords` para pular remoção de stopwords
- Processe em lotes menores se necessário

---

## 🧩 Etapa 2 — Produto Analítico, EDA, Tratamento e Métricas

Esta versão consolida a Etapa 2 com:
- **Pré-processamento** (`preprocess.py`): valida colunas (`post_text`, `label`), limpeza robusta (URLs, menções, emojis, RT, pontuação), normalização unicode, stopwords (pt/en) e split treino/teste.
- **EDA** (`notebooks/eda.ipynb`): distribuição de classes e comprimento dos textos.
- **Treino/Avaliação** (`src/train_baselines.py`): TF‑IDF + LogisticRegression/LinearSVC/MultinomialNB.
- **Métricas** (em `data/metrics/`): accuracy, precision_macro, recall_macro, f1_macro, classification_report (JSON e CSV) + matriz de confusão (PNG em `data/figures/`).

### ▶️ Como executar
1) Pré-processamento:
```
python preprocess.py --input data_base.csv --outdir data/cleaned --test-size 0.2 --seed 42 --min-text-length 3 --verbose
```
2) Treinar baseline:
```
python src/train_baselines.py --data-dir data/cleaned --model logreg
```
Saídas: `data/metrics/*`, `data/figures/*`.

### 📏 Métricas
Acurácia, Precisão (macro), Recall (macro), F1‑macro via `sklearn.metrics`.

