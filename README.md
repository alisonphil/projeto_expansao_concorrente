# Modelo Preditivo de Expansão Concorrencial

## 📋 Sobre o Projeto

Este projeto desenvolve um modelo de machine learning para prever a probabilidade de municípios brasileiros receberem novos estabelecimentos de saúde de concorrentes.

### Objetivos
- Identificar municípios com maior potencial de entrada de concorrentes
- Antecipar movimentos estratégicos da concorrência
- Subsidiar decisões de expansão territorial
- Classificar municípios por nível de risco

## 📊 Resultados

### Performance dos Modelos

| Métrica | Regressão Logística | Gradient Boosting |
|---------|:-------------------:|:-----------------:|
| ROC-AUC | 0.9095 | **0.9535** |
| F1-Score | 0.5755 | **0.7399** |
| Precision | 0.4570 | **0.7063** |
| Recall | **0.7769** | 0.7769 |

### Classificação de Risco

| Classificação | Probabilidade | Municípios |
|---------------|:-------------:|:----------:|
| 🔴 MUITO ALTO | ≥ 70% | 71 |
| 🟠 ALTO | 50% - 70% | 87 |
| 🟡 MÉDIO | 30% - 50% | 253 |
| 🟢 BAIXO | 10% - 30% | 1.442 |
| ⚪ MUITO BAIXO | < 10% | 3.283 |

## 🛠️ Tecnologias

- Python 3.12+
- Pandas, NumPy
- Scikit-learn
- Imbalanced-learn (SMOTE)
- Matplotlib, Seaborn
- Pytest

## 📁 Estrutura do Projeto

```
projeto_expansao_v2/
├── data/
│   ├── raw/                    # Dados brutos
│   │   └── dados.xlsx
│   └── processed/              # Dados processados
│       └── dados_processados.parquet
├── scripts/                    # Scripts executáveis
│   ├── 01_exploratory_analysis.py
│   ├── 02_preprocessing.py
│   ├── 03_modeling.py
│   └── 04_predict_probabilities.py
├── src/                        # Módulos de configuração
│   ├── __init__.py
│   └── config.py
├── outputs/
│   ├── figures/                # Visualizações
│   ├── models/                 # Modelos treinados
│   └── reports/                # Relatórios
├── tests/                      # Testes unitários
│   └── test_project.py
├── requirements.txt
└── README.md
```

## 🚀 Como Executar

### 1. Instalação

```bash
# Clone o repositório
git clone https://github.com/alisonphil/projeto_expansao_concorrente.git
cd projeto_expansao_concorrente

# Crie um ambiente virtual
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou: venv\Scripts\activate  # Windows

# Instale as dependências
pip install -r requirements.txt
```

### 2. Execução dos Scripts

Execute os scripts na ordem:

```bash
# 1. Análise Exploratória
python scripts/01_exploratory_analysis.py

# 2. Pré-processamento
python scripts/02_preprocessing.py

# 3. Modelagem
python scripts/03_modeling.py

# 4. Geração de Probabilidades
python scripts/04_predict_probabilities.py
```

### 3. Testes

```bash
pytest tests/test_project.py -v
```

## 📈 Metodologia

### Dados
- **5.570 municípios** brasileiros
- **83 variáveis** originais
- Fontes: CNES, IBGE, Atlas Brasil

### Pré-processamento
1. Imputação de IDHM por média estadual
2. Remoção de componentes do IDHM (multicolinearidade)
3. Agregação de 60 variáveis CNES em 16 categorias
4. Criação de variáveis per capita
5. Dummies regionais

### Modelos
- **Regressão Logística**: Class weights para desbalanceamento
- **Gradient Boosting**: SMOTE + regularização

### Validação
- Split 70/30 estratificado
- Cross-validation 5-fold

## 📝 Saídas

### Relatórios
- `model_comparison.csv`: Comparação de métricas
- `probabilidades_expansao_concorrente.xlsx`: Ranking completo

### Visualizações
- Curvas ROC comparativas
- Matrizes de confusão
- Feature importance
- Odds ratios
- Distribuição de risco

## 👤 Autor

**Alison Philipe Freitas Santos**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=flat&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/alison-philipe-freitas-santos/)
[![GitHub](https://img.shields.io/badge/GitHub-100000?style=flat&logo=github&logoColor=white)](https://github.com/alisonphil)
[![Email](https://img.shields.io/badge/Email-D14836?style=flat&logo=gmail&logoColor=white)](mailto:alisonphilipe@gmail.com)

## 📄 Licença

Este projeto está sob a licença MIT.
