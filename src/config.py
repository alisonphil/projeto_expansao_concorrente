"""
Configurações do Projeto - Modelo Preditivo de Expansão Concorrencial

Este arquivo contém todas as constantes, caminhos e parâmetros utilizados no projeto.
"""

from pathlib import Path

# =============================================================================
# CAMINHOS DO PROJETO
# =============================================================================
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / 'data'
RAW_DATA_DIR = DATA_DIR / 'raw'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'
OUTPUTS_DIR = PROJECT_ROOT / 'outputs'
FIGURES_DIR = OUTPUTS_DIR / 'figures'
MODELS_DIR = OUTPUTS_DIR / 'models'
REPORTS_DIR = OUTPUTS_DIR / 'reports'

# Arquivos
RAW_DATA_FILE = RAW_DATA_DIR / 'dados.xlsx'
PROCESSED_DATA_FILE = PROCESSED_DATA_DIR / 'dados_processados.parquet'

# =============================================================================
# VARIÁVEIS DO DATASET
# =============================================================================
# Variável alvo
TARGET = 'conc_no_municipio'

# Variáveis de identificação (não usar como features)
ID_VARS = ['Ibge_6', 'estado', 'regiao']

# Variáveis derivadas do target (data leakage - remover)
DISTANCE_VARS = [
    'dist_0_10km', 'dist_10_20km', 'dist_20_30km', 
    'dist_30_50km', 'dist_50km_mais'
]

# Variáveis relacionadas ao concorrente (não usar como features)
COMPETITOR_VARS = ['conco_clinica', 'distancia']

# Componentes do IDHM (remover por multicolinearidade)
IDHM_COMPONENTS = ['IDHM_renda', 'IDHM_longevidade', 'IDHM_educacao']

# =============================================================================
# MAPEAMENTO DE INFRAESTRUTURA CNES
# =============================================================================
INFRAESTRUTURA_MAPPING = {
    'hosp_privado': [
        'Privado_HOSPITAL_GERAL',
        'Privado_HOSPITAL_ESPECIALIZADO',
        'Privado_HOSPITAL/DIA_-_ISOLADO'
    ],
    'hosp_publico': [
        'Publico_HOSPITAL_GERAL',
        'Publico_HOSPITAL_ESPECIALIZADO',
        'Publico_HOSPITAL/DIA_-_ISOLADO',
        'Publico_UNIDADE_MISTA'
    ],
    'urgencia_privado': [
        'Privado_UNIDADE_MISTA',
        'Privado_PRONTO_ATENDIMENTO',
        'Privado_PRONTO_SOCORRO_GERAL',
        'Privado_PRONTO_SOCORRO_ESPECIALIZADO',
        'Privado_UNIDADE_MOVEL_DE_NIVEL_PRE-HOSPITALAR_NA_AREA_DE_URGENCIA',
        'Privado_UNIDADE_MOVEL_TERRESTRE'
    ],
    'urgencia_publico': [
        'Publico_PRONTO_ATENDIMENTO',
        'Publico_PRONTO_SOCORRO_GERAL',
        'Publico_PRONTO_SOCORRO_ESPECIALIZADO',
        'Publico_CENTRAL_DE_REGULACAO_MEDICA_DAS_URGENCIAS',
        'Publico_UNIDADE_MOVEL_DE_NIVEL_PRE-HOSPITALAR_NA_AREA_DE_URGENCIA',
        'Publico_UNIDADE_MOVEL_FLUVIAL',
        'Publico_UNIDADE_MOVEL_TERRESTRE'
    ],
    'atencao_basica_publico': [
        'Publico_POSTO_DE_SAUDE',
        'Publico_CENTRO_DE_SAUDE/UNIDADE_BASICA',
        'Publico_CENTRO_DE_APOIO_A_SAUDE_DA_FAMILIA',
        'Publico_POLO_ACADEMIA_DA_SAUDE'
    ],
    'atencao_basica_privado': [
        'Privado_POSTO_DE_SAUDE',
        'Privado_CENTRO_DE_SAUDE/UNIDADE_BASICA'
    ],
    'diagnostico_privado': [
        'Privado_UNIDADE_DE_APOIO_DIAGNOSE_E_TERAPIA_(SADT_ISOLADO)',
        'Privado_LABORATORIO_CENTRAL_DE_SAUDE_PUBLICA_LACEN',
        'Privado_LABORATORIO_DE_SAUDE_PUBLICA',
        'Privado_CENTRO_DE_ATENCAO_HEMOTERAPIA_E_OU_HEMATOLOGICA'
    ],
    'diagnostico_publico': [
        'Publico_UNIDADE_DE_APOIO_DIAGNOSE_E_TERAPIA_(SADT_ISOLADO)',
        'Publico_LABORATORIO_CENTRAL_DE_SAUDE_PUBLICA_LACEN',
        'Publico_LABORATORIO_DE_SAUDE_PUBLICA',
        'Publico_CENTRO_DE_ATENCAO_HEMOTERAPIA_E_OU_HEMATOLOGICA'
    ],
    'saude_mental_privado': [
        'Privado_CENTRO_DE_ATENCAO_PSICOSSOCIAL',
        'Privado_UNIDADE_DE_ATENCAO_EM_REGIME_RESIDENCIAL'
    ],
    'saude_mental_publico': [
        'Publico_CENTRO_DE_ATENCAO_PSICOSSOCIAL',
        'Publico_UNIDADE_DE_ATENCAO_EM_REGIME_RESIDENCIAL'
    ],
    'ambulatorial_privado': [
        'Privado_POLICLINICA',
        'Privado_CLINICA/CENTRO_DE_ESPECIALIDADE',
        'Privado_CONSULTORIO_ISOLADO'
    ],
    'ambulatorial_publico': [
        'Publico_POLICLINICA',
        'Publico_CLINICA/CENTRO_DE_ESPECIALIDADE',
        'Publico_CONSULTORIO_ISOLADO'
    ],
    'farmacia_privado': ['Privado_FARMACIA'],
    'farmacia_publico': ['Publico_FARMACIA'],
    'apoio_privado': [
        'Privado_OFICINA_ORTOPEDICA',
        'Privado_SERVICO_DE_ATENCAO_DOMICILIAR_ISOLADO(HOME_CARE)',
        'Privado_CENTRAL_DE_GESTAO_EM_SAUDE',
        'Privado_TELESSAUDE',
        'Privado_POLO_DE_PREVENCAO_DE_DOENCAS_E_AGRAVOS_E_PROMOCAO_DA_SAUDE',
        'Privado_CENTRO_DE_IMUNIZACAO'
    ],
    'apoio_publico': [
        'Publico_OFICINA_ORTOPEDICA',
        'Publico_SERVICO_DE_ATENCAO_DOMICILIAR_ISOLADO(HOME_CARE)',
        'Publico_CENTRAL_DE_GESTAO_EM_SAUDE',
        'Publico_TELESSAUDE',
        'Publico_UNIDADE_DE_VIGILANCIA_EM_SAUDE',
        'Publico_POLO_DE_PREVENCAO_DE_DOENCAS_E_AGRAVOS_E_PROMOCAO_DA_SAUDE',
        'Publico_CENTRO_DE_IMUNIZACAO'
    ]
}

# =============================================================================
# PARÂMETROS DE MODELAGEM
# =============================================================================
RANDOM_STATE = 42
TEST_SIZE = 0.3
CV_FOLDS = 5

# Parâmetros Gradient Boosting (regularizado para evitar overfitting)
GB_PARAMS = {
    'n_estimators': 100,
    'max_depth': 4,
    'min_samples_leaf': 10,
    'min_samples_split': 20,
    'learning_rate': 0.1,
    'subsample': 0.8,
    'random_state': RANDOM_STATE
}

# =============================================================================
# CLASSIFICAÇÃO DE RISCO
# =============================================================================
RISK_THRESHOLDS = {
    'MUITO_ALTO': 0.7,
    'ALTO': 0.5,
    'MEDIO': 0.3,
    'BAIXO': 0.1
}

# =============================================================================
# CORES PARA VISUALIZAÇÕES
# =============================================================================
COLORS = {
    'primary': '#2E86AB',
    'secondary': '#A23B72',
    'success': '#28A745',
    'danger': '#DC3545',
    'warning': '#FFC107',
    'info': '#17A2B8',
    'light': '#F8F9FA',
    'dark': '#343A40'
}
