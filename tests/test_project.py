"""
Testes Unitários do Projeto

Uso:
    pytest tests/test_project.py -v
"""

import pytest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Adicionar src ao path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))
from config import *


class TestConfig:
    """Testes das configurações."""
    
    def test_paths_exist(self):
        """Verifica se os caminhos básicos estão definidos."""
        assert PROJECT_ROOT is not None
        assert DATA_DIR is not None
        assert RAW_DATA_DIR is not None
    
    def test_target_defined(self):
        """Verifica se a variável alvo está definida."""
        assert TARGET == 'conc_no_municipio'
    
    def test_infraestrutura_mapping(self):
        """Verifica se o mapeamento de infraestrutura está completo."""
        assert len(INFRAESTRUTURA_MAPPING) == 16
        assert 'hosp_privado' in INFRAESTRUTURA_MAPPING
        assert 'urgencia_publico' in INFRAESTRUTURA_MAPPING


class TestDataLoading:
    """Testes de carregamento de dados."""
    
    def test_raw_data_exists(self):
        """Verifica se o arquivo de dados brutos existe."""
        assert RAW_DATA_FILE.exists(), f"Arquivo não encontrado: {RAW_DATA_FILE}"
    
    def test_raw_data_loads(self):
        """Verifica se os dados brutos carregam corretamente."""
        df = pd.read_excel(RAW_DATA_FILE)
        assert len(df) == 5570
        assert TARGET in df.columns
    
    def test_processed_data_exists(self):
        """Verifica se os dados processados existem."""
        assert PROCESSED_DATA_FILE.exists(), f"Arquivo não encontrado: {PROCESSED_DATA_FILE}"
    
    def test_processed_data_loads(self):
        """Verifica se os dados processados carregam corretamente."""
        df = pd.read_parquet(PROCESSED_DATA_FILE)
        assert len(df) == 5570
        assert TARGET in df.columns


class TestPreprocessing:
    """Testes de pré-processamento."""
    
    @pytest.fixture
    def processed_data(self):
        """Carrega dados processados."""
        return pd.read_parquet(PROCESSED_DATA_FILE)
    
    def test_no_missing_values(self, processed_data):
        """Verifica se não há valores ausentes nas principais colunas."""
        main_cols = ['populacao', 'renda_media', 'IDHM', TARGET]
        for col in main_cols:
            assert processed_data[col].isna().sum() == 0, f"Valores ausentes em {col}"
    
    def test_idhm_components_removed(self, processed_data):
        """Verifica se componentes do IDHM foram removidos."""
        for comp in IDHM_COMPONENTS:
            assert comp not in processed_data.columns, f"{comp} não foi removido"
    
    def test_aggregated_features_exist(self, processed_data):
        """Verifica se as features agregadas existem."""
        expected = ['hosp_privado', 'hosp_publico', 'urgencia_privado', 
                   'urgencia_publico', 'diagnostico_privado']
        for feat in expected:
            assert feat in processed_data.columns, f"{feat} não encontrado"
    
    def test_per_capita_features_exist(self, processed_data):
        """Verifica se as features per capita existem."""
        pc_cols = [c for c in processed_data.columns if c.endswith('_pc')]
        assert len(pc_cols) >= 10, "Poucas features per capita"
    
    def test_region_dummies_exist(self, processed_data):
        """Verifica se as dummies regionais existem."""
        dummy_cols = [c for c in processed_data.columns if c.startswith('regiao_')]
        assert len(dummy_cols) == 4, "Esperado 4 dummies regionais"


class TestModeling:
    """Testes dos modelos."""
    
    def test_models_exist(self):
        """Verifica se os modelos foram salvos."""
        assert (MODELS_DIR / 'logistic_regression.joblib').exists()
        assert (MODELS_DIR / 'gradient_boosting.joblib').exists()
        assert (MODELS_DIR / 'scaler.joblib').exists()
    
    def test_feature_cols_saved(self):
        """Verifica se a lista de features foi salva."""
        assert (MODELS_DIR / 'feature_cols.txt').exists()
        
        with open(MODELS_DIR / 'feature_cols.txt', 'r') as f:
            features = f.read().strip().split('\n')
        
        assert len(features) > 30, "Poucas features salvas"
    
    def test_model_comparison_report(self):
        """Verifica se o relatório de comparação foi gerado."""
        report_file = REPORTS_DIR / 'model_comparison.csv'
        assert report_file.exists()
        
        report = pd.read_csv(report_file)
        assert 'Métrica' in report.columns
        assert 'Regressão Logística' in report.columns
        assert 'Gradient Boosting' in report.columns


class TestPredictions:
    """Testes das predições."""
    
    def test_predictions_report_exists(self):
        """Verifica se o relatório de predições foi gerado."""
        report_file = REPORTS_DIR / 'probabilidades_expansao_concorrente.xlsx'
        assert report_file.exists()
    
    def test_predictions_report_content(self):
        """Verifica conteúdo do relatório de predições."""
        report_file = REPORTS_DIR / 'probabilidades_expansao_concorrente.xlsx'
        df = pd.read_excel(report_file, sheet_name='Probabilidades')
        
        # Verificar colunas
        expected_cols = ['ranking', 'cod_ibge', 'estado', 'prob_media', 'classificacao_risco']
        for col in expected_cols:
            assert col in df.columns, f"Coluna {col} não encontrada"
        
        # Verificar valores
        assert len(df) > 5000, "Poucos municípios no relatório"
        assert df['prob_media'].min() >= 0, "Probabilidade negativa encontrada"
        assert df['prob_media'].max() <= 1, "Probabilidade > 1 encontrada"
    
    def test_risk_classification(self):
        """Verifica classificação de risco."""
        report_file = REPORTS_DIR / 'probabilidades_expansao_concorrente.xlsx'
        df = pd.read_excel(report_file, sheet_name='Probabilidades')
        
        valid_risks = ['MUITO ALTO', 'ALTO', 'MÉDIO', 'BAIXO', 'MUITO BAIXO']
        assert df['classificacao_risco'].isin(valid_risks).all(), "Classificação inválida"


class TestVisualizations:
    """Testes das visualizações."""
    
    def test_figures_generated(self):
        """Verifica se os gráficos foram gerados."""
        expected_figures = [
            '01_target_distribution.png',
            '02_correlation_with_target.png',
            '03_roc_curve_comparison.png',
            '04_confusion_matrices.png',
            '05_feature_importance.png',
            '06_odds_ratios.png',
            '07_metrics_comparison.png',
            '08_risk_distribution.png'
        ]
        
        for fig in expected_figures:
            fig_path = FIGURES_DIR / fig
            assert fig_path.exists(), f"Gráfico não encontrado: {fig}"


if __name__ == "__main__":
    pytest.main([__file__, '-v'])
