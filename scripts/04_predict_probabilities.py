"""
04 - Predição de Probabilidades

Este script gera o relatório de probabilidades de expansão:
- Carrega os modelos treinados
- Calcula probabilidades para municípios sem concorrente
- Classifica por nível de risco
- Gera relatório em Excel

Uso:
    python scripts/04_predict_probabilities.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import sys
from pathlib import Path

# Adicionar src ao path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))
from config import *

# Configurações de visualização
plt.style.use('seaborn-v0_8-whitegrid')


def load_data_and_models():
    """Carrega dados processados e modelos treinados."""
    print("="*60)
    print("1. CARREGAMENTO DE DADOS E MODELOS")
    print("="*60)
    
    # Carregar dados processados
    df = pd.read_parquet(PROCESSED_DATA_FILE)
    print(f"✓ Dados carregados: {df.shape[0]} linhas")
    
    # Carregar dados originais para informações complementares
    df_original = pd.read_excel(RAW_DATA_FILE)
    
    # Adicionar informações do original
    df['Ibge_6'] = df_original['Ibge_6'].values
    df['estado'] = df_original['estado'].values
    df['regiao'] = df_original['regiao'].values
    
    # Carregar modelos
    model_lr = joblib.load(MODELS_DIR / 'logistic_regression.joblib')
    model_gb = joblib.load(MODELS_DIR / 'gradient_boosting.joblib')
    scaler = joblib.load(MODELS_DIR / 'scaler.joblib')
    
    # Carregar lista de features
    with open(MODELS_DIR / 'feature_cols.txt', 'r') as f:
        feature_cols = f.read().strip().split('\n')
    
    print(f"✓ Modelos carregados: Regressão Logística, Gradient Boosting")
    print(f"✓ Features: {len(feature_cols)}")
    
    return df, model_lr, model_gb, scaler, feature_cols


def classify_risk(prob):
    """Classifica a probabilidade em níveis de risco."""
    if prob >= RISK_THRESHOLDS['MUITO_ALTO']:
        return 'MUITO ALTO'
    elif prob >= RISK_THRESHOLDS['ALTO']:
        return 'ALTO'
    elif prob >= RISK_THRESHOLDS['MEDIO']:
        return 'MÉDIO'
    elif prob >= RISK_THRESHOLDS['BAIXO']:
        return 'BAIXO'
    else:
        return 'MUITO BAIXO'


def generate_predictions(df, model_lr, model_gb, scaler, feature_cols):
    """Gera probabilidades para municípios sem concorrente."""
    print("\n" + "="*60)
    print("2. GERAÇÃO DE PROBABILIDADES")
    print("="*60)
    
    # Filtrar municípios sem concorrente
    df_sem_concorrente = df[df[TARGET] == 0].copy()
    print(f"✓ Municípios sem concorrente: {len(df_sem_concorrente)}")
    
    # Preparar features
    X = df_sem_concorrente[feature_cols]
    X_scaled = scaler.transform(X)
    
    # Gerar probabilidades
    prob_lr = model_lr.predict_proba(X_scaled)[:, 1]
    prob_gb = model_gb.predict_proba(X)[:, 1]
    
    # Criar DataFrame de resultados
    resultado = pd.DataFrame({
        'cod_ibge': df_sem_concorrente['Ibge_6'].values,
        'estado': df_sem_concorrente['estado'].values,
        'regiao': df_sem_concorrente['regiao'].values,
        'populacao': df_sem_concorrente['populacao'].values,
        'renda_media': df_sem_concorrente['renda_media'].values,
        'IDHM': df_sem_concorrente['IDHM'].values,
        'plano_saude_pop': df_sem_concorrente['plano_saude_pop'].values,
        'prob_logistica': prob_lr,
        'prob_gradient_boosting': prob_gb
    })
    
    # Calcular média e classificar
    resultado['prob_media'] = (resultado['prob_logistica'] + resultado['prob_gradient_boosting']) / 2
    resultado['classificacao_risco'] = resultado['prob_media'].apply(classify_risk)
    
    # Ordenar e rankear
    resultado = resultado.sort_values('prob_media', ascending=False)
    resultado['ranking'] = range(1, len(resultado) + 1)
    
    # Reordenar colunas
    resultado = resultado[[
        'ranking', 'cod_ibge', 'estado', 'regiao', 'populacao',
        'renda_media', 'IDHM', 'plano_saude_pop',
        'prob_logistica', 'prob_gradient_boosting', 'prob_media',
        'classificacao_risco'
    ]]
    
    # Arredondar valores
    resultado['prob_logistica'] = resultado['prob_logistica'].round(4)
    resultado['prob_gradient_boosting'] = resultado['prob_gradient_boosting'].round(4)
    resultado['prob_media'] = resultado['prob_media'].round(4)
    resultado['renda_media'] = resultado['renda_media'].round(2)
    resultado['IDHM'] = resultado['IDHM'].round(3)
    
    return resultado


def print_summary(resultado):
    """Imprime resumo dos resultados."""
    print("\n" + "="*60)
    print("3. RESUMO POR CLASSIFICAÇÃO DE RISCO")
    print("="*60)
    
    resumo = resultado['classificacao_risco'].value_counts()
    for risco in ['MUITO ALTO', 'ALTO', 'MÉDIO', 'BAIXO', 'MUITO BAIXO']:
        count = resumo.get(risco, 0)
        pct = count / len(resultado) * 100
        print(f"  {risco:<12}: {count:>5} municípios ({pct:.1f}%)")
    
    print("\n" + "="*60)
    print("TOP 20 MUNICÍPIOS COM MAIOR PROBABILIDADE")
    print("="*60)
    print(resultado[['ranking', 'cod_ibge', 'estado', 'populacao', 
                     'prob_media', 'classificacao_risco']].head(20).to_string(index=False))
    
    print("\n" + "="*60)
    print("RESUMO POR REGIÃO")
    print("="*60)
    regiao_resumo = resultado.groupby('regiao').agg({
        'cod_ibge': 'count',
        'prob_media': 'mean',
        'classificacao_risco': lambda x: (x.isin(['MUITO ALTO', 'ALTO'])).sum()
    }).rename(columns={
        'cod_ibge': 'municipios',
        'prob_media': 'prob_media',
        'classificacao_risco': 'alto_risco'
    }).sort_values('prob_media', ascending=False)
    print(regiao_resumo.round(4))


def create_summary_sheets(resultado):
    """Cria DataFrames de resumo para as abas do Excel."""
    # Resumo executivo
    resumo_exec = pd.DataFrame({
        'Métrica': [
            'Total de municípios sem concorrente',
            'Municípios com risco MUITO ALTO (≥70%)',
            'Municípios com risco ALTO (50-70%)',
            'Municípios com risco MÉDIO (30-50%)',
            'Municípios com risco BAIXO (10-30%)',
            'Municípios com risco MUITO BAIXO (<10%)',
            'Probabilidade média geral',
            'Probabilidade máxima',
            'Probabilidade mínima'
        ],
        'Valor': [
            len(resultado),
            len(resultado[resultado['classificacao_risco'] == 'MUITO ALTO']),
            len(resultado[resultado['classificacao_risco'] == 'ALTO']),
            len(resultado[resultado['classificacao_risco'] == 'MÉDIO']),
            len(resultado[resultado['classificacao_risco'] == 'BAIXO']),
            len(resultado[resultado['classificacao_risco'] == 'MUITO BAIXO']),
            f"{resultado['prob_media'].mean():.2%}",
            f"{resultado['prob_media'].max():.2%}",
            f"{resultado['prob_media'].min():.2%}"
        ]
    })
    
    # Por estado
    estado_resumo = resultado.groupby('estado').agg({
        'cod_ibge': 'count',
        'prob_media': 'mean'
    }).rename(columns={
        'cod_ibge': 'municipios',
        'prob_media': 'prob_media'
    }).sort_values('prob_media', ascending=False).reset_index()
    
    # Por região
    regiao_resumo = resultado.groupby('regiao').agg({
        'cod_ibge': 'count',
        'prob_media': 'mean',
        'classificacao_risco': lambda x: (x.isin(['MUITO ALTO', 'ALTO'])).sum()
    }).rename(columns={
        'cod_ibge': 'municipios',
        'prob_media': 'prob_media',
        'classificacao_risco': 'municipios_alto_risco'
    }).sort_values('prob_media', ascending=False).reset_index()
    
    return resumo_exec, estado_resumo, regiao_resumo


def plot_risk_distribution(resultado):
    """Plota distribuição de risco."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = [COLORS['danger'], '#fd7e14', COLORS['warning'], 
              COLORS['success'], '#6c757d']
    riscos = ['MUITO ALTO', 'ALTO', 'MÉDIO', 'BAIXO', 'MUITO BAIXO']
    resumo_risco = resultado['classificacao_risco'].value_counts()
    valores = [resumo_risco.get(r, 0) for r in riscos]
    
    bars = ax.bar(riscos, valores, color=colors, edgecolor='black', linewidth=1.2)
    
    for bar, val in zip(bars, valores):
        pct = val / len(resultado) * 100
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 80,
                f'{val:,}\n({pct:.1f}%)', ha='center', fontsize=11, fontweight='bold')
    
    ax.set_ylabel('Número de Municípios', fontsize=12)
    ax.set_xlabel('Classificação de Risco', fontsize=12)
    ax.set_title('Distribuição de Municípios por Probabilidade de Expansão Concorrencial',
                 fontsize=14, fontweight='bold')
    ax.set_ylim(0, max(valores) * 1.15)
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / '08_risk_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n✓ Gráfico salvo: 08_risk_distribution.png")


def export_report(resultado, resumo_exec, estado_resumo, regiao_resumo):
    """Exporta relatório completo para Excel."""
    print("\n" + "="*60)
    print("4. EXPORTAÇÃO DO RELATÓRIO")
    print("="*60)
    
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    output_file = REPORTS_DIR / 'probabilidades_expansao_concorrente.xlsx'
    
    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        resultado.to_excel(writer, sheet_name='Probabilidades', index=False)
        resumo_exec.to_excel(writer, sheet_name='Resumo Executivo', index=False)
        estado_resumo.to_excel(writer, sheet_name='Por Estado', index=False)
        regiao_resumo.to_excel(writer, sheet_name='Por Região', index=False)
    
    print(f"✓ Relatório salvo: {output_file}")
    print(f"✓ Total de municípios analisados: {len(resultado)}")


def main():
    """Função principal."""
    print("\n" + "="*60)
    print("GERAÇÃO DE RELATÓRIO DE PROBABILIDADES")
    print("Modelo Preditivo de Expansão Concorrencial")
    print("="*60)
    
    # Pipeline
    df, model_lr, model_gb, scaler, feature_cols = load_data_and_models()
    resultado = generate_predictions(df, model_lr, model_gb, scaler, feature_cols)
    print_summary(resultado)
    
    # Criar resumos
    resumo_exec, estado_resumo, regiao_resumo = create_summary_sheets(resultado)
    
    # Visualização
    plot_risk_distribution(resultado)
    
    # Exportar
    export_report(resultado, resumo_exec, estado_resumo, regiao_resumo)
    
    print("\n" + "="*60)
    print("✓ RELATÓRIO DE PROBABILIDADES GERADO!")
    print("="*60)
    
    return resultado


if __name__ == "__main__":
    resultado = main()
