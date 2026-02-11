"""
01 - Análise Exploratória de Dados

Este script realiza a análise exploratória inicial dos dados:
- Carregamento e verificação dos dados
- Análise de valores ausentes
- Distribuição da variável alvo
- Estatísticas descritivas
- Análise de correlação

Uso:
    python scripts/01_exploratory_analysis.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sys
from pathlib import Path

# Adicionar src ao path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))
from config import *

# Configurações de visualização
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12

def load_data():
    """Carrega os dados brutos."""
    print("="*60)
    print("1. CARREGAMENTO DOS DADOS")
    print("="*60)
    
    df = pd.read_excel(RAW_DATA_FILE)
    print(f"✓ Arquivo carregado: {RAW_DATA_FILE.name}")
    print(f"✓ Dimensões: {df.shape[0]} linhas x {df.shape[1]} colunas")
    
    return df


def analyze_missing_values(df):
    """Analisa valores ausentes."""
    print("\n" + "="*60)
    print("2. VALORES AUSENTES")
    print("="*60)
    
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    
    if len(missing) > 0:
        print("\nColunas com valores ausentes:")
        for col, count in missing.items():
            pct = count / len(df) * 100
            print(f"  - {col}: {count} ({pct:.2f}%)")
    else:
        print("✓ Nenhum valor ausente encontrado!")
    
    return missing


def analyze_target(df):
    """Analisa a distribuição da variável alvo."""
    print("\n" + "="*60)
    print("3. VARIÁVEL ALVO: conc_no_municipio")
    print("="*60)
    
    target_counts = df[TARGET].value_counts()
    target_pct = df[TARGET].value_counts(normalize=True) * 100
    
    print(f"\nDistribuição:")
    print(f"  - Sem concorrente (0): {target_counts[0]:,} municípios ({target_pct[0]:.2f}%)")
    print(f"  - Com concorrente (1): {target_counts[1]:,} municípios ({target_pct[1]:.2f}%)")
    print(f"\nRazão de desbalanceamento: {target_counts[0]/target_counts[1]:.1f}:1")
    
    # Gráfico
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = [COLORS['primary'], COLORS['secondary']]
    bars = ax.bar(['Sem Concorrente', 'Com Concorrente'], 
                  [target_counts[0], target_counts[1]], 
                  color=colors, edgecolor='black', linewidth=1.2)
    
    for bar, count, pct in zip(bars, target_counts, target_pct):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                f'{count:,}\n({pct:.1f}%)', ha='center', fontsize=12, fontweight='bold')
    
    ax.set_ylabel('Número de Municípios')
    ax.set_title('Distribuição da Variável Alvo', fontsize=14, fontweight='bold')
    ax.set_ylim(0, target_counts[0] * 1.15)
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / '01_target_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n✓ Gráfico salvo: 01_target_distribution.png")
    
    return target_counts


def analyze_by_region(df):
    """Analisa a distribuição por região."""
    print("\n" + "="*60)
    print("4. ANÁLISE POR REGIÃO")
    print("="*60)
    
    region_analysis = df.groupby('regiao').agg({
        TARGET: ['count', 'sum', 'mean']
    }).round(4)
    region_analysis.columns = ['total', 'com_concorrente', 'taxa']
    region_analysis['taxa_pct'] = (region_analysis['taxa'] * 100).round(2)
    region_analysis = region_analysis.sort_values('taxa', ascending=False)
    
    print("\nTaxa de presença do concorrente por região:")
    for region, row in region_analysis.iterrows():
        print(f"  - {region}: {row['com_concorrente']:.0f}/{row['total']:.0f} ({row['taxa_pct']:.2f}%)")
    
    return region_analysis


def analyze_by_state(df):
    """Analisa a distribuição por estado (top 10)."""
    print("\n" + "="*60)
    print("5. ANÁLISE POR ESTADO (Top 10)")
    print("="*60)
    
    state_analysis = df.groupby('estado').agg({
        TARGET: ['count', 'sum', 'mean']
    }).round(4)
    state_analysis.columns = ['total', 'com_concorrente', 'taxa']
    state_analysis['taxa_pct'] = (state_analysis['taxa'] * 100).round(2)
    state_analysis = state_analysis.sort_values('taxa', ascending=False)
    
    print("\nTop 10 estados com maior taxa de presença:")
    for i, (state, row) in enumerate(state_analysis.head(10).iterrows(), 1):
        print(f"  {i:2d}. {state}: {row['com_concorrente']:.0f}/{row['total']:.0f} ({row['taxa_pct']:.2f}%)")
    
    return state_analysis


def analyze_descriptive_stats(df):
    """Calcula estatísticas descritivas das variáveis numéricas principais."""
    print("\n" + "="*60)
    print("6. ESTATÍSTICAS DESCRITIVAS")
    print("="*60)
    
    main_vars = ['populacao', 'renda_media', 'anos_estudo', 'IDHM', 
                 'plano_saude_pop', 'num_favelas', 'gini_estual']
    
    stats = df[main_vars].describe().T
    stats['missing'] = df[main_vars].isnull().sum()
    
    print("\nVariáveis principais:")
    print(stats[['count', 'mean', 'std', 'min', 'max', 'missing']].round(2).to_string())
    
    return stats


def analyze_correlation_with_target(df):
    """Analisa correlação das variáveis com o target."""
    print("\n" + "="*60)
    print("7. CORRELAÇÃO COM A VARIÁVEL ALVO")
    print("="*60)
    
    # Selecionar apenas variáveis numéricas
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    exclude = ID_VARS + [TARGET] + DISTANCE_VARS + COMPETITOR_VARS
    numeric_cols = [c for c in numeric_cols if c not in exclude]
    
    correlations = df[numeric_cols + [TARGET]].corr()[TARGET].drop(TARGET)
    correlations = correlations.sort_values(key=abs, ascending=False)
    
    print("\nTop 15 variáveis mais correlacionadas:")
    for i, (var, corr) in enumerate(correlations.head(15).items(), 1):
        print(f"  {i:2d}. {var}: {corr:.4f}")
    
    # Gráfico Top 20
    fig, ax = plt.subplots(figsize=(10, 8))
    top_20 = correlations.head(20)
    colors = [COLORS['danger'] if c > 0 else COLORS['primary'] for c in top_20]
    
    bars = ax.barh(range(len(top_20)), top_20.values, color=colors, edgecolor='black')
    ax.set_yticks(range(len(top_20)))
    ax.set_yticklabels(top_20.index)
    ax.set_xlabel('Correlação com Target')
    ax.set_title('Top 20 Variáveis Mais Correlacionadas com a Presença do Concorrente', 
                 fontsize=13, fontweight='bold')
    ax.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
    ax.invert_yaxis()
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / '02_correlation_with_target.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n✓ Gráfico salvo: 02_correlation_with_target.png")
    
    return correlations


def analyze_idhm_multicollinearity(df):
    """Verifica multicolinearidade entre componentes do IDHM."""
    print("\n" + "="*60)
    print("8. MULTICOLINEARIDADE - IDHM")
    print("="*60)
    
    idhm_cols = ['IDHM'] + IDHM_COMPONENTS
    idhm_cols = [c for c in idhm_cols if c in df.columns]
    
    corr_matrix = df[idhm_cols].corr()
    
    print("\nMatriz de correlação IDHM:")
    print(corr_matrix.round(3).to_string())
    
    print("\n⚠️ Recomendação: Remover componentes do IDHM (correlação > 0.8)")
    
    return corr_matrix


def main():
    """Função principal."""
    print("\n" + "="*60)
    print("ANÁLISE EXPLORATÓRIA DE DADOS")
    print("Modelo Preditivo de Expansão Concorrencial")
    print("="*60)
    
    # Criar diretórios se não existirem
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    
    # Executar análises
    df = load_data()
    missing = analyze_missing_values(df)
    target_counts = analyze_target(df)
    region_analysis = analyze_by_region(df)
    state_analysis = analyze_by_state(df)
    stats = analyze_descriptive_stats(df)
    correlations = analyze_correlation_with_target(df)
    idhm_corr = analyze_idhm_multicollinearity(df)
    
    print("\n" + "="*60)
    print("✓ ANÁLISE EXPLORATÓRIA CONCLUÍDA!")
    print("="*60)
    print(f"\nGráficos salvos em: {FIGURES_DIR}")
    
    return df


if __name__ == "__main__":
    df = main()
