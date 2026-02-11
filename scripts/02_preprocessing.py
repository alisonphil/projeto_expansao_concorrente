"""
02 - Pré-processamento de Dados

Este script realiza o pré-processamento dos dados:
- Imputação de valores ausentes (IDHM por média estadual)
- Remoção de componentes do IDHM (multicolinearidade)
- Agregação de variáveis de infraestrutura CNES
- Criação de variáveis per capita
- Salvamento dos dados processados

Uso:
    python scripts/02_preprocessing.py
"""

import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Adicionar src ao path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))
from config import *


def load_raw_data():
    """Carrega os dados brutos."""
    print("="*60)
    print("1. CARREGAMENTO DOS DADOS")
    print("="*60)
    
    df = pd.read_excel(RAW_DATA_FILE)
    print(f"✓ Dados carregados: {df.shape[0]} linhas x {df.shape[1]} colunas")
    
    return df


def impute_idhm_by_state(df):
    """Imputa valores ausentes do IDHM usando média estadual."""
    print("\n" + "="*60)
    print("2. IMPUTAÇÃO DE VALORES AUSENTES (IDHM)")
    print("="*60)
    
    idhm_cols = ['IDHM'] + IDHM_COMPONENTS
    idhm_cols = [c for c in idhm_cols if c in df.columns]
    
    missing_before = df[idhm_cols].isnull().sum().sum()
    
    for col in idhm_cols:
        missing_count = df[col].isnull().sum()
        if missing_count > 0:
            # Calcular média por estado
            state_means = df.groupby('estado')[col].mean()
            
            # Imputar
            for idx in df[df[col].isnull()].index:
                estado = df.loc[idx, 'estado']
                df.loc[idx, col] = state_means.get(estado, df[col].mean())
            
            print(f"  ✓ {col}: {missing_count} valores imputados pela média estadual")
    
    missing_after = df[idhm_cols].isnull().sum().sum()
    print(f"\n  Total: {missing_before} → {missing_after} valores ausentes")
    
    return df


def remove_idhm_components(df):
    """Remove componentes do IDHM por multicolinearidade."""
    print("\n" + "="*60)
    print("3. REMOÇÃO DE COMPONENTES IDHM (MULTICOLINEARIDADE)")
    print("="*60)
    
    cols_to_remove = [c for c in IDHM_COMPONENTS if c in df.columns]
    
    if cols_to_remove:
        df = df.drop(columns=cols_to_remove)
        print(f"  ✓ Removidas {len(cols_to_remove)} colunas: {', '.join(cols_to_remove)}")
        print(f"  ✓ Mantida apenas: IDHM (índice geral)")
    else:
        print("  ⚠️ Colunas já removidas ou não encontradas")
    
    return df


def aggregate_infrastructure(df):
    """Agrega variáveis de infraestrutura CNES em categorias."""
    print("\n" + "="*60)
    print("4. AGREGAÇÃO DE INFRAESTRUTURA CNES")
    print("="*60)
    
    # Identificar colunas CNES disponíveis
    available_cols = df.columns.tolist()
    aggregated_count = 0
    original_cols_to_remove = []
    
    for new_col, source_cols in INFRAESTRUTURA_MAPPING.items():
        # Filtrar apenas colunas que existem
        existing_cols = [c for c in source_cols if c in available_cols]
        
        if existing_cols:
            df[new_col] = df[existing_cols].sum(axis=1)
            original_cols_to_remove.extend(existing_cols)
            aggregated_count += 1
            print(f"  ✓ {new_col}: {len(existing_cols)} variáveis agregadas")
    
    # Remover colunas originais
    original_cols_to_remove = list(set(original_cols_to_remove))
    df = df.drop(columns=[c for c in original_cols_to_remove if c in df.columns], errors='ignore')
    
    print(f"\n  Total: {len(original_cols_to_remove)} colunas originais → {aggregated_count} categorias agregadas")
    
    return df


def create_per_capita_features(df):
    """Cria variáveis per capita para infraestrutura."""
    print("\n" + "="*60)
    print("5. CRIAÇÃO DE VARIÁVEIS PER CAPITA")
    print("="*60)
    
    infra_cols = [col for col in INFRAESTRUTURA_MAPPING.keys() if col in df.columns]
    
    for col in infra_cols:
        new_col = f"{col}_pc"
        df[new_col] = (df[col] / df['populacao'] * 10000).fillna(0)
    
    print(f"  ✓ Criadas {len(infra_cols)} variáveis per capita (por 10.000 habitantes)")
    
    return df


def create_region_dummies(df):
    """Cria dummies para região."""
    print("\n" + "="*60)
    print("6. CRIAÇÃO DE DUMMIES REGIONAIS")
    print("="*60)
    
    dummies = pd.get_dummies(df['regiao'], prefix='regiao', drop_first=True)
    df = pd.concat([df, dummies], axis=1)
    
    print(f"  ✓ Criadas {len(dummies.columns)} variáveis dummy: {', '.join(dummies.columns)}")
    
    return df


def save_processed_data(df):
    """Salva os dados processados."""
    print("\n" + "="*60)
    print("7. SALVAMENTO DOS DADOS")
    print("="*60)
    
    # Criar diretório se não existir
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    # Salvar em parquet
    df.to_parquet(PROCESSED_DATA_FILE, index=False)
    print(f"  ✓ Dados salvos: {PROCESSED_DATA_FILE}")
    print(f"  ✓ Dimensões finais: {df.shape[0]} linhas x {df.shape[1]} colunas")
    
    return df


def main():
    """Função principal."""
    print("\n" + "="*60)
    print("PRÉ-PROCESSAMENTO DE DADOS")
    print("Modelo Preditivo de Expansão Concorrencial")
    print("="*60)
    
    # Pipeline de pré-processamento
    df = load_raw_data()
    df = impute_idhm_by_state(df)
    df = remove_idhm_components(df)
    df = aggregate_infrastructure(df)
    df = create_per_capita_features(df)
    df = create_region_dummies(df)
    df = save_processed_data(df)
    
    print("\n" + "="*60)
    print("✓ PRÉ-PROCESSAMENTO CONCLUÍDO!")
    print("="*60)
    
    # Listar colunas finais
    print(f"\nColunas finais ({len(df.columns)}):")
    for i, col in enumerate(df.columns, 1):
        print(f"  {i:2d}. {col}")
    
    return df


if __name__ == "__main__":
    df = main()
