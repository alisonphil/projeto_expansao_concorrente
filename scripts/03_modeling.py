"""
03 - Modelagem

Este script realiza o treinamento e avaliação dos modelos:
- Preparação das features
- Treinamento de Regressão Logística (class weights)
- Treinamento de Gradient Boosting (SMOTE)
- Avaliação e comparação dos modelos
- Geração de visualizações
- Salvamento dos modelos

Uso:
    python scripts/03_modeling.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import sys
from pathlib import Path

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve
)
from imblearn.over_sampling import SMOTE

# Adicionar src ao path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))
from config import *

# Configurações de visualização
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 11


def load_processed_data():
    """Carrega os dados processados."""
    print("="*60)
    print("1. CARREGAMENTO DOS DADOS PROCESSADOS")
    print("="*60)
    
    df = pd.read_parquet(PROCESSED_DATA_FILE)
    print(f"✓ Dados carregados: {df.shape[0]} linhas x {df.shape[1]} colunas")
    
    return df


def prepare_features(df):
    """Prepara as features para modelagem."""
    print("\n" + "="*60)
    print("2. PREPARAÇÃO DAS FEATURES")
    print("="*60)
    
    # Colunas a excluir
    exclude_cols = ID_VARS + [TARGET] + DISTANCE_VARS + COMPETITOR_VARS + ['regiao']
    
    # Selecionar features numéricas
    feature_cols = [c for c in df.columns 
                   if c not in exclude_cols 
                   and df[c].dtype in ['int64', 'float64']]
    
    print(f"✓ Features selecionadas: {len(feature_cols)}")
    
    # Separar X e y
    X = df[feature_cols]
    y = df[TARGET]
    
    print(f"✓ X shape: {X.shape}")
    print(f"✓ y distribution: {y.value_counts().to_dict()}")
    
    return X, y, feature_cols


def split_data(X, y):
    """Divide os dados em treino e teste."""
    print("\n" + "="*60)
    print("3. DIVISÃO DOS DADOS")
    print("="*60)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=TEST_SIZE, 
        random_state=RANDOM_STATE,
        stratify=y
    )
    
    print(f"✓ Treino: {X_train.shape[0]} amostras")
    print(f"✓ Teste: {X_test.shape[0]} amostras")
    print(f"✓ Proporção target (treino): {y_train.mean():.4f}")
    print(f"✓ Proporção target (teste): {y_test.mean():.4f}")
    
    return X_train, X_test, y_train, y_test


def train_logistic_regression(X_train, X_test, y_train, y_test, feature_cols):
    """Treina modelo de Regressão Logística com class weights."""
    print("\n" + "="*60)
    print("4. REGRESSÃO LOGÍSTICA (Class Weights)")
    print("="*60)
    
    # Normalizar features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Treinar modelo
    model = LogisticRegression(
        class_weight='balanced',
        max_iter=1000,
        random_state=RANDOM_STATE,
        solver='lbfgs'
    )
    model.fit(X_train_scaled, y_train)
    
    # Predições
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]
    
    # Métricas
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_prob)
    }
    
    print("\nMétricas:")
    for name, value in metrics.items():
        print(f"  - {name}: {value:.4f}")
    
    # Cross-validation
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=CV_FOLDS, scoring='roc_auc')
    print(f"\nCross-validation ROC-AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
    
    # Calcular odds ratios
    odds_ratios = pd.DataFrame({
        'feature': feature_cols,
        'coefficient': model.coef_[0],
        'odds_ratio': np.exp(model.coef_[0])
    }).sort_values('odds_ratio', ascending=False)
    
    return model, scaler, metrics, y_pred, y_prob, odds_ratios


def train_gradient_boosting(X_train, X_test, y_train, y_test, feature_cols):
    """Treina modelo Gradient Boosting com SMOTE."""
    print("\n" + "="*60)
    print("5. GRADIENT BOOSTING (SMOTE)")
    print("="*60)
    
    # Aplicar SMOTE
    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
    print(f"✓ SMOTE aplicado: {X_train.shape[0]} → {X_train_resampled.shape[0]} amostras")
    
    # Treinar modelo
    model = GradientBoostingClassifier(**GB_PARAMS)
    model.fit(X_train_resampled, y_train_resampled)
    
    # Predições
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    # Métricas
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_prob)
    }
    
    print("\nMétricas:")
    for name, value in metrics.items():
        print(f"  - {name}: {value:.4f}")
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    return model, metrics, y_pred, y_prob, feature_importance


def plot_roc_curves(y_test, y_prob_lr, y_prob_gb):
    """Plota curvas ROC comparativas."""
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Regressão Logística
    fpr_lr, tpr_lr, _ = roc_curve(y_test, y_prob_lr)
    roc_auc_lr = roc_auc_score(y_test, y_prob_lr)
    ax.plot(fpr_lr, tpr_lr, color=COLORS['primary'], lw=2, 
            label=f'Regressão Logística (AUC = {roc_auc_lr:.4f})')
    
    # Gradient Boosting
    fpr_gb, tpr_gb, _ = roc_curve(y_test, y_prob_gb)
    roc_auc_gb = roc_auc_score(y_test, y_prob_gb)
    ax.plot(fpr_gb, tpr_gb, color=COLORS['secondary'], lw=2,
            label=f'Gradient Boosting (AUC = {roc_auc_gb:.4f})')
    
    # Linha de referência
    ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Aleatório')
    
    ax.set_xlabel('Taxa de Falsos Positivos')
    ax.set_ylabel('Taxa de Verdadeiros Positivos')
    ax.set_title('Curva ROC - Comparação dos Modelos', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / '03_roc_curve_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Gráfico salvo: 03_roc_curve_comparison.png")


def plot_confusion_matrices(y_test, y_pred_lr, y_pred_gb):
    """Plota matrizes de confusão."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    for ax, y_pred, title, color in zip(
        axes, [y_pred_lr, y_pred_gb],
        ['Regressão Logística', 'Gradient Boosting'],
        [COLORS['primary'], COLORS['secondary']]
    ):
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                   xticklabels=['Sem Conc.', 'Com Conc.'],
                   yticklabels=['Sem Conc.', 'Com Conc.'])
        ax.set_title(f'Matriz de Confusão - {title}', fontsize=12, fontweight='bold')
        ax.set_ylabel('Real')
        ax.set_xlabel('Predito')
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / '04_confusion_matrices.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Gráfico salvo: 04_confusion_matrices.png")


def plot_feature_importance(feature_importance, top_n=15):
    """Plota importância das features (Gradient Boosting)."""
    fig, ax = plt.subplots(figsize=(10, 8))
    
    top_features = feature_importance.head(top_n)
    colors = [COLORS['secondary']] * len(top_features)
    
    bars = ax.barh(range(len(top_features)), top_features['importance'].values,
                   color=colors, edgecolor='black')
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels(top_features['feature'].values)
    ax.set_xlabel('Importância')
    ax.set_title(f'Top {top_n} Features Mais Importantes (Gradient Boosting)', 
                 fontsize=13, fontweight='bold')
    ax.invert_yaxis()
    
    # Adicionar valores
    for i, (bar, val) in enumerate(zip(bars, top_features['importance'].values)):
        ax.text(val + 0.001, bar.get_y() + bar.get_height()/2, 
                f'{val:.3f}', va='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / '05_feature_importance.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Gráfico salvo: 05_feature_importance.png")


def plot_odds_ratios(odds_ratios, top_n=20):
    """Plota odds ratios (Regressão Logística)."""
    fig, ax = plt.subplots(figsize=(10, 10))
    
    # Top fatores de risco e proteção
    top_risk = odds_ratios.head(top_n // 2)
    top_protection = odds_ratios.tail(top_n // 2).iloc[::-1]
    combined = pd.concat([top_risk, top_protection])
    
    colors = [COLORS['danger'] if or_val > 1 else COLORS['success'] 
              for or_val in combined['odds_ratio']]
    
    bars = ax.barh(range(len(combined)), combined['odds_ratio'].values - 1,
                   color=colors, edgecolor='black', left=1)
    ax.set_yticks(range(len(combined)))
    ax.set_yticklabels(combined['feature'].values)
    ax.axvline(x=1, color='black', linestyle='-', linewidth=1.5)
    ax.set_xlabel('Odds Ratio')
    ax.set_title('Odds Ratios - Fatores de Risco e Proteção', fontsize=13, fontweight='bold')
    ax.invert_yaxis()
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / '06_odds_ratios.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Gráfico salvo: 06_odds_ratios.png")


def plot_metrics_comparison(metrics_lr, metrics_gb):
    """Plota comparação de métricas."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    metrics_names = list(metrics_lr.keys())
    x = np.arange(len(metrics_names))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, [metrics_lr[m] for m in metrics_names], 
                   width, label='Regressão Logística', color=COLORS['primary'])
    bars2 = ax.bar(x + width/2, [metrics_gb[m] for m in metrics_names],
                   width, label='Gradient Boosting', color=COLORS['secondary'])
    
    ax.set_ylabel('Valor')
    ax.set_title('Comparação de Métricas dos Modelos', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([m.upper() for m in metrics_names])
    ax.legend()
    ax.set_ylim(0, 1.1)
    
    # Adicionar valores
    for bar in bars1 + bars2:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{height:.3f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / '07_metrics_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Gráfico salvo: 07_metrics_comparison.png")


def save_models(model_lr, scaler, model_gb, feature_cols, metrics_lr, metrics_gb):
    """Salva os modelos treinados."""
    print("\n" + "="*60)
    print("7. SALVAMENTO DOS MODELOS")
    print("="*60)
    
    # Criar diretório
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Salvar modelos
    joblib.dump(model_lr, MODELS_DIR / 'logistic_regression.joblib')
    joblib.dump(scaler, MODELS_DIR / 'scaler.joblib')
    joblib.dump(model_gb, MODELS_DIR / 'gradient_boosting.joblib')
    
    # Salvar lista de features
    with open(MODELS_DIR / 'feature_cols.txt', 'w') as f:
        f.write('\n'.join(feature_cols))
    
    print(f"✓ Modelos salvos em: {MODELS_DIR}")
    
    # Salvar comparação de métricas
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    comparison = pd.DataFrame({
        'Métrica': list(metrics_lr.keys()),
        'Regressão Logística': list(metrics_lr.values()),
        'Gradient Boosting': list(metrics_gb.values())
    })
    comparison.to_csv(REPORTS_DIR / 'model_comparison.csv', index=False)
    print(f"✓ Relatório salvo em: {REPORTS_DIR / 'model_comparison.csv'}")


def main():
    """Função principal."""
    print("\n" + "="*60)
    print("MODELAGEM")
    print("Modelo Preditivo de Expansão Concorrencial")
    print("="*60)
    
    # Criar diretórios
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    
    # Pipeline de modelagem
    df = load_processed_data()
    X, y, feature_cols = prepare_features(df)
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    # Treinar modelos
    model_lr, scaler, metrics_lr, y_pred_lr, y_prob_lr, odds_ratios = \
        train_logistic_regression(X_train, X_test, y_train, y_test, feature_cols)
    
    model_gb, metrics_gb, y_pred_gb, y_prob_gb, feature_importance = \
        train_gradient_boosting(X_train, X_test, y_train, y_test, feature_cols)
    
    # Visualizações
    print("\n" + "="*60)
    print("6. GERAÇÃO DE VISUALIZAÇÕES")
    print("="*60)
    
    plot_roc_curves(y_test, y_prob_lr, y_prob_gb)
    plot_confusion_matrices(y_test, y_pred_lr, y_pred_gb)
    plot_feature_importance(feature_importance)
    plot_odds_ratios(odds_ratios)
    plot_metrics_comparison(metrics_lr, metrics_gb)
    
    # Salvar modelos
    save_models(model_lr, scaler, model_gb, feature_cols, metrics_lr, metrics_gb)
    
    print("\n" + "="*60)
    print("✓ MODELAGEM CONCLUÍDA!")
    print("="*60)
    
    # Resumo final
    print("\n📊 RESUMO DOS RESULTADOS:")
    print(f"\n  Regressão Logística:")
    print(f"    - ROC-AUC: {metrics_lr['roc_auc']:.4f}")
    print(f"    - Recall: {metrics_lr['recall']:.4f}")
    print(f"    - F1-Score: {metrics_lr['f1']:.4f}")
    
    print(f"\n  Gradient Boosting:")
    print(f"    - ROC-AUC: {metrics_gb['roc_auc']:.4f}")
    print(f"    - Recall: {metrics_gb['recall']:.4f}")
    print(f"    - F1-Score: {metrics_gb['f1']:.4f}")
    
    return model_lr, model_gb, feature_importance, odds_ratios


if __name__ == "__main__":
    model_lr, model_gb, feature_importance, odds_ratios = main()
