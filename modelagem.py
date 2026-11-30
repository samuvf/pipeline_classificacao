"""
Pré-processamento, Modelagem e Avaliação — Trabalho Final (Base 21)
Single Elder Home Monitoring: Gas and Position

Algoritmos avaliados (4 algoritmos x 2 configurações = 8 experimentos):
  Vistos em sala:
    1. KNN (K-Nearest Neighbors) — com RobustScaler em Pipeline
    2. Árvore de Decisão (DecisionTreeClassifier) — sem escalonamento
  Não vistos em sala:
    3. Random Forest (RandomForestClassifier) — Bagging + subamostragem de atributos
    4. Gradient Boosting (HistGradientBoostingClassifier) — Boosting sequencial

Validação sem vazamento temporal (data leakage):
  - Apenas eventos de detecção de movimento (estado == 1.0)
  - Alinhamento temporal estritamente causal (direction='backward', até -60s)
  - Engenharia de atributos estritamente causal (janelas passadas de 5 min e 15 min + hora cíclica)
  - StratifiedGroupKFold (5 folds) agrupando por dia local (nenhum dia se repete entre treino e teste)
"""

from pathlib import Path
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.tree import DecisionTreeClassifier


ROOMS = ['Living room', 'Hallway', 'Bathroom', 'Bedroom', 'Kitchen']
SENSOR_COLS = [
    'temperature',
    'humidity',
    'CO2CosIRValue',
    'CO2MG811Value',
    'MOX1',
    'MOX2',
    'MOX3',
    'MOX4',
    'COValue',
]
RANDOM_STATE = 42


def load_and_prepare_dataset(data_dir: Path, tolerance_sec: int = 60):
  """
  Carrega database_gas.csv e database_pos.csv, executa limpeza, cria atributos
  causais (sem olhar o futuro) e realiza pareamento temporal causal (backward).
  """
  gas = pd.read_csv(data_dir / 'database_gas.csv')
  pos = pd.read_csv(data_dir / 'database_pos.csv')

  # 1. Padronização temporal para UTC (ns) e ordenação cronológica
  gas['ts_utc'] = (
      pd.to_datetime(gas['timestamp'], format='ISO8601', utc=True)
      .dt.as_unit('ns')
  )
  pos['ts_utc'] = (
      pd.to_datetime(pos['datetime'], format='ISO8601', utc=True)
      .dt.as_unit('ns')
  )
  gas = gas.sort_values('ts_utc').reset_index(drop=True)
  pos = pos.sort_values('ts_utc').reset_index(drop=True)

  # 2. Limpeza de database_pos.csv: manter apenas linhas com exatamente 1 cômodo preenchido
  pos_valid = pos[pos[ROOMS].notna().sum(axis=1) == 1].copy()
  pos_valid['room'] = pos_valid[ROOMS].notna().idxmax(axis=1)
  pos_valid['event_val'] = pos_valid[ROOMS].bfill(axis=1).iloc[:, 0]

  # 3. Filtrar apenas eventos efetivos de detecção de movimento (estado == 1.0)
  pos_on = pos_valid[pos_valid['event_val'] == 1.0][['ts_utc', 'room']].copy()
  pos_on = pos_on.sort_values('ts_utc').reset_index(drop=True)

  # 4. Engenharia de atributos estritamente causal sobre a série contínua de gases
  # Em pandas, rolling('5min') e rolling('15min') sobre índice temporal consideram
  # exclusivamente observações no intervalo [t - janela, t] (passado e presente).
  gas_indexed = gas.set_index('ts_utc')
  roll_5m = gas_indexed[SENSOR_COLS].rolling('5min', min_periods=1).mean()
  roll_15m = gas_indexed[SENSOR_COLS].rolling('15min', min_periods=1).mean()

  gas_feat = gas[['ts_utc'] + SENSOR_COLS].copy()
  for col in SENSOR_COLS:
    gas_feat[f'{col}_delta_5m'] = (
        gas_indexed[col].values - roll_5m[col].values
    )
    gas_feat[f'{col}_delta_15m'] = (
        gas_indexed[col].values - roll_15m[col].values
    )

  # 5. Alinhamento temporal causal (direction='backward', até tolerance_sec atrás)
  merged = pd.merge_asof(
      pos_on,
      gas_feat,
      on='ts_utc',
      direction='backward',
      tolerance=pd.Timedelta(seconds=tolerance_sec),
  )
  dataset = merged.dropna(subset=['temperature']).reset_index(drop=True)

  # 6. Atributos de rotina temporal no fuso local da residência (+01:00, CET)
  ts_local = dataset['ts_utc'] + pd.Timedelta(hours=1)
  hora_decimal = ts_local.dt.hour + ts_local.dt.minute / 60.0
  dataset['hora_sin'] = np.sin(2 * np.pi * hora_decimal / 24.0)
  dataset['hora_cos'] = np.cos(2 * np.pi * hora_decimal / 24.0)
  dataset['fim_de_semana'] = (ts_local.dt.dayofweek >= 5).astype(int)

  # Grupo para validação cruzada sem vazamento temporal: dia civil local
  dataset['date_local'] = ts_local.dt.date.astype(str)

  feature_cols = (
      SENSOR_COLS
      + [f'{c}_delta_5m' for c in SENSOR_COLS]
      + [f'{c}_delta_15m' for c in SENSOR_COLS]
      + ['hora_sin', 'hora_cos', 'fim_de_semana']
  )

  return dataset, feature_cols


def build_experiments():
  """
  Define os 4 algoritmos (2 vistos em sala + 2 não vistos) com 2 configurações cada.
  Todo pré-processamento sensível à escala está encapsulado em Pipeline para ser
  ajustado exclusivamente no conjunto de treino de cada fold.
  """
  return [
      # 1. KNN (Visto em sala) — exige escalonamento robusto
      {
          'algoritmo': 'KNN',
          'categoria': 'Visto em sala',
          'config': 'Config 1 (k=7, uniform, euclidean)',
          'modelo': Pipeline([
              ('scaler', RobustScaler()),
              (
                  'clf',
                  KNeighborsClassifier(
                      n_neighbors=7,
                      weights='uniform',
                      metric='euclidean',
                      n_jobs=-1,
                  ),
              ),
          ]),
      },
      {
          'algoritmo': 'KNN',
          'categoria': 'Visto em sala',
          'config': 'Config 2 (k=31, distance, manhattan)',
          'modelo': Pipeline([
              ('scaler', RobustScaler()),
              (
                  'clf',
                  KNeighborsClassifier(
                      n_neighbors=31,
                      weights='distance',
                      metric='manhattan',
                      n_jobs=-1,
                  ),
              ),
          ]),
      },
      # 2. Árvore de Decisão (Visto em sala) — invariante à escala
      {
          'algoritmo': 'Árvore de Decisão',
          'categoria': 'Visto em sala',
          'config': 'Config 1 (gini, depth=7, leaf=20)',
          'modelo': DecisionTreeClassifier(
              criterion='gini',
              max_depth=7,
              min_samples_leaf=20,
              class_weight='balanced',
              random_state=RANDOM_STATE,
          ),
      },
      {
          'algoritmo': 'Árvore de Decisão',
          'categoria': 'Visto em sala',
          'config': 'Config 2 (entropy, depth=15, leaf=5)',
          'modelo': DecisionTreeClassifier(
              criterion='entropy',
              max_depth=15,
              min_samples_leaf=5,
              class_weight='balanced',
              random_state=RANDOM_STATE,
          ),
      },
      # 3. Random Forest (Não visto em sala) — Bagging + subamostragem de atributos
      {
          'algoritmo': 'Random Forest',
          'categoria': 'Não visto em sala',
          'config': 'Config 1 (150 árv., depth=10, leaf=10)',
          'modelo': RandomForestClassifier(
              n_estimators=150,
              max_depth=10,
              max_features='sqrt',
              min_samples_leaf=10,
              class_weight='balanced',
              random_state=RANDOM_STATE,
              n_jobs=-1,
          ),
      },
      {
          'algoritmo': 'Random Forest',
          'categoria': 'Não visto em sala',
          'config': 'Config 2 (300 árv., depth=20, leaf=3)',
          'modelo': RandomForestClassifier(
              n_estimators=300,
              max_depth=20,
              max_features='sqrt',
              min_samples_leaf=3,
              class_weight='balanced',
              random_state=RANDOM_STATE,
              n_jobs=-1,
          ),
      },
      # 4. Gradient Boosting (Não visto em sala) — Boosting sequencial
      {
          'algoritmo': 'Gradient Boosting',
          'categoria': 'Não visto em sala',
          'config': 'Config 1 (150 iter., lr=0.10, depth=4)',
          'modelo': HistGradientBoostingClassifier(
              max_iter=150,
              learning_rate=0.10,
              max_depth=4,
              min_samples_leaf=30,
              l2_regularization=1.0,
              class_weight='balanced',
              random_state=RANDOM_STATE,
          ),
      },
      {
          'algoritmo': 'Gradient Boosting',
          'categoria': 'Não visto em sala',
          'config': 'Config 2 (300 iter., lr=0.05, depth=6)',
          'modelo': HistGradientBoostingClassifier(
              max_iter=300,
              learning_rate=0.05,
              max_depth=6,
              min_samples_leaf=20,
              l2_regularization=5.0,
              class_weight='balanced',
              random_state=RANDOM_STATE,
          ),
      },
  ]


def evaluate_experiments(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    experiments: list[dict],
    n_splits: int = 5,
):
  """
  Avalia todos os experimentos exatamente nos mesmos folds (StratifiedGroupKFold por dia).
  Retorna tabela de métricas e predições out-of-fold (OOF) para matrizes de confusão.
  """
  cv = StratifiedGroupKFold(n_splits=n_splits)
  folds = list(cv.split(X, y, groups))

  print('\nResumo dos folds (StratifiedGroupKFold agrupado por dia local):')
  for fold_idx, (tr_idx, te_idx) in enumerate(folds, start=1):
    n_days_tr = groups.iloc[tr_idx].nunique()
    n_days_te = groups.iloc[te_idx].nunique()
    print(
        f'  Fold {fold_idx}: treino={len(tr_idx):5d} ({n_days_tr:2d} dias) | '
        f'teste={len(te_idx):4d} ({n_days_te:2d} dias)'
    )

  rows = []
  oof_preds = {}

  print('\nExecutando experimentos...')
  for exp in experiments:
    t0 = time.perf_counter()
    fold_macro_f1 = []
    fold_bal_acc = []
    fold_acc = []
    fold_weighted_f1 = []
    y_pred_oof = np.empty(len(y), dtype=object)

    for tr_idx, te_idx in folds:
      X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
      y_tr, y_te = y.iloc[tr_idx], y.iloc[te_idx]

      model = exp['modelo']
      model.fit(X_tr, y_tr)
      preds = model.predict(X_te)
      y_pred_oof[te_idx] = preds

      fold_macro_f1.append(f1_score(y_te, preds, average='macro', zero_division=0))
      fold_bal_acc.append(balanced_accuracy_score(y_te, preds))
      fold_acc.append(accuracy_score(y_te, preds))
      fold_weighted_f1.append(
          f1_score(y_te, preds, average='weighted', zero_division=0)
      )

    elapsed = time.perf_counter() - t0
    key = f"{exp['algoritmo']} | {exp['config']}"
    oof_preds[key] = y_pred_oof

    row = {
        'Algoritmo': exp['algoritmo'],
        'Categoria': exp['categoria'],
        'Configuração': exp['config'],
        'Macro-F1 (média)': np.mean(fold_macro_f1),
        'Macro-F1 (dp)': np.std(fold_macro_f1),
        'Balanced Acc (média)': np.mean(fold_bal_acc),
        'Balanced Acc (dp)': np.std(fold_bal_acc),
        'Acurácia (média)': np.mean(fold_acc),
        'Acurácia (dp)': np.std(fold_acc),
        'Weighted-F1 (média)': np.mean(fold_weighted_f1),
        'Tempo (s)': elapsed,
    }
    rows.append(row)
    print(
        f"  {exp['algoritmo']:18s} | {exp['config']:38s} -> "
        f"Macro-F1={row['Macro-F1 (média)']:.4f} ± {row['Macro-F1 (dp)']:.4f} | "
        f"BalAcc={row['Balanced Acc (média)']:.4f} | "
        f"Acc={row['Acurácia (média)']:.4f} ({elapsed:.1f}s)"
    )

  results_df = pd.DataFrame(rows)
  return results_df, oof_preds, folds


def run_ablation_diagnostics(X: pd.DataFrame, y: pd.Series, folds):
  """
  Testes diagnósticos rápidos para embasar a discussão da Seção 4:
    1) Impacto do RobustScaler no KNN (sem escalonamento vs. com escalonamento)
    2) Impacto da engenharia de atributos (apenas 9 sensores brutos vs. 30 atributos)
  """
  print('\n' + '=' * 70)
  print('DIAGNÓSTICOS COMPLEMENTARES PARA A DISCUSSÃO')
  print('=' * 70)

  # Diagnóstico 1: KNN sem escalonamento vs. com RobustScaler (Config 2)
  knn_raw_scores = []
  for tr_idx, te_idx in folds:
    clf = KNeighborsClassifier(
        n_neighbors=31, weights='distance', metric='manhattan', n_jobs=-1
    )
    clf.fit(X.iloc[tr_idx], y.iloc[tr_idx])
    preds = clf.predict(X.iloc[te_idx])
    knn_raw_scores.append(f1_score(y.iloc[te_idx], preds, average='macro'))
  print(
      '1) KNN (k=31, manhattan) SEM RobustScaler -> '
      f'Macro-F1 = {np.mean(knn_raw_scores):.4f} ± {np.std(knn_raw_scores):.4f}'
  )

  # Diagnóstico 2: Random Forest (Config 1) apenas com os 9 sensores brutos
  rf_raw_scores = []
  rf_raw_bal = []
  for tr_idx, te_idx in folds:
    clf = RandomForestClassifier(
        n_estimators=150,
        max_depth=10,
        max_features='sqrt',
        min_samples_leaf=10,
        class_weight='balanced',
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    clf.fit(X.iloc[tr_idx][SENSOR_COLS], y.iloc[tr_idx])
    preds = clf.predict(X.iloc[te_idx][SENSOR_COLS])
    rf_raw_scores.append(f1_score(y.iloc[te_idx], preds, average='macro'))
    rf_raw_bal.append(balanced_accuracy_score(y.iloc[te_idx], preds))
  print(
      '2) Random Forest (Config 1) apenas com 9 sensores brutos -> '
      f'Macro-F1 = {np.mean(rf_raw_scores):.4f} ± {np.std(rf_raw_scores):.4f} | '
      f'BalAcc = {np.mean(rf_raw_bal):.4f}'
  )

  # Diagnóstico 3: Random Forest (Config 1) SEM class_weight='balanced' (efeito do desbalanceamento)
  rf_unbal_f1 = []
  rf_unbal_bal = []
  rf_unbal_acc = []
  for tr_idx, te_idx in folds:
    clf = RandomForestClassifier(
        n_estimators=150,
        max_depth=10,
        max_features='sqrt',
        min_samples_leaf=10,
        class_weight=None,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    clf.fit(X.iloc[tr_idx], y.iloc[tr_idx])
    preds = clf.predict(X.iloc[te_idx])
    rf_unbal_f1.append(f1_score(y.iloc[te_idx], preds, average='macro'))
    rf_unbal_bal.append(balanced_accuracy_score(y.iloc[te_idx], preds))
    rf_unbal_acc.append(accuracy_score(y.iloc[te_idx], preds))
  print(
      '3) Random Forest (Config 1) SEM class_weight (desbalanceado) -> '
      f'Macro-F1 = {np.mean(rf_unbal_f1):.4f} | '
      f'BalAcc = {np.mean(rf_unbal_bal):.4f} | '
      f'Acc = {np.mean(rf_unbal_acc):.4f}'
  )


def plot_results(
    results_df: pd.DataFrame,
    y: pd.Series,
    oof_preds: dict,
    X: pd.DataFrame,
    feature_cols: list[str],
    output_dir: Path,
) -> None:
  """Salva gráfico comparativo, 4 matrizes de confusão (melhor config por algoritmo) e importância de atributos."""
  output_dir.mkdir(parents=True, exist_ok=True)
  plt.style.use('seaborn-v0_8-whitegrid')

  # 1) Gráfico comparativo das 8 configurações
  fig, ax = plt.subplots(figsize=(12, 5.5))
  labels = [
      f"{r['Algoritmo']}\n{r['Configuração']}" for _, r in results_df.iterrows()
  ]
  x = np.arange(len(labels))
  w = 0.26

  b1 = ax.bar(
      x - w,
      results_df['Macro-F1 (média)'],
      w,
      yerr=results_df['Macro-F1 (dp)'],
      capsize=3,
      label='Macro-F1',
      color='#4C72B0',
  )
  b2 = ax.bar(
      x,
      results_df['Balanced Acc (média)'],
      w,
      yerr=results_df['Balanced Acc (dp)'],
      capsize=3,
      label='Balanced Accuracy',
      color='#55A868',
  )
  b3 = ax.bar(
      x + w,
      results_df['Acurácia (média)'],
      w,
      yerr=results_df['Acurácia (dp)'],
      capsize=3,
      label='Acurácia Global',
      color='#DD8452',
  )
  ax.set_xticks(x)
  ax.set_xticklabels(labels, rotation=22, ha='right', fontsize=8.5)
  ax.set_ylabel('Pontuação (média ± dp em 5 folds)')
  ax.set_ylim(
      0,
      max(
          (results_df['Acurácia (média)'] + results_df['Acurácia (dp)']).max(),
          (
              results_df['Balanced Acc (média)']
              + results_df['Balanced Acc (dp)']
          ).max(),
      )
      + 0.12,
  )
  ax.set_title(
      'Comparação de Desempenho — 4 Algoritmos × 2 Configurações (StratifiedGroupKFold por dia)',
      fontsize=11.5,
      fontweight='bold',
  )
  ax.legend(loc='upper right')

  bar_groups = [
      (b1, results_df['Macro-F1 (dp)'].values),
      (b2, results_df['Balanced Acc (dp)'].values),
      (b3, results_df['Acurácia (dp)'].values),
  ]
  for bars, errs in bar_groups:
    for bar, err in zip(bars, errs):
      h = bar.get_height()
      ax.annotate(
          f'{h:.3f}',
          xy=(bar.get_x() + bar.get_width() / 2, h + err),
          xytext=(0, 4),
          textcoords='offset points',
          ha='center',
          va='bottom',
          fontsize=7.2,
          rotation=90,
      )

  plt.tight_layout()
  plt.savefig(output_dir / '01_comparacao_modelos.png', dpi=150, bbox_inches='tight')
  plt.close()

  # 2) Painel 2x2 com a Matriz de Confusão da melhor configuração de cada algoritmo (OOF)
  best_per_algo = (
      results_df.sort_values('Macro-F1 (média)', ascending=False)
      .groupby('Algoritmo', sort=False)
      .first()
      .reset_index()
  )
  algo_order = ['KNN', 'Árvore de Decisão', 'Random Forest', 'Gradient Boosting']
  best_per_algo['order'] = best_per_algo['Algoritmo'].map(
      {a: i for i, a in enumerate(algo_order)}
  )
  best_per_algo = best_per_algo.sort_values('order').reset_index(drop=True)

  fig, axes = plt.subplots(2, 2, figsize=(13.5, 11))
  axes = axes.flatten()

  for idx, row in best_per_algo.iterrows():
    key = f"{row['Algoritmo']} | {row['Configuração']}"
    y_pred = oof_preds[key]
    cm = confusion_matrix(y, y_pred, labels=ROOMS)
    cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0

    ax = axes[idx]
    im = ax.imshow(cm_pct, cmap='Blues', vmin=0, vmax=65)
    ax.set_xticks(np.arange(len(ROOMS)))
    ax.set_yticks(np.arange(len(ROOMS)))
    ax.set_xticklabels(ROOMS, rotation=25, ha='right', fontsize=9)
    ax.set_yticklabels(ROOMS, fontsize=9)
    ax.set_xlabel('Classe Predita', fontsize=9.5)
    ax.set_ylabel('Classe Real', fontsize=9.5)
    ax.set_title(
        f"{row['Algoritmo']} — {row['Configuração']}\n"
        f"Macro-F1={row['Macro-F1 (média)']:.3f} | BalAcc={row['Balanced Acc (média)']:.3f} | Acc={row['Acurácia (média)']:.3f}",
        fontsize=10,
        fontweight='bold',
    )

    for i in range(len(ROOMS)):
      for j in range(len(ROOMS)):
        txt_color = 'white' if cm_pct[i, j] >= 35 else 'black'
        ax.text(
            j,
            i,
            f'{cm[i, j]}\n({cm_pct[i, j]:.1f}%)',
            ha='center',
            va='center',
            color=txt_color,
            fontsize=8,
        )

  plt.suptitle(
      'Matrizes de Confusão Out-of-Fold (contagem e % por classe real — melhor configuração por algoritmo)',
      fontsize=12.5,
      fontweight='bold',
      y=1.01,
  )
  plt.tight_layout()
  plt.savefig(output_dir / '02_matrizes_confusao.png', dpi=150, bbox_inches='tight')
  plt.close()

  # 3) Importância de atributos (Random Forest ajustado na base completa para interpretação global)
  rf_interp = RandomForestClassifier(
      n_estimators=200,
      max_depth=12,
      max_features='sqrt',
      min_samples_leaf=5,
      class_weight='balanced',
      random_state=RANDOM_STATE,
      n_jobs=-1,
  )
  rf_interp.fit(X, y)
  imp = pd.Series(rf_interp.feature_importances_, index=feature_cols).sort_values(
      ascending=True
  )
  top15 = imp.tail(15)

  fig, ax = plt.subplots(figsize=(9.5, 5.8))
  bars = ax.barh(top15.index, top15.values * 100, color='#4C72B0')
  ax.set_xlabel('Importância Relativa — Redução Média de Impureza (%)')
  ax.set_title(
      'Top 15 Atributos Mais Importantes (Random Forest)',
      fontsize=11.5,
      fontweight='bold',
  )
  ax.set_xlim(0, top15.max() * 118)
  for bar in bars:
    w_val = bar.get_width()
    ax.annotate(
        f'{w_val:.2f}%',
        xy=(w_val, bar.get_y() + bar.get_height() / 2),
        xytext=(3, 0),
        textcoords='offset points',
        va='center',
        fontsize=8.5,
    )

  plt.tight_layout()
  plt.savefig(output_dir / '03_importancia_atributos.png', dpi=150, bbox_inches='tight')
  plt.close()

  # Imprime relatório detalhado por classe para a melhor configuração geral
  best_overall = results_df.sort_values('Macro-F1 (média)', ascending=False).iloc[0]
  best_key = f"{best_overall['Algoritmo']} | {best_overall['Configuração']}"
  print('\n' + '=' * 70)
  print(f'RELATÓRIO POR CLASSE — MELHOR MODELO ({best_key})')
  print('=' * 70)
  print(
      classification_report(
          y, oof_preds[best_key], labels=ROOMS, digits=4, zero_division=0
      )
  )

  print('\nTop 10 atributos mais importantes (Random Forest):')
  for feat, val in imp.tail(10)[::-1].items():
    print(f'  - {feat:24s}: {val * 100:5.2f}%')


def main():
  base_dir = Path(__file__).resolve().parent
  data_dir = base_dir / 'dados'
  output_dir = base_dir / 'modelagem_outputs'

  print('=' * 70)
  print('PREPARAÇÃO DA BASE CAUSAL (EVENTOS 1.0 + BACKWARD <= 60s)')
  print('=' * 70)
  dataset, feature_cols = load_and_prepare_dataset(data_dir, tolerance_sec=60)
  X = dataset[feature_cols]
  y = dataset['room']
  groups = dataset['date_local']

  print(f'Instâncias finais: {len(dataset):,} | Atributos preditores: {len(feature_cols)}')
  print(f'Dias locais distintos (grupos): {groups.nunique()}')
  print('Distribuição das classes:')
  vc = y.value_counts()
  pct = y.value_counts(normalize=True) * 100
  for r in ROOMS:
    print(f'  - {r:12s}: {vc[r]:5d} ({pct[r]:5.2f}%)')
  print(f'Razão de desbalanceamento: {vc.max() / vc.min():.2f}:1')

  experiments = build_experiments()
  results_df, oof_preds, folds = evaluate_experiments(
      X, y, groups, experiments, n_splits=5
  )

  output_dir.mkdir(parents=True, exist_ok=True)
  results_df.to_csv(output_dir / 'resultados_comparativos.csv', index=False)

  run_ablation_diagnostics(X, y, folds)
  plot_results(results_df, y, oof_preds, X, feature_cols, output_dir)

  print(f'\nResultados e gráficos salvos em: {output_dir.resolve()}')


if __name__ == '__main__':
  main()
