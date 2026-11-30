"""
Análise Exploratória de Dados (EDA) - Single Elder Home Monitoring: Gas and Position
Arquivos esperados no mesmo diretório:
  - database_gas.csv
  - database_pos.csv
  - data_ref_until_2020-02-13.csv
"""

from pathlib import Path
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_datasets(
    gas_path: Path | str = 'database_gas.csv',
    pos_path: Path | str = 'database_pos.csv',
    ref_path: Path | str = 'data_ref_until_2020-02-13.csv',
):
  """Carrega os arquivos CSV (incluindo o 3º arquivo de referência) e padroniza timestamps para UTC (ns)."""
  gas = pd.read_csv(gas_path)
  pos = pd.read_csv(pos_path)
  ref = pd.read_csv(ref_path)

  gas['ts_utc'] = (
      pd.to_datetime(gas['timestamp'], format='ISO8601', utc=True)
      .dt.as_unit('ns')
  )
  pos['ts_utc'] = (
      pd.to_datetime(pos['datetime'], format='ISO8601', utc=True)
      .dt.as_unit('ns')
  )
  ref['ts_utc'] = (
      pd.to_datetime(ref['timestamp'], format='ISO8601', utc=True)
      .dt.as_unit('ns')
  )

  return gas, pos, ref


def inspect_basic_structure(
    gas: pd.DataFrame, pos: pd.DataFrame, ref: pd.DataFrame, rooms: list[str]
) -> None:
  """Exibe dimensões, valores ausentes, duplicatas, intervalos temporais e verificação do 3º arquivo."""
  gas_raw = gas.drop(columns=['ts_utc'])
  pos_raw = pos.drop(columns=['ts_utc'])
  ref_raw = ref.drop(columns=['ts_utc'])

  print('=' * 70)
  print('1. VISÃO GERAL, INTEGRIDADE E VERIFICAÇÃO DO 3º ARQUIVO')
  print('=' * 70)
  print(f'database_gas.csv -> linhas: {len(gas):,} | colunas: {gas_raw.shape[1]}')
  print(f"Período (UTC): {gas['ts_utc'].min()} até {gas['ts_utc'].max()}")
  print(f'Duplicatas exatas de linha: {gas_raw.duplicated().sum()}')
  print(f"Timestamps únicos: {gas['ts_utc'].nunique():,} / {len(gas):,}")
  print('Valores ausentes por coluna em database_gas.csv:')
  print(gas_raw.isna().sum())

  hum_invalida = ((gas['humidity'] < 0) | (gas['humidity'] > 100)).sum()
  print(f'Umidade fora de [0, 100]%: {hum_invalida}')

  print('\n' + '-' * 70)
  print(f'database_pos.csv -> linhas: {len(pos):,} | colunas: {pos_raw.shape[1]}')
  print(f"Período (UTC): {pos['ts_utc'].min()} até {pos['ts_utc'].max()}")
  print(f'Duplicatas exatas de linha: {pos_raw.duplicated().sum()}')
  print(f"Timestamps únicos: {pos['ts_utc'].nunique():,} / {len(pos):,}")
  print('Valores ausentes por coluna em database_pos.csv:')
  print(pos_raw.isna().sum())

  non_null_rooms = pos[rooms].notna().sum(axis=1)
  print('\nQuantidade de cômodos não nulos por linha em database_pos.csv:')
  print(non_null_rooms.value_counts().to_dict())

  valores_invalidos = {
      r: [v for v in pos[r].dropna().unique() if v not in (0.0, 1.0)]
      for r in rooms
  }
  print(f'Valores fora de {{0.0, 1.0}} em database_pos.csv: {valores_invalidos}')

  exact_matches = pos['ts_utc'].isin(gas['ts_utc']).sum()
  print(
      '\nCorrespondências exatas de ts_utc entre pos e gas:'
      f' {exact_matches} / {len(pos)}'
  )

  print('\n' + '-' * 70)
  print(
      f'data_ref_until_2020-02-13.csv -> linhas: {len(ref):,} | colunas:'
      f' {ref_raw.shape[1]}'
  )
  print(f"Período (UTC): {ref['ts_utc'].min()} até {ref['ts_utc'].max()}")
  ref_in_gas_exact = len(ref_raw.merge(gas_raw, how='inner'))
  print(
      'Linhas de ref contidas exatamente em database_gas.csv:'
      f' {ref_in_gas_exact:,} / {len(ref):,}'
  )


def analyze_classes_and_alignment(
    gas: pd.DataFrame,
    pos: pd.DataFrame,
    rooms: list[str],
    tolerance_sec: int = 60,
):
  """Analisa distribuição por cômodo (0.0 vs 1.0), desbalanceamento e pareamento temporal."""
  print('\n' + '=' * 70)
  print('2. ANÁLISE DE CLASSES E ALINHAMENTO TEMPORAL')
  print('=' * 70)

  pos_valid = pos[pos[rooms].notna().sum(axis=1) == 1].copy()

  def extract_room_and_val(row):
    for r in rooms:
      if pd.notna(row[r]):
        return r, float(row[r])
    return None, np.nan

  extracted = pos_valid.apply(extract_room_and_val, axis=1)
  pos_valid['room'] = [x[0] for x in extracted]
  pos_valid['event_val'] = [x[1] for x in extracted]

  room_counts = pos_valid['room'].value_counts()
  room_pcts = pos_valid['room'].value_counts(normalize=True) * 100
  imbalance_ratio = room_counts.iloc[0] / room_counts.iloc[-1]

  print('Distribuição de instâncias válidas por cômodo:')
  for r in room_counts.index:
    print(f'  - {r:12s}: {room_counts[r]:5d} ({room_pcts[r]:5.2f}%)')
  print(
      'Razão de desbalanceamento (maior / menor cômodo):'
      f' {imbalance_ratio:.2f}:1'
  )

  print('\nDistribuição binária (0.0 vs 1.0) dentro de cada cômodo:')
  for r in rooms:
    s = pos_valid.loc[pos_valid['room'] == r, 'event_val']
    n0 = (s == 0.0).sum()
    n1 = (s == 1.0).sum()
    print(
        f'  - {r:12s}: 0.0={n0:4d} ({n0/len(s)*100:5.2f}%) | 1.0={n1:4d}'
        f' ({n1/len(s)*100:5.2f}%)'
    )

  # Nota: merge_asof com direction='nearest' é bidirecional (±tolerance_sec), incluindo leituras futuras.
  # Para modelagem causal sem vazamento temporal, avaliar direction='backward' na Seção 3.
  pos_sorted = pos_valid.sort_values('ts_utc').reset_index(drop=True)
  gas_sorted = gas.sort_values('ts_utc').reset_index(drop=True)

  merged = pd.merge_asof(
      pos_sorted,
      gas_sorted,
      on='ts_utc',
      direction='nearest',
      tolerance=pd.Timedelta(seconds=tolerance_sec),
  )
  merged_matched = merged.dropna(subset=['temperature']).copy()

  print(
      f'\nPareamento por proximidade (tolerância de ±{tolerance_sec}s): '
      f'{len(merged_matched):,} / {len(pos_valid):,} registros alinhados'
  )

  matched_counts = merged_matched['room'].value_counts()
  matched_pcts = merged_matched['room'].value_counts(normalize=True) * 100
  matched_ir = matched_counts.iloc[0] / matched_counts.iloc[-1]
  print(f'Distribuição por cômodo nos registros pareados (±{tolerance_sec}s):')
  for r in matched_counts.index:
    print(f'  - {r:12s}: {matched_counts[r]:5d} ({matched_pcts[r]:5.2f}%)')
  print(f'Razão de desbalanceamento pós-pareamento: {matched_ir:.2f}:1')

  merged_causal = pd.merge_asof(
      pos_sorted,
      gas_sorted,
      on='ts_utc',
      direction='backward',
      tolerance=pd.Timedelta(seconds=tolerance_sec),
  ).dropna(subset=['temperature'])
  print(
      f'Referência causal (direction="backward", até -{tolerance_sec}s): '
      f'{len(merged_causal):,} registros alinhados '
      f'({(merged_causal["event_val"] == 1.0).sum():,} com estado 1.0)'
  )
  return pos_valid, merged_matched


def summarize_sensors_and_daily_slice(
    gas: pd.DataFrame,
    pos: pd.DataFrame,
    pos_valid: pd.DataFrame,
    sensor_cols: list[str],
):
  """Calcula estatísticas descritivas dos sensores, lacunas e série diária de 25/01 a 13/02."""
  print('\n' + '=' * 70)
  print('3. ESTATÍSTICAS DESCRITIVAS, LACUNAS E SÉRIE DIÁRIA (25/01–13/02)')
  print('=' * 70)
  summary = gas[sensor_cols].agg(
      ['count', 'mean', 'std', 'min', 'median', 'max', 'skew']
  ).T
  print(summary.round(2))

  print('\nOutliers por critério IQR (1,5x) em database_gas.csv:')
  for col in sensor_cols:
    q1 = gas[col].quantile(0.25)
    q3 = gas[col].quantile(0.75)
    iqr = q3 - q1
    n_out = ((gas[col] < q1 - 1.5 * iqr) | (gas[col] > q3 + 1.5 * iqr)).sum()
    print(f'  - {col:14s}: {n_out:6d} ({n_out / len(gas) * 100:5.2f}%)')

  gas_sorted = gas.sort_values('ts_utc').reset_index(drop=True)
  diffs_sec = gas_sorted['ts_utc'].diff().dt.total_seconds().dropna()
  max_gap_idx = diffs_sec.idxmax()
  print(
      '\nIntervalo entre leituras em database_gas.csv (s) -> '
      f'mediana: {diffs_sec.median():.2f}s | média: {diffs_sec.mean():.2f}s | '
      f'mín: {diffs_sec.min():.2f}s | máx: {diffs_sec.max():.2f}s'
      f' (~{diffs_sec.max()/86400:.2f} dias)'
  )
  print(
      f"Maior lacuna entre {gas_sorted.loc[max_gap_idx - 1, 'ts_utc']} e"
      f" {gas_sorted.loc[max_gap_idx, 'ts_utc']}"
  )

  pos_d = pos['ts_utc'].dt.date
  pv_d = pos_valid['ts_utc'].dt.date
  gas_d = gas['ts_utc'].dt.date
  days = pd.date_range('2020-01-25', '2020-02-13').date

  daily_df = pd.DataFrame({
      'date_utc': days,
      'pos_total': [int((pos_d == d).sum()) for d in days],
      'pos_valid': [int((pv_d == d).sum()) for d in days],
      'gas_rows': [int((gas_d == d).sum()) for d in days],
  })
  print('\nResumo diário (2020-01-25 a 2020-02-13):')
  print(daily_df.to_string(index=False))

  return summary, daily_df


def plot_exploratory_charts(
    pos: pd.DataFrame,
    pos_valid: pd.DataFrame,
    merged_matched: pd.DataFrame,
    gas: pd.DataFrame,
    daily_df: pd.DataFrame,
    rooms: list[str],
    sensor_cols: list[str],
    tolerance_sec: int = 60,
    output_dir: Path | str = 'eda_outputs',
) -> None:
  """Gera gráficos exploratórios para o relatório e salva na pasta de saída."""
  out_path = Path(output_dir)
  out_path.mkdir(parents=True, exist_ok=True)
  plt.style.use('seaborn-v0_8-whitegrid')

  # 1) Eventos (0 vs 1) e percentual de NaN por cômodo em database_pos.csv
  fig, axes = plt.subplots(1, 2, figsize=(13, 5))
  counts_0 = [(pos[r] == 0.0).sum() for r in rooms]
  counts_1 = [(pos[r] == 1.0).sum() for r in rooms]
  x = np.arange(len(rooms))
  width = 0.36

  b0 = axes[0].bar(
      x - width / 2, counts_0, width, label='Classe 0.0', color='#4C72B0'
  )
  b1 = axes[0].bar(
      x + width / 2, counts_1, width, label='Classe 1.0', color='#55A868'
  )
  axes[0].set_title(
      'Eventos (0.0 vs. 1.0) por Cômodo', fontsize=11, fontweight='bold'
  )
  axes[0].set_xticks(x)
  axes[0].set_xticklabels(rooms, rotation=15, ha='right')
  axes[0].set_ylabel('Número de Registros')
  axes[0].legend()
  for bars in (b0, b1):
    for bar in bars:
      h = bar.get_height()
      axes[0].annotate(
          f'{int(h)}',
          xy=(bar.get_x() + bar.get_width() / 2, h),
          xytext=(0, 2),
          textcoords='offset points',
          ha='center',
          va='bottom',
          fontsize=8,
      )

  missing_pct = [pos[r].isna().mean() * 100 for r in rooms]
  bars_m = axes[1].barh(rooms[::-1], missing_pct[::-1], color='#C44E52')
  axes[1].set_title(
      'Percentual de Valores Ausentes (NaN) por Cômodo',
      fontsize=11,
      fontweight='bold',
  )
  axes[1].set_xlabel('Ausentes (%)')
  axes[1].set_xlim(0, 105)
  for bar in bars_m:
    w = bar.get_width()
    axes[1].annotate(
        f'{w:.1f}%',
        xy=(w, bar.get_y() + bar.get_height() / 2),
        xytext=(4, 0),
        textcoords='offset points',
        va='center',
        fontsize=8.5,
    )

  plt.tight_layout()
  plt.savefig(out_path / '01_eventos_e_ausentes_por_comodo.png', dpi=150)
  plt.close()

  # 2) Distribuição de cômodos (válidos vs. pareados ±60s) e médias de CO2CosIRValue / COValue
  fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
  order = pos_valid['room'].value_counts().index.tolist()
  c_valid = pos_valid['room'].value_counts().reindex(order)
  c_matched = merged_matched['room'].value_counts().reindex(order)

  y_pos = np.arange(len(order))[::-1]
  h_bar = 0.36
  n_valid_fmt = f'{len(pos_valid):,}'.replace(',', '.')
  n_matched_fmt = f'{len(merged_matched):,}'.replace(',', '.')
  bars_v = axes[0].barh(
      y_pos + h_bar / 2,
      c_valid.values,
      height=h_bar,
      label=f'Válidos POS (n={n_valid_fmt})',
      color='#4C72B0',
  )
  bars_p = axes[0].barh(
      y_pos - h_bar / 2,
      c_matched.values,
      height=h_bar,
      label=f'Pareados ±{tolerance_sec}s (n={n_matched_fmt})',
      color='#7FA6D6',
  )
  axes[0].set_yticks(y_pos)
  axes[0].set_yticklabels(order)
  axes[0].set_title(
      f'Distribuição de Eventos: Válidos vs. Pareados (±{tolerance_sec}s)',
      fontsize=11,
      fontweight='bold',
  )
  axes[0].set_xlabel('Quantidade de Eventos')
  axes[0].set_xlim(0, c_valid.max() * 1.24)
  axes[0].legend(loc='lower right')
  for bar in bars_v:
    w = bar.get_width()
    axes[0].annotate(
        f'{int(w):,}'.replace(',', '.'),
        xy=(w, bar.get_y() + bar.get_height() / 2),
        xytext=(3, 0),
        textcoords='offset points',
        va='center',
        fontsize=7.5,
    )
  for bar in bars_p:
    w = bar.get_width()
    axes[0].annotate(
        f'{int(w):,}'.replace(',', '.'),
        xy=(w, bar.get_y() + bar.get_height() / 2),
        xytext=(3, 0),
        textcoords='offset points',
        va='center',
        fontsize=7.5,
    )

  room_means = (
      merged_matched.groupby('room')[['CO2CosIRValue', 'COValue']]
      .mean()
      .loc[order]
  )
  x2 = np.arange(len(room_means))
  w2 = 0.36
  axes[1].bar(
      x2 - w2 / 2,
      room_means['CO2CosIRValue'],
      w2,
      label='CO2CosIRValue (média)',
      color='#55A868',
  )
  axes[1].bar(
      x2 + w2 / 2,
      room_means['COValue'],
      w2,
      label='COValue (média)',
      color='#C44E52',
  )
  axes[1].set_title(
      f'Média de CO2CosIRValue e COValue por Cômodo (±{tolerance_sec}s)',
      fontsize=11,
      fontweight='bold',
  )
  axes[1].set_xticks(x2)
  axes[1].set_xticklabels(room_means.index, rotation=20, ha='right')
  axes[1].set_ylabel('Valor Médio do Sensor')
  axes[1].legend()

  plt.tight_layout()
  plt.savefig(out_path / '02_distribuicao_comodos_e_gases.png', dpi=150)
  plt.close()

  # 3) Boxplots dos 9 sensores (sem passar labels/tick_labels para compatibilidade com Matplotlib 3.6+)
  fig, axes = plt.subplots(3, 3, figsize=(14, 10))
  axes = axes.flatten()
  for idx, col in enumerate(sensor_cols):
    axes[idx].boxplot(
        gas[col].dropna(),
        patch_artist=True,
        boxprops=dict(facecolor='#8DA0CB', alpha=0.75),
        medianprops=dict(color='#D95F02', linewidth=2),
        flierprops=dict(marker='o', markersize=2, alpha=0.25, color='#5D6D7E'),
    )
    axes[idx].set_title(col, fontsize=10.5, fontweight='bold')
    axes[idx].tick_params(
        axis='x', which='both', bottom=False, labelbottom=False
    )

  plt.suptitle(
      'Boxplots dos Sensores Ambientais e de Gases',
      fontsize=13,
      fontweight='bold',
      y=1.01,
  )
  plt.tight_layout()
  plt.savefig(
      out_path / '03_boxplots_sensores.png', dpi=150, bbox_inches='tight'
  )
  plt.close()

  # 4) Matriz de correlação de Pearson entre os sensores
  corr = gas[sensor_cols].corr()
  fig, ax = plt.subplots(figsize=(9, 7))
  im = ax.imshow(corr.values, cmap='coolwarm', vmin=-1, vmax=1)
  ax.set_xticks(np.arange(len(sensor_cols)))
  ax.set_yticks(np.arange(len(sensor_cols)))
  ax.set_xticklabels(sensor_cols, rotation=35, ha='right')
  ax.set_yticklabels(sensor_cols)
  for i in range(len(sensor_cols)):
    for j in range(len(sensor_cols)):
      val_c = corr.values[i, j]
      ax.text(
          j,
          i,
          f'{val_c:.2f}',
          ha='center',
          va='center',
          color='white' if abs(val_c) >= 0.65 else 'black',
          fontsize=8,
      )
  plt.colorbar(
      im, ax=ax, fraction=0.046, pad=0.04, label='Correlação de Pearson'
  )
  plt.title(
      'Matriz de Correlação entre Sensores', fontsize=12, fontweight='bold'
  )
  plt.tight_layout()
  plt.savefig(
      out_path / '04_correlacao_sensores.png', dpi=150, bbox_inches='tight'
  )
  plt.close()

  # 5) Série diária de 25/01 a 13/02/2020 (eventos POS válidos vs. leituras GAS)
  fig, ax1 = plt.subplots(figsize=(12, 4.6))
  ax2 = ax1.twinx()
  dates_dt = pd.to_datetime(daily_df['date_utc'])
  l1 = ax1.bar(
      dates_dt - pd.Timedelta(hours=4),
      daily_df['pos_valid'],
      width=0.35,
      color='#D95F02',
      alpha=0.85,
      label='Eventos POS válidos/dia',
  )
  l2 = ax2.plot(
      dates_dt + pd.Timedelta(hours=4),
      daily_df['gas_rows'],
      color='#1B9E77',
      marker='o',
      linewidth=1.8,
      markersize=4.5,
      label='Leituras GAS/dia',
  )
  ax1.set_title(
      'Série Diária: Eventos (POS) e Leituras de Sensores (GAS) — 25/01 a'
      ' 13/02/2020',
      fontsize=11,
      fontweight='bold',
  )
  ax1.set_ylabel('Eventos POS válidos (n/dia)', color='#D95F02')
  ax2.set_ylabel('Leituras GAS (n/dia)', color='#1B9E77')
  ax1.xaxis.set_major_formatter(mdates.DateFormatter('%d/%m'))
  ax1.set_xticks(dates_dt)
  plt.setp(ax1.get_xticklabels(), rotation=35, ha='right', fontsize=8.5)
  ax1.legend(
      [l1, l2[0]],
      [l1.get_label(), l2[0].get_label()],
      loc='upper left',
  )
  plt.tight_layout()
  plt.savefig(
      out_path / '05_serie_diaria_25jan_13fev.png', dpi=150, bbox_inches='tight'
  )
  plt.close()

  print(f'\nGráficos salvos com sucesso em: {out_path.resolve()}')


def main():
  base_dir = Path(__file__).resolve().parent
  tolerance_sec = 60
  rooms = ['Living room', 'Bedroom', 'Bathroom', 'Kitchen', 'Hallway']
  sensor_cols = [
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

  data_dir = base_dir / 'dados' if (base_dir / 'dados' / 'database_gas.csv').exists() else base_dir
  gas, pos, ref = load_datasets(
      data_dir / 'database_gas.csv',
      data_dir / 'database_pos.csv',
      data_dir / 'data_ref_until_2020-02-13.csv',
  )
  inspect_basic_structure(gas, pos, ref, rooms)
  pos_valid, merged_matched = analyze_classes_and_alignment(
      gas, pos, rooms, tolerance_sec=tolerance_sec
  )
  _, daily_df = summarize_sensors_and_daily_slice(
      gas, pos, pos_valid, sensor_cols
  )
  plot_exploratory_charts(
      pos,
      pos_valid,
      merged_matched,
      gas,
      daily_df,
      rooms,
      sensor_cols,
      tolerance_sec=tolerance_sec,
      output_dir=base_dir / 'eda_outputs',
  )


if __name__ == '__main__':
  main()
