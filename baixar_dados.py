"""
Baixa e extrai automaticamente os 3 arquivos CSV oficiais da Base 21
(Single Elder Home Monitoring: Gas and Position — UCI #799) na pasta ./dados/.
"""

import io
from pathlib import Path
import ssl
import urllib.request
import zipfile


UCI_ZIP_URL = (
    'https://archive.ics.uci.edu/static/public/799/'
    'single+elder+home+monitoring+gas+and+position.zip'
)
EXPECTED_FILES = [
    'database_gas.csv',
    'database_pos.csv',
    'data_ref_until_2020-02-13.csv',
]


def main():
  base_dir = Path(__file__).resolve().parent
  dados_dir = base_dir / 'dados'
  dados_dir.mkdir(parents=True, exist_ok=True)

  if all((dados_dir / f).exists() for f in EXPECTED_FILES):
    print('Os 3 arquivos CSV já existem em:', dados_dir)
    return

  print('Baixando Base 21 do UCI Machine Learning Repository...')
  req = urllib.request.Request(UCI_ZIP_URL, headers={'User-Agent': 'Mozilla/5.0'})
  try:
    resp = urllib.request.urlopen(req, timeout=60)
  except Exception:
    # Fallback caso o certificado SSL local do Python esteja desatualizado
    ctx = ssl._create_unverified_context()
    resp = urllib.request.urlopen(req, context=ctx, timeout=60)

  with resp:
    zip_bytes = resp.read()

  with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
    for fname in EXPECTED_FILES:
      src = f'DB elder monitoring/{fname}'
      dst = dados_dir / fname
      dst.write_bytes(z.read(src))
      size_mb = dst.stat().st_size / (1024 * 1024)
      print(f'  Extraído: {dst.name} ({size_mb:.2f} MB)')

  print(f'\nDownload concluído com sucesso em: {dados_dir}')


if __name__ == '__main__':
  main()
