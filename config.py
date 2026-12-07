"""Пути к данным. По умолчанию данные соревнования лежат в ~/Downloads/competition,
промежуточные файлы – в work/ рядом с кодом. Переопределяются переменными окружения
AVITO_DATA и WORK_DIR."""
import os
from pathlib import Path

DATA = Path(os.environ.get("AVITO_DATA", "~/Downloads/competition")).expanduser()
WORK = Path(os.environ.get("WORK_DIR", Path(__file__).parent / "work")).expanduser()
TRAIN = str(DATA / "train" / "impressions" / "part-*.parquet")
RAND_DIR = WORK / "rand"
POST = str(RAND_DIR / "posterior.parquet")
