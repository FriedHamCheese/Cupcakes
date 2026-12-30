from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

from common import embedding_columns
from openai_tasks import EmbeddingError, add_news_embeddings


DATABASE_PATH = Path('./thairath_thairath.db')
EMBEDDINGS_PATH = Path('./news_embeddings.csv')
RUN_INTERVAL_SECONDS = 300


def empty_embedding_frame() -> pd.DataFrame:
  return pd.DataFrame(columns=['id', 'published_epoch', *embedding_columns])


def read_embedding_file(path: Path = EMBEDDINGS_PATH) -> pd.DataFrame:
  try:
    embeddings: pd.DataFrame = pd.read_csv(path)
  except (FileNotFoundError, pd.errors.EmptyDataError):
    return empty_embedding_frame()

  for column in ['id', 'published_epoch', *embedding_columns]:
    if column not in embeddings.columns:
      embeddings[column] = pd.NA
  embeddings = embeddings[['id', 'published_epoch', *embedding_columns]]
  return embeddings.dropna(subset=['id', *embedding_columns], how='any')


def read_all_news(db_connection: sqlite3.Connection) -> pd.DataFrame:
  news_rows: list[tuple[int, str, int | float | None]] = db_connection.execute(
    'SELECT id, title, published_epoch FROM News'
  ).fetchall()
  return pd.DataFrame(news_rows, columns=['id', 'name', 'published_epoch'])


def get_newest_news(db_connection: sqlite3.Connection, count: int) -> pd.DataFrame:
  rows: list[tuple[int, str, int | float | None]] = db_connection.execute(
    '''
    SELECT id, title, published_epoch
    FROM News
    ORDER BY published_epoch DESC
    LIMIT ?
    ''',
    (count,),
  ).fetchall()
  newest_news = pd.DataFrame(rows, columns=['news_id', 'name', 'published_epoch'])
  newest_news['score'] = 0
  return newest_news


def run_embedding_update(db_connection: sqlite3.Connection) -> tuple[bool, pd.DataFrame]:
  db_news: pd.DataFrame = read_all_news(db_connection)
  embedding_from_file: pd.DataFrame = read_embedding_file()
  missing_mask: pd.Series = ~db_news['id'].isin(embedding_from_file['id'])
  db_news_without_embeddings: pd.DataFrame = db_news.loc[missing_mask].copy()

  if db_news_without_embeddings.empty:
    return False, embedding_from_file

  print(f'{pd.Timestamp.now()} | Fetching news titles embeddings not in file:')
  for title in db_news_without_embeddings['name'].tolist():
    print(f'- {title}')

  error: EmbeddingError
  fetched_embeddings: pd.DataFrame
  error, fetched_embeddings = add_news_embeddings(db_news_without_embeddings, embedding_columns)
  if error != EmbeddingError.OK:
    print(f'Embedding request failed: {error.name}; existing embeddings retained.')
  else:
    fetched_columns: list[str] = ['id', 'published_epoch', *embedding_columns]
    fetched_embeddings = fetched_embeddings.reindex(columns=fetched_columns)
    embedding_from_file = pd.concat(
      [embedding_from_file, fetched_embeddings],
      ignore_index=True,
    ).drop_duplicates('id', keep='last')
    embedding_from_file = embedding_from_file.dropna(
      subset=['id', *embedding_columns], how='any',
    )
  
  print("\tWriting embeddings to file...")
  embedding_from_file.to_csv(EMBEDDINGS_PATH, index=False)
  print("\tDone.")
  return True, embedding_from_file

def train_user_predictor_models(
  db_connection: sqlite3.Connection,
  embedding_from_file: pd.DataFrame,
  newest_news_count: int = 128,
) -> None:
  marked_rows: list[tuple[int, int, int]] = db_connection.execute(
    'SELECT news_id, user_id, score FROM UserNewsPreference'
  ).fetchall()
  user_marked_news_scores: pd.DataFrame = pd.DataFrame(
    marked_rows,
    columns=['news_id', 'user_id', 'score'],
  )
  newest_news: pd.DataFrame = get_newest_news(db_connection, newest_news_count)
  stored_embeddings: pd.DataFrame = embedding_from_file.rename(columns={'id': 'news_id'})
  for user_id_value, scores in user_marked_news_scores.groupby('user_id'):
    print(f"Training user id {user_id_value}...")
    user_id: int = int(user_id_value)
    training_scores: pd.DataFrame = pd.concat(
      [newest_news[['news_id', 'score']], scores[['news_id', 'score']]],
      ignore_index=True,
    ).drop_duplicates('news_id', keep='last')
    training_news: pd.DataFrame = training_scores.merge(
      stored_embeddings[['news_id', *embedding_columns]],
      on='news_id',
      how='inner',
      sort=False,
      validate='one_to_one',
    )
    training_news = training_news.dropna(subset=['score', *embedding_columns])
    if len(training_news) < 2 or training_news['score'].nunique() < 2:
      print(f"\tUser has one-way scoring or no preference, skipping...")
      continue

    model = GradientBoostingClassifier()
    model.fit(training_news[embedding_columns], training_news['score'].astype('int64'))
    onnx_model = convert_sklearn(
      model,
      initial_types=[('embedding', FloatTensorType([None, len(embedding_columns)]))],
    )
    model_path: Path = Path(f'./user_predictor_models/{user_id}.onnx')
    model_path.write_bytes(onnx_model.SerializeToString())
    print(f'\tWrote predictor model: {model_path}')

def main() -> None:
  print("News title predictor service running.")
  print("If no further message, service has no new news to train predictors from.")
  db_connection: sqlite3.Connection = sqlite3.connect(DATABASE_PATH)
  last_run: float = 0.0
  while True:
    current_time: float = time.monotonic()
    if current_time - last_run >= RUN_INTERVAL_SECONDS:
      try:
        _embedding_update_ran, embedding_from_file = run_embedding_update(db_connection)
        train_user_predictor_models(db_connection, embedding_from_file)
      except Exception as error:
        print(f'Predictor service cycle failed: {error}')
      last_run = time.monotonic()
    time.sleep(1)


if __name__ == '__main__':
  main()
