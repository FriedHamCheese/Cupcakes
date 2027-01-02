import pandas as pd
from typing import Callable
from enum import Enum


class DisplayingNewsColumnTypeMismatch(Enum):
  NAME = 'name has an invalid type'
  SCORE = 'score has an invalid type'
  ISOTIME = 'isotime has an invalid type'
  EMBEDDING = 'embedding column has an invalid type'
  UNKNOWN_COLUMN = 'unexpected column'


def correct_displaying_news_list_types(
  displaying_news_list: pd.DataFrame,
  embedding_columns: list[str],
) -> DisplayingNewsColumnTypeMismatch | None:
  """Fill permitted missing values and report columns with invalid types."""
  expected_types: dict[str, DisplayingNewsColumnTypeMismatch] = {
    'name': DisplayingNewsColumnTypeMismatch.NAME,
    'score': DisplayingNewsColumnTypeMismatch.SCORE,
    'isotime': DisplayingNewsColumnTypeMismatch.ISOTIME,
    **{column: DisplayingNewsColumnTypeMismatch.EMBEDDING for column in embedding_columns},
  }
  column_types = displaying_news_list.dtypes

  if any(column not in expected_types for column in column_types.index):
    print(expected_types.keys(), column_types.index)
    return DisplayingNewsColumnTypeMismatch.UNKNOWN_COLUMN

  for column, mismatch in expected_types.items():
    if column not in column_types.index:
      return mismatch
    dtype = column_types[column]

    if column == 'name':
      is_valid = pd.api.types.is_string_dtype(dtype) and displaying_news_list[column].map(
        lambda value: isinstance(value, str)
      ).all()
    elif column == 'score':
      values = displaying_news_list[column]
      is_valid = not pd.api.types.is_bool_dtype(dtype) and pd.api.types.is_integer_dtype(dtype)
      if is_valid:
        displaying_news_list[column] = values.fillna(0).astype('int64')
    elif column == 'isotime':
      is_valid = isinstance(dtype, pd.DatetimeTZDtype)
    else:
      is_valid = pd.api.types.is_float_dtype(dtype)
      if is_valid:
        displaying_news_list[column] = displaying_news_list[column].fillna(0.0)

    if not is_valid:
      return mismatch

  return None

def dataframe_from_csv(old_news_path: str) -> pd.DataFrame:
  return pd.read_csv(old_news_path)


def merge_stored_embeddings(
  fetched_news: pd.DataFrame,
  stored_news: pd.DataFrame,
  embedding_columns: list[str],
) -> pd.DataFrame:
  """Attach prior embeddings to fetched stories by exact title match."""
  stored_columns = [column for column in embedding_columns if column in stored_news.columns]
  stored_embeddings = stored_news.set_index('name')[stored_columns]
  stored_embeddings = stored_embeddings.loc[~stored_embeddings.index.duplicated(keep='last')]
  fetched = fetched_news.set_index('name')
  fetched_embeddings = fetched.reindex(columns=embedding_columns)
  stored_aligned = stored_embeddings.reindex(index=fetched.index, columns=embedding_columns)
  fetched.loc[:, embedding_columns] = fetched_embeddings.combine_first(stored_aligned)
  return fetched.reset_index()

def save_news_csv(
  path: str, 
  new_news: pd.DataFrame, 
  maximum_rows: int, 
  read_old_news: Callable[[str], pd.DataFrame],
  write_dataframe: Callable[[pd.DataFrame, str], None] = lambda dataframe, path: dataframe.to_csv(path, index=False),
) -> pd.DataFrame:
  new_news = new_news.drop(columns=['score'], errors='ignore')
  try:
    old_news: pd.DataFrame = read_old_news(path)
  except FileNotFoundError:
    write_dataframe(new_news, path)
    return new_news

  old_news = old_news.drop(columns=['score'], errors='ignore')

  if set(old_news.columns) != set(new_news.columns):
    raise ValueError(
      f'News database columns do not match: \nexpected\n{list(new_news.columns)}\ngot\n{list(old_news.columns)}, '
    )
    
  old_news['isotime'] = pd.to_datetime(old_news['isotime'], errors='coerce', utc=True)
  old_news['isotime'].apply(lambda timestamp : timestamp.tz_convert('Asia/Bangkok') if pd.notna(timestamp) else pd.NaT)

  for _, news in new_news.iterrows():
    matching_old_news = old_news['name'] == news['name']
    if matching_old_news.any():
      old_news.loc[matching_old_news, new_news.columns] = news[new_news.columns].to_numpy()

  new_only: pd.DataFrame = new_news[~new_news['name'].isin(old_news['name'])].drop_duplicates('name', keep='last')
  merged_news: pd.DataFrame = pd.concat([old_news, new_only], ignore_index=True)
  merged_news = merged_news.sort_values('isotime').tail(maximum_rows)
  write_dataframe(merged_news, path)
  return merged_news
