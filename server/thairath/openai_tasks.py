from common import clamp, embedding_dimensions
from feed import FeedElement
from thairath import fetch_news_body
#from csv_io import merge_stored_embeddings

import pandas as pd
import requests
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import f1_score

from typing import Callable, Any
from enum import Enum
import datetime
import json
import os

class EmbeddingError(Enum):
  OK = 0
  REQUEST_JSON_ERROR = 1
  REQUEST_ERROR = 2
  RESPONSE_JSON_ERROR = 3
  RESPONSE_DATA_ERROR = 4

class ResponsesAPIError(Enum):
  OK = 0
  REQUEST_ERROR = 1
  RESPONSE_ERROR = 2

def get_response_text(response_json: Any) -> str | None:
  """Extract generated text from a Responses API JSON object."""
  if not isinstance(response_json, dict):
    return None
  if isinstance(response_json.get('output_text'), str):
    return response_json['output_text']
  try:
    return ''.join(
      item['text']
      for output in response_json['output']
      for item in output['content']
      if item.get('type') == 'output_text' and isinstance(item.get('text'), str)
    )
  except (KeyError, TypeError):
    return None

def prewarm_conversation(
  displaying_news_list: pd.DataFrame,
  client: Any,
  prewarm: bool = True,
  model: str = 'gpt-6-luna',
) -> tuple[ResponsesAPIError, str | None]:
  """Create a reusable conversation context containing the current news list."""
  if 'canonical' not in displaying_news_list.columns or 'name' not in displaying_news_list.columns:
    return ResponsesAPIError.RESPONSE_ERROR, None
  candidates = displaying_news_list.sort_values(
    ['isotime', 'name'], kind='stable',
  )[['canonical', 'name', 'isotime']].to_dict(orient='records')
  for candidate in candidates:
    isotime = candidate['isotime']
    if pd.isna(isotime):
      candidate['isotime'] = None
    elif hasattr(isotime, 'isoformat'):
      candidate['isotime'] = isotime.isoformat()
    else:
      candidate['isotime'] = str(isotime)
  try:
    news_json = json.dumps({'news': candidates}, ensure_ascii=False)
    news_content: dict[str, Any] = {
      'type': 'input_text',
      'text': news_json,
      'prompt_cache_breakpoint': {'mode': 'explicit'},
    }
    response = client.responses.create(
      model=model,
      input=[
        {
          'role': 'developer', 
          'content':"""
          You have the current news list as context.
          When asked, identify the canonical URLs of stories required for the user's query.
          Return only a JSON object with a "urls" array.
          """
        },
        {'role': 'user', 'content': [news_content]},
      ],
      store=True,
      prompt_cache_options={'prewarm': prewarm},
    )
    return ResponsesAPIError.OK, getattr(response, 'id', None)
  except Exception:
    return ResponsesAPIError.RESPONSE_ERROR, None

def select_relevant_news_ids_from_context(
  displaying_news_list: pd.DataFrame,
  client: Any,
  query: str,
  previous_response_id: str,
  current_time: str | None = None,
  model: str = 'gpt-6-luna',
  store: bool = True,
) -> tuple[ResponsesAPIError, list[str], str | None]:
  """Ask which stories in an existing news context match the user preference."""
  if current_time is None:
    current_time = datetime.datetime.now().astimezone().isoformat()
  try:
    response = client.responses.create(
      model=model,
      input=[
        {'role': 'user', 'content': query},
        {'role': 'system', 'content': f'Current time: {current_time}'}
      ],
      text={'format': {'type': 'json_object'}},
      previous_response_id=previous_response_id,
      store=store,
    )
    parsed = json.loads(response.output_text) if response.output_text is not None else None
    urls = parsed.get('urls') if isinstance(parsed, dict) else None
    if not isinstance(urls, list) or any(not isinstance(item, str) for item in urls):
      return ResponsesAPIError.RESPONSE_ERROR, [], getattr(response, 'id', None)
    known_urls = set(displaying_news_list['canonical'].tolist())
    return ResponsesAPIError.OK, [item for item in urls if item in known_urls], getattr(response, 'id', None)
  except Exception as e:
    return ResponsesAPIError.RESPONSE_ERROR, [], None

def add_missing_news_embeddings(
  fetched_news: pd.DataFrame,
  stored_news: pd.DataFrame,
  embedding_columns: list[str],
) -> tuple[EmbeddingError, pd.DataFrame]:
  """Reuse stored vectors and request vectors only for titles without them."""
  displaying_news_list = merge_stored_embeddings(fetched_news, stored_news, embedding_columns)
  missing_mask = displaying_news_list[embedding_columns].isna().any(axis=1)
  missing_embeddings = displaying_news_list.loc[missing_mask].copy()
  if not missing_embeddings.empty:
    embedding_error, embedded_missing = add_news_embeddings(missing_embeddings, embedding_columns)
    if embedding_error != EmbeddingError.OK:
      return embedding_error, displaying_news_list
    displaying_news_list.loc[embedded_missing.index, embedding_columns] = embedded_missing[embedding_columns]
  if displaying_news_list[embedding_columns].isna().any().any():
    return EmbeddingError.RESPONSE_DATA_ERROR, displaying_news_list
  return EmbeddingError.OK, displaying_news_list

def request_selected_news_bodies(
  news_list: list[FeedElement],
  selected_urls: list[str],
  client: Any,
  query: str = 'Get gas prices and gold prices',
  previous_response_id: str | None = None,
  current_time: str | None = None,
  model: str = 'gpt-6-luna',
  store: bool = False,
) -> tuple[ResponsesAPIError, str, str | None]:
  """Send scraped bodies for selected IDs and return the model's response text."""
  if current_time is None:
    current_time = datetime.datetime.now().astimezone().isoformat()
  selected = []
  selected_url_set = set(selected_urls)
  for item in news_list:
    if item.url not in selected_url_set:
      continue
    try:
      article_text = item.get_body_from_url(item.url, item.get_body_context)
    except Exception:
      article_text = ''
    selected.append({'canonical': item.url, 'title': item.short_text, 'body': article_text})
  try:
    response = client.responses.create(
      model=model,
      input=[
        {'role': 'system', 'content': 'Summarize information in these articles that may help with the user preference. Keep the summary short, prefer quiet when data is not available.'},
        {'role': 'user', 'content': json.dumps({
          'preference': query,
          'current_time': current_time,
          'articles': selected,
        }, ensure_ascii=False)},
      ],
      previous_response_id=previous_response_id,
      store=store,
    )
    result = response.output_text
    if result is None:
      return ResponsesAPIError.RESPONSE_ERROR, '', getattr(response, 'id', None)
    return ResponsesAPIError.OK, result, getattr(response, 'id', None)
  except Exception as e:
    return ResponsesAPIError.RESPONSE_ERROR, '', None

def get_json_from_request(
  url: str,
  payload: dict[str, Any],
  headers: dict[str, str],
  request: Callable[..., requests.Response],
  timeout: float,
) -> tuple[EmbeddingError, Any | None]:
  try:
    request_body = json.dumps(payload)
  except (TypeError, ValueError):
    return EmbeddingError.REQUEST_JSON_ERROR, None

  try:
    response = request(
      url,
      headers=headers,
      data=request_body,
      timeout=timeout,
    )
    response.raise_for_status()
  except requests.RequestException as e:
    print(e)
    return EmbeddingError.REQUEST_ERROR, None

  try:
    return EmbeddingError.OK, response.json()
  except requests.exceptions.JSONDecodeError:
    return EmbeddingError.RESPONSE_JSON_ERROR, None

def add_news_embeddings(
  news: pd.DataFrame,
  embedding_columns: list[str],
  model: str = 'text-embedding-3-small',
  request: Callable[..., requests.Response] = requests.post,
  apiurl: str = 'https://api.openai.com/v1/embeddings'
) -> tuple[EmbeddingError, pd.DataFrame]:
  if news.empty:
    return EmbeddingError.OK, news

  try:
    api_key = os.environ['OPENAI_API_KEY']
  except KeyError:
    return EmbeddingError.REQUEST_ERROR, news

  vectors: list[list[float]] = []
  titles = news['name'].tolist()
  for start in range(0, len(titles), 100):
    batch = titles[start:start + 100]
    request_error, response_json = get_json_from_request(
      url=apiurl,
      payload={
        'model': model,
        'input': batch,
        'dimensions': embedding_dimensions,
      },
      headers={
        'Authorization': f'Bearer {api_key}',
        'Content-Type': 'application/json',
      },
      request=request,
      timeout=60,
    )
    if request_error != EmbeddingError.OK:
      return request_error, news

    try:
      batch_vectors: list[list[float] | None] = [None] * len(batch)
      for item in response_json['data']:
        index = item['index']
        vector = item['embedding']
        if not isinstance(index, int) or not 0 <= index < len(batch):
          return EmbeddingError.RESPONSE_DATA_ERROR, news
        if not isinstance(vector, list) or len(vector) != embedding_dimensions:
          return EmbeddingError.RESPONSE_DATA_ERROR, news
        batch_vectors[index] = vector
      if any(vector is None for vector in batch_vectors):
        return EmbeddingError.RESPONSE_DATA_ERROR, news
    except (KeyError, TypeError):
      return EmbeddingError.RESPONSE_DATA_ERROR, news

    vectors.extend(vector for vector in batch_vectors if vector is not None)

  embedded_news = news.copy()
  embedded_news.loc[:, embedding_columns] = pd.DataFrame(
    vectors, columns=embedding_columns, index=news.index,
  )
  return EmbeddingError.OK, embedded_news


def predict_scores_for_fetched_news(
  old_news_path: str, 
  displaying_news_list: pd.DataFrame, 
  read_old_news: Callable[[str], pd.DataFrame],
  embedding_columns: list[str],
) -> None:
  """
  This might raise errors from 
    - .read_csv() aside from FileNotFoundError
    - .drop()
    - ValueError if embedded columns from file do not match the expected embedding columns
  """
  old_news: pd.DataFrame = read_old_news(old_news_path)
  old_news = old_news.drop(columns=["name", "isotime"])
  X: pd.DataFrame = old_news.loc[:, [column.startswith("embed_") for column in old_news.columns]]
  if list(X.columns) != embedding_columns:
    print(X.columns)
    print(embedding_columns)
    raise ValueError(f"Embedding vector dimension does not match with expected {len(embedding_columns)} dimensions")
  
  y: pd.Series[int] = old_news["score"]
  y[y.isna()] = 0
  
  gradboost = GradientBoostingClassifier()
  try:
    gradboost.fit(X, y)
  except ValueError:
    #This is when old news all have same scores, it's ok
    return
  displaying_news_list["score"] = gradboost.predict(
    displaying_news_list.loc[:, [column.startswith("embed_") for column in displaying_news_list.columns]]
  )
