from common import clamp, embedding_dimensions

import bs4
import certifi
import pandas as pd
import requests
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import f1_score

from pathlib import Path
from typing import Callable, Any
from enum import Enum
import datetime
import json
import requests
import os

NewsElement = dict[str, Any]
def is_NewsElement_compatible(obj) -> bool:
  type_ok = isinstance(obj['id'], int) and isinstance(obj['title'], str) and isinstance(obj['publishTime'], str)
  if not type_ok: return False
  return obj['id'] > 0


class NewsFetchError(Enum):
  OK = 0
  TIMED_OUT = 6
  RESPONSE_TOO_LARGE = 7
  HTTP_STATUS_NOT_OK = 8
  URL_ERROR = 9
  UNICODE_ERROR = 10
  HTTP_ERROR = 11
  INVALID_JSON_SECTION = 13
  UNEXPECTED_JSON_STRUCTURE = 14
  JSON_DECODE_ERROR = 15


class EmbeddingError(Enum):
  OK = 0
  REQUEST_JSON_ERROR = 1
  REQUEST_ERROR = 2
  RESPONSE_JSON_ERROR = 3
  RESPONSE_DATA_ERROR = 4

def news_fetch(
  url: str,
  fetch_until: datetime.datetime,
  request_response: Callable[[str], requests.Response],
  parse_response: Callable[[str], tuple[NewsFetchError, list[NewsElement]]],
  max_response_bytes: int,
) -> tuple[NewsFetchError, list[NewsElement]]:
  def get_news_page_response_body(
    url: str, request_response: Callable[[str], requests.Response]
  ) -> tuple[NewsFetchError, str]:
    """Read one response body, mapping transport, status, size, and decode errors."""
    try:
      response: requests.Response = request_response(url)
      if response.status_code != 200:
        return NewsFetchError.HTTP_STATUS_NOT_OK, ''
      response_body = bytearray()
      for chunk in response.iter_content(chunk_size=1024):
        if not chunk:
          continue
        response_body.extend(chunk)
        if len(response_body) > max_response_bytes:
          return NewsFetchError.RESPONSE_TOO_LARGE, ''
      #UnicodeError
      return NewsFetchError.OK, response_body.decode('utf-8')
      
    except requests.Timeout:
      return NewsFetchError.TIMED_OUT, ''
    except requests.HTTPError:
      return NewsFetchError.HTTP_ERROR, ''
    except requests.ConnectionError:
      return NewsFetchError.URL_ERROR, ''
    except requests.RequestException:
      return NewsFetchError.HTTP_ERROR, ''
    except UnicodeError:
      return NewsFetchError.UNICODE_ERROR, ''
  
  THAIRATH_PAGE_ID_BEGIN = 1
  page_id = THAIRATH_PAGE_ID_BEGIN
  news_reached_fetch_until = False
  raw_news_list: list[NewsElement] = []
  seen_news_ids: set[int] = set()
  seen_news_names: set[str] = set()

  while not news_reached_fetch_until:
    get_body_error, response_body = get_news_page_response_body(f'{url}?page={page_id}', request_response)
    if get_body_error != NewsFetchError.OK: return get_body_error, raw_news_list
    
    body_to_object_error, news_from_page = parse_response(response_body)
    if body_to_object_error != NewsFetchError.OK: return body_to_object_error, raw_news_list
    
    if not news_from_page:
      break

    for news in news_from_page:
      try:
        news_published_time: datetime.datetime = datetime.datetime.fromisoformat(news['publishTime'])
      except ValueError:
        continue
      if news_published_time < fetch_until:
        news_reached_fetch_until = True
        break
      if news['id'] in seen_news_ids or news['title'] in seen_news_names:
        continue
      seen_news_ids.add(news['id'])
      seen_news_names.add(news['title'])
      raw_news_list.append(news)

    page_id += 1

  return NewsFetchError.OK, raw_news_list
#news_fetch()

def request_news_page(url: str) -> requests.Response:
  return requests.get(
    url,
    headers={"user-agent": "Chrome/158.0.0.0 (Windows NT 10.0; Win64; x64)"},
    timeout=2.0,
    verify=certifi.where(),
    stream=True,
  )

def extract_news_json_from_page(body: str) -> dict[str, Any] | None:
  html_doc = bs4.BeautifulSoup(body, 'html.parser')
  news_json_section: bs4.element.Tag | None = html_doc.find('script', id="__NEXT_DATA__")
  if news_json_section is None:
    return None
  
  json_section_content: bs4.element.PageElement = news_json_section.contents[0]
  if not isinstance(json_section_content, bs4.element.NavigableString):
    return None
  try:
    extracted_json: dict[str, Any] = json.loads(str(json_section_content))
  except json.JSONDecodeError:
    return None
  if not isinstance(extracted_json, dict):
    return None
  return extracted_json


def page_to_news_json_list(
  body: str,
  extract_json: Callable[[str], dict[str, Any] | None] = extract_news_json_from_page,
) -> tuple[NewsFetchError, list[NewsElement]]:
  page_json = extract_json(body)
  if page_json is None:
    return NewsFetchError.INVALID_JSON_SECTION, []
  
  try:
    news_from_page: list[NewsElement] = page_json["props"]["initialState"]["common"]["data"]["items"]
    i = 0
    while i < len(news_from_page):
      if not is_NewsElement_compatible(news_from_page[i]):
        news_from_page.pop(i)
        continue
      i += 1
  except KeyError:
    return NewsFetchError.UNEXPECTED_JSON_STRUCTURE, []
  return NewsFetchError.OK, news_from_page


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

  embedded_news = news.merge(
    pd.DataFrame(vectors, columns=embedding_columns, index=news.index),
    left_index=True,
    right_index=True,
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
  X: pd.DataFrame = old_news.loc[:, [column.startswith("embedding_") for column in old_news.columns]]
  if list(X.columns) != embedding_columns:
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
    displaying_news_list.loc[:, [column.startswith("embedding_") for column in displaying_news_list.columns]]
  )
