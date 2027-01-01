from openai_tasks import (
  prewarm_conversation,
  request_selected_news_bodies,
  select_relevant_news_ids_from_context,
  ResponsesAPIError,
)

from dataclasses import dataclass, field
import flask
import numpy as np
import onnxruntime as ort
import pandas as pd
import sqlite3
import threading
from openai import OpenAI
from feed import FeedElement
from thairath import get_news_body_from_url as get_thairath_news_body
from thairath_money import get_news_body_from_url as get_money_news_body
from common import embedding_columns
from pathlib import Path

def check_sqlite_threadsafety() -> None:
  if sqlite3.threadsafety != 3:
    raise RuntimeError(
      f'SQLite connection sharing is required (threadsafety=3); '
      f'current sqlite3.threadsafety is {sqlite3.threadsafety}.'
    )

DATABASE_PATH = './thairath_thairath.db'
EMBEDDINGS_PATH = Path('./news_embeddings.csv')
USER_MODEL_PATH = Path('./user_predictor_models/1.onnx')


@dataclass
class CachedNewsTable:
  displaying_news_list: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(
    columns=['id', 'canonical', 'name', 'isotime'],
  ))
  last_update: pd.Timestamp = field(default_factory=lambda: pd.Timestamp.now(tz='UTC'))
  mutex: threading.Lock = field(default_factory=threading.Lock)


@dataclass
class CachedEmbeddingTable:
  embedding_frame: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(
    columns=['id', *embedding_columns],
  ))
  last_update: pd.Timestamp = field(default_factory=lambda: pd.Timestamp.now(tz='UTC'))
  mutex: threading.Lock = field(default_factory=threading.Lock)


def overwrite_cached_news_from_database(
  cached_news: CachedNewsTable,
  db_connection: sqlite3.Connection,
) -> None:
  rows = db_connection.execute(
    'SELECT id, title, url, published_epoch FROM News ORDER BY published_epoch DESC, title'
  ).fetchall()
  news_from_database = pd.DataFrame(
    rows,
    columns=['id', 'name', 'canonical', 'published_epoch'],
  )
  news_from_database['isotime'] = pd.to_datetime(
    news_from_database['published_epoch'], unit='s', utc=True,
  )
  news_from_database = news_from_database[['id', 'canonical', 'name', 'isotime']]
  with cached_news.mutex:
    cached_news.displaying_news_list = news_from_database
    cached_news.last_update = pd.Timestamp.now(tz='UTC')


def refresh_cached_news_if_stale(cached_news: CachedNewsTable) -> None:
  with cached_news.mutex:
    is_stale = pd.Timestamp.now(tz='UTC') - cached_news.last_update > pd.Timedelta(minutes=1)
  if not is_stale:
    return
  with sqlite3.connect(DATABASE_PATH) as db_connection:
    overwrite_cached_news_from_database(cached_news, db_connection)


def overwrite_cached_embeddings_from_file(cached_embeddings: CachedEmbeddingTable) -> None:
  try:
    embeddings = pd.read_csv(EMBEDDINGS_PATH)
  except (FileNotFoundError, pd.errors.EmptyDataError):
    embeddings = pd.DataFrame(columns=['id', *embedding_columns])
  embeddings = embeddings.reindex(columns=['id', *embedding_columns])
  with cached_embeddings.mutex:
    cached_embeddings.embedding_frame = embeddings
    cached_embeddings.last_update = pd.Timestamp.now(tz='UTC')


def refresh_cached_embeddings_if_stale(cached_embeddings: CachedEmbeddingTable) -> None:
  with cached_embeddings.mutex:
    is_stale = pd.Timestamp.now(tz='UTC') - cached_embeddings.last_update > pd.Timedelta(minutes=1)
  if is_stale:
    overwrite_cached_embeddings_from_file(cached_embeddings)


def parse_request_timestamp(value: object) -> pd.Timestamp:
  if not isinstance(value, str):
    raise ValueError('timestamp must be an ISO 8601 string')
  timestamp = pd.Timestamp(value)
  if timestamp.tzinfo is None:
    return timestamp.tz_localize('UTC')
  return timestamp.tz_convert('UTC')


app = flask.Flask(__name__)
cached_news_table = CachedNewsTable()
cached_embedding_table = CachedEmbeddingTable()
prewarm_response_id: str | None = None
prewarm_last_update: pd.Timestamp | None = None
prewarm_mutex = threading.Lock()

with sqlite3.connect(DATABASE_PATH) as db_connection:
  overwrite_cached_news_from_database(cached_news_table, db_connection)
overwrite_cached_embeddings_from_file(cached_embedding_table)


def ensure_prewarmer_is_current(openai_client) -> ResponsesAPIError:
  global prewarm_response_id, prewarm_last_update
  refresh_cached_news_if_stale(cached_news_table)
  with prewarm_mutex:
    with cached_news_table.mutex:
      cache_updated_at = cached_news_table.last_update
      prewarm_has_same_news = prewarm_response_id is not None and prewarm_last_update == cache_updated_at
      if prewarm_has_same_news:
        return ResponsesAPIError.OK
      prewarm_error, response_id = prewarm_conversation(
        cached_news_table.displaying_news_list, openai_client, prewarm=True,
      )
      if prewarm_error == ResponsesAPIError.OK and response_id is not None:
        prewarm_response_id = response_id
        prewarm_last_update = cache_updated_at
      return prewarm_error


def get_article_body(url: str, context) -> str:
  if url.lower().startswith('https://thairath.co.th/money'):
    return get_money_news_body(url, context)
  return get_thairath_news_body(url, context)


def feed_elements_from_frame(news_frame: pd.DataFrame) -> list[FeedElement]:
  return [
    FeedElement(
      short_text=row['name'],
      uuid=str(index),
      url=row['canonical'],
      publishedTime=row['isotime'],
      feed_source='thairath',
      get_body_from_url=get_article_body,
    )
    for index, row in news_frame.iterrows()
  ]

@app.route('/feedelements')
def get_feedelements():
    refresh_cached_news_if_stale(cached_news_table)
    with cached_news_table.mutex:
      rows = cached_news_table.displaying_news_list.to_dict(orient='records')
    return [
      {
        'id': row['id'],
        'shortText': row['name'],
        'url': row['canonical'],
        'publishedTime': int(row['isotime'].timestamp()),
      }
      for row in rows
    ]
    
@app.route('/feeds', methods=['POST'])
def get_feeds():
    """
    - input:
      - Authorization: user token
      - {
        from: isotime, utc-0
        until: isotime, utc-0
      }
    - output:
      - 200 with {
        feeds: [
          {
            id: int,
            title: str,
            url: str,
            publishedTime: isotime, utc-0
            predicted_score: int,
          }
        ]
      }
    """
    """
    - get news from db
    - filter to be within query time range
      - not yet, maybe just sql epoch queries
    - look up csv to get embedded vectors
      - can cache
    - merge db with csv embedding
      - if no embedding, score is 0
    - load user's onnx model
    - predict, appends to id-train dataframe
    - write to json
    """

    request_data = flask.request.get_json(silent=True)
    if not isinstance(request_data, dict) or 'from' not in request_data or 'until' not in request_data:
      return flask.jsonify({'error': "request must include 'from' and 'until' ISO timestamps"}), 400
    try:
      from_time = parse_request_timestamp(request_data['from'])
      until_time = parse_request_timestamp(request_data['until'])
    except (TypeError, ValueError, pd.errors.ParserError):
      return flask.jsonify({'error': "'from' and 'until' must be valid ISO timestamps"}), 400
    if from_time > until_time:
      return flask.jsonify({'error': "'from' must be earlier than or equal to 'until'"}), 400

    refresh_cached_news_if_stale(cached_news_table)
    refresh_cached_embeddings_if_stale(cached_embedding_table)
    with cached_news_table.mutex:
      news_times = cached_news_table.displaying_news_list['isotime']
      news_in_range = (
        (news_times >= from_time)
        & (news_times <= until_time)
      )
      filtered_news = cached_news_table.displaying_news_list.loc[news_in_range].copy()
    with cached_embedding_table.mutex:
      embedding_frame = cached_embedding_table.embedding_frame

    db_news_with_embeddings = filtered_news.merge(
      embedding_frame,
      how='left',
      on='id',
      sort=False,
      validate='one_to_one',
    )
    db_news_with_embeddings[embedding_columns] = db_news_with_embeddings[embedding_columns].apply(
      pd.to_numeric, errors='coerce',
    )
    valid_embeddings_mask = db_news_with_embeddings[embedding_columns].notna().all(axis=1)
    db_news_with_embeddings['predicted_score'] = 0
    if USER_MODEL_PATH.is_file() and valid_embeddings_mask.any():
      try:
        model_session: ort.InferenceSession = ort.InferenceSession(
          str(USER_MODEL_PATH), providers=['CPUExecutionProvider'],
        )
        model_input_name: str = model_session.get_inputs()[0].name
        model_input: np.ndarray = db_news_with_embeddings.loc[
          valid_embeddings_mask, embedding_columns,
        ].to_numpy(dtype=np.float32)
        model_predictions: np.ndarray = np.asarray(
          model_session.run(None, {model_input_name: model_input})[0],
        ).reshape(-1)
        db_news_with_embeddings.loc[valid_embeddings_mask, 'predicted_score'] = model_predictions
      except Exception as error:
        app.logger.exception('Could not run user 1 ONNX predictor: %s', error)

    db_news_with_embeddings['predicted_score'] = db_news_with_embeddings['predicted_score'].fillna(0)
    feeds = [
      {
        'id': int(row['id']),
        'title': row['name'],
        'url': row['canonical'],
        'publishedTime': row['isotime'].isoformat(),
        'predicted_score': int(row['predicted_score']),
      }
      for row in db_news_with_embeddings.to_dict(orient='records')
    ]
    return flask.jsonify({'feeds': feeds})
    
@app.route('/scores', methods=['PATCH'])
def patch_news_preferences():
  request_data = flask.request.get_json(silent=True)
  if not isinstance(request_data, list):
    return flask.jsonify({'error': 'request body must be a list of news_id and score objects'}), 400

  score_updates: list[tuple[int, int, int]] = []
  for item in request_data:
    if not isinstance(item, dict) or 'news_id' not in item or 'score' not in item:
      return flask.jsonify({'error': 'each item must include news_id and score'}), 400
    news_id = item['news_id']
    score = item['score']
    if isinstance(news_id, bool) or not isinstance(news_id, int) or news_id <= 0:
      return flask.jsonify({'error': "each 'news_id' must be a positive integer"}), 400
    if isinstance(score, bool) or not isinstance(score, int) or score not in {-1, 0, 1}:
      return flask.jsonify({'error': "each 'score' must be one of -1, 0, or 1"}), 400
    score_updates.append((news_id, 1, score))

  try:
    with sqlite3.connect(DATABASE_PATH) as db_connection:
      existing_news_ids = {
        row[0]
        for row in db_connection.execute(
          'SELECT id FROM News WHERE id IN (' + ','.join('?' for _ in score_updates) + ')',
          [news_id for news_id, _user_id, _score in score_updates],
        ).fetchall()
      } if score_updates else set()
      requested_news_ids = {news_id for news_id, _user_id, _score in score_updates}
      if requested_news_ids - existing_news_ids:
        return flask.jsonify({'error': 'one or more news_id values were not found'}), 404
      db_connection.executemany(
        '''
        INSERT INTO UserNewsPreference (news_id, user_id, score)
        VALUES (?, ?, ?)
        ON CONFLICT(news_id, user_id) DO UPDATE SET score = excluded.score
        ''',
        score_updates,
      )
  except sqlite3.Error as error:
    app.logger.exception('Could not save news preference: %s', error)
    return flask.jsonify({'error': 'could not save news preference'}), 500

  return flask.jsonify([
    {'news_id': news_id, 'score': score}
    for news_id, _user_id, score in score_updates
  ])

@app.route('/summary', methods=['POST'])
def get_summary():
  """
  - input:
    - Authorization: user token, for now just user id
    - {
      query: str,
      selectingNewsId: int | None
    }
  - output:
  - 200 with {
      summary: str
    }
    
  """
  #tf does this thing return when invalid json
  object_from_request = flask.request.get_json(cache=False)
  if not isinstance(object_from_request, dict) or not isinstance(object_from_request.get('query'), str):
    return flask.jsonify({'error': 'query must be a string'}), 400

  openai_client = OpenAI()
  user_id = 1
  now = pd.Timestamp.now(tz='UTC')
  current_time = now.isoformat()
  with sqlite3.connect(DATABASE_PATH) as db_connection:
    row = db_connection.execute(
      'SELECT response_id, last_access_epoch FROM UserLLMConversation WHERE user_id = ?',
      (user_id,),
    ).fetchone()
  conversation_is_fresh = (
    row is not None
    and row[0] is not None
    and row[1] is not None
    and now.timestamp() - float(row[1]) <= 120
  )
  previous_response_id = row[0] if conversation_is_fresh else None

  if previous_response_id is None:
    print("Prewarming conversation...")
    context_error = ensure_prewarmer_is_current(openai_client)
    if context_error != ResponsesAPIError.OK:
      return flask.jsonify({'error': context_error.name}), 500
    with prewarm_mutex:
      previous_response_id = prewarm_response_id
    if previous_response_id is None:
      return flask.jsonify({'error': 'news context is not available'}), 500

  query = object_from_request['query']

  with cached_news_table.mutex:
    selection_error, selected_urls, selection_response_id = select_relevant_news_ids_from_context(
      cached_news_table.displaying_news_list,
      client=openai_client,
      query=query,
      previous_response_id=previous_response_id,
      current_time=current_time,
      store=True,
    )
    if selection_error != ResponsesAPIError.OK or selection_response_id is None:
      return flask.jsonify({'error': selection_error.name}), 502
    #oh yea don't forget to cache news bodies and escape html so thairath isn't ddos'ed
    selected_news = feed_elements_from_frame(cached_news_table.displaying_news_list)

  summary_error, summary, response_id = request_selected_news_bodies(
    selected_news,
    selected_urls,
    client=openai_client,
    query=query,
    previous_response_id=selection_response_id,
    current_time=current_time,
    store=True,
  )
  if summary_error != ResponsesAPIError.OK or response_id is None:
    return flask.jsonify({'error': summary_error.name}), 502

  try:
    with sqlite3.connect(DATABASE_PATH) as db_connection:
      db_connection.execute(
        '''
        INSERT INTO UserLLMConversation (user_id, last_access_epoch, response_id)
        VALUES (?, ?, ?)
        ON CONFLICT(user_id) DO UPDATE SET
          last_access_epoch = excluded.last_access_epoch,
          response_id = excluded.response_id
        ''',
        (user_id, now.timestamp(), response_id),
      )
  except sqlite3.Error as error:
    app.logger.exception('Could not save user conversation response ID: %s', error)

  return flask.jsonify({'summary': summary})
