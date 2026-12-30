from openai_tasks import (
  prewarm_conversation,
  request_selected_news_bodies,
  select_relevant_news_ids_from_context,
  ResponsesAPIError,
)

from dataclasses import dataclass, field
import flask
import pandas as pd
import sqlite3
import threading
from openai import OpenAI
from feed import FeedElement
from thairath import get_news_body_from_url as get_thairath_news_body
from thairath_money import get_news_body_from_url as get_money_news_body

def check_sqlite_threadsafety() -> None:
  if sqlite3.threadsafety != 3:
    raise RuntimeError(
      f'SQLite connection sharing is required (threadsafety=3); '
      f'current sqlite3.threadsafety is {sqlite3.threadsafety}.'
    )

DATABASE_PATH = './thairath_thairath.db'


@dataclass
class CachedNewsTable:
  displaying_news_list: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(
    columns=['canonical', 'name', 'isotime'],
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
  news_from_database = news_from_database[['canonical', 'name', 'isotime']]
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


app = flask.Flask(__name__)
cached_news_table = CachedNewsTable()
prewarm_response_id: str | None = None
prewarm_last_update: pd.Timestamp | None = None
prewarm_mutex = threading.Lock()

with sqlite3.connect(DATABASE_PATH) as db_connection:
  overwrite_cached_news_from_database(cached_news_table, db_connection)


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
    
@app.route('/feeds')
def get_feeds():
    refresh_cached_news_if_stale(cached_news_table)
    with cached_news_table.mutex:
      rows = cached_news_table.displaying_news_list.to_dict(orient='records')
    return [
      {
        'shortText': row['name'],
        'url': row['canonical'],
        'publishedTime': int(row['isotime'].timestamp()),
      }
      for row in rows
    ]
    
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
    and now.timestamp() - float(row[1]) <= 30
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
