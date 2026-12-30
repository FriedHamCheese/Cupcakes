import sqlite3
import time

import pandas as pd

from thairath import fetch_news
from thairath_money import fetch_news as fetch_thairath_money_news
from feed import FeedElement, NewsFetchError


DATABASE_PATH = './thairath_thairath.db'
FETCH_INTERVAL_SECONDS = 60
MAX_RESPONSE_BYTES = 1024 * 1024
NEWS_URLS = [
  'https://www.thairath.co.th/news/society/all-latest',
  'https://www.thairath.co.th/news/politic/all-latest',
  'https://www.thairath.co.th/news/crime/all-latest',
  'https://www.thairath.co.th/news/local/all-latest',
  'https://www.thairath.co.th/news/foreign/all-latest',
  'https://www.thairath.co.th/news/auto/all-latest',
]


def check_sqlite_threadsafety() -> None:
  if sqlite3.threadsafety != 3:
    raise RuntimeError(
      f'SQLite connection sharing is required (threadsafety=3); '
      f'current sqlite3.threadsafety is {sqlite3.threadsafety}.'
    )


def get_fetch_until(db_connection: sqlite3.Connection) -> pd.Timestamp:
  row = db_connection.execute('SELECT MAX(published_epoch) FROM News').fetchone()
  last_published_epoch = row[0] if row is not None else None
  if last_published_epoch is None:
    return pd.Timestamp.now(tz='UTC')
  return pd.Timestamp.fromtimestamp(float(last_published_epoch), tz='UTC') + pd.Timedelta(microseconds=1)


def fetch_current_news(db_connection: sqlite3.Connection) -> None:
  current_time = pd.Timestamp.now(tz='UTC')
  fetch_until = get_fetch_until(db_connection)
  feeds: list[FeedElement] = []

  for url in NEWS_URLS:
    fetch_error, fetched_feeds = fetch_news(
      url,
      fetch_until,
      max_response_bytes=MAX_RESPONSE_BYTES,
    )
    if fetch_error != NewsFetchError.OK:
      print(url, fetch_error)
    feeds.extend(fetched_feeds)

  money_error, money_feeds = fetch_thairath_money_news(
    fetch_until=fetch_until,
    current_time=current_time,
    max_response_bytes=MAX_RESPONSE_BYTES,
  )
  if money_error != NewsFetchError.OK:
    print('Thairath Money', money_error)
  feeds.extend(money_feeds)

  insert_parameters = [
    (feed.short_text, feed.url, feed.publishedTime.timestamp())
    for feed in feeds
  ]
  if not insert_parameters:
    return
  print(f"Fetched candidates at {current_time}:")
  for feed in insert_parameters:
    print(feed) 

  try:
    db_connection.executemany(
      '''
      INSERT INTO News (title, url, published_epoch)
      VALUES (?, ?, ?)
      ON CONFLICT(title) DO UPDATE SET
        url = excluded.url,
        published_epoch = excluded.published_epoch
      ''',
      insert_parameters,
    )
    db_connection.commit()
  except sqlite3.Error as error:
    db_connection.rollback()
    print(f'News insert failed: {error}')


def main() -> None:
  print(f"Running Thairath news fetcher, writes to {DATABASE_PATH}.")
  check_sqlite_threadsafety()
  db_connection = sqlite3.connect(DATABASE_PATH)
  last_run_time = 0.0
  while True:
    current_time = time.monotonic()
    if current_time - last_run_time >= FETCH_INTERVAL_SECONDS:
      try:
        fetch_current_news(db_connection)
      except Exception as error:
        print(f'News fetch cycle failed: {error}')
      last_run_time = time.monotonic()
    time.sleep(1)


if __name__ == '__main__':
  main()
