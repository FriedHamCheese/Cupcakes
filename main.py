from typing import Callable, Any
from zoneinfo import ZoneInfo
import datetime
import sqlite3

from openai import OpenAI
import pandas as pd
import numpy as np
from blessed import Terminal

from feed import FeedElement, NewsFetchError
from fetchers.thairath import fetch_news, request_news_page
from fetchers.thairath_money import fetch_news as fetch_thairath_money_news
from openai_tasks import (
  EmbeddingError,
  add_missing_news_embeddings,
  select_relevant_news_ids,
  select_relevant_news_ids_from_context,
  request_selected_news_bodies,
  ResponsesAPIError,
)
from ui import get_fetch_until, repl_loop
from common import clamp, embedding_columns
from csv_io import save_news_csv, dataframe_from_csv
from sql_tasks import insert_new_news_id, load_user_preference, save_user_preference


def update_summary(
  query: str,
  candidate_news_list: pd.DataFrame,
  raw_news_list: list[FeedElement],
  client: OpenAI,
  news_context_response_id: str,
  previous_response_id: list[str | None],
) -> list[str]:
  current_time = datetime.datetime.now().astimezone().isoformat()
  selection_error, selected_urls, selection_response_id = select_relevant_news_ids_from_context(
    candidate_news_list, client=client, query=query,
    previous_response_id=previous_response_id[0] or news_context_response_id,
    store=True, current_time=current_time,
  )
  if selection_error != ResponsesAPIError.OK:
    return [f'News selection failed: {selection_error.name}']
  body_error, response_text, body_response_id = request_selected_news_bodies(
    raw_news_list, selected_urls, client=client, query=query,
    previous_response_id=selection_response_id, store=True,
  )
  if body_error != ResponsesAPIError.OK:
    previous_response_id[0] = selection_response_id
    return [f'Article summary failed: {body_error.name}']
  previous_response_id[0] = body_response_id
  return response_text.splitlines()


def save_news_sql_state(news: pd.DataFrame, db_connection: sqlite3.Connection) -> None:
  insert_new_news_id(news, db_connection)
  save_user_preference(news, user_id=1, db_connection=db_connection)

if __name__ == "__main__":
  term = Terminal()
  print(term.clear, end='')
  db_connection: sqlite3.Connection = sqlite3.connect("cupcakes.db")
  DB_CONCURRENCY_ON_SINGLE_CONNECTION = 3
  if sqlite3.threadsafety != DB_CONCURRENCY_ON_SINGLE_CONNECTION:
    #idk
    raise "sqlite3 does not have concurrency protection."
  
  fetch_until_datetime: datetime.datetime = get_fetch_until(term)
  fetch_until: pd.Timestamp = pd.Timestamp(fetch_until_datetime)
  
  raw_news_list: list[FeedElement] = []
  urls: list[str] = [
    'https://www.thairath.co.th/news/society/all-latest',
    'https://www.thairath.co.th/news/politic/all-latest',
    'https://www.thairath.co.th/news/crime/all-latest',
    'https://www.thairath.co.th/news/local/all-latest',
    #don't have /all-latest
    #'https://www.thairath.co.th/news/royal/all-latest',
    #'https://www.thairath.co.th/news/governmentpolicy/all-latest',
    'https://www.thairath.co.th/news/foreign/all-latest',
    'https://www.thairath.co.th/news/auto/all-latest'
    #pretty much thairath money but without the +1 day offset
    #https://api.thairath.co.th/tr-api/v1.1/thairath-online/load-more?path=futureperfect/articles&key=latest&ts=1797629820000
  ]
  
  for url in urls:
    print("Fetching from", url)
    fetch_error, news_from_url = fetch_news(
      url=url,
      fetch_until=fetch_until,
      request_response=request_news_page,
      max_response_bytes=1024*1024
    )
    if fetch_error != NewsFetchError.OK:
      print(term.white_on_red(f'News fetch failed: {fetch_error.name}'))
    raw_news_list.extend(news_from_url)

  current_time: pd.Timestamp = pd.Timestamp.now(tz='UTC')
  print('Fetching from Thairath Money')
  money_fetch_error: NewsFetchError
  money_news: list[FeedElement]
  money_fetch_error, money_news = fetch_thairath_money_news(
    fetch_until=fetch_until,
    current_time=current_time,
    request_response=request_news_page,
    max_response_bytes=1024 * 1024,
  )
  if money_fetch_error != NewsFetchError.OK:
    print(term.white_on_red(f'Thairath Money fetch failed: {money_fetch_error.name}'))
  raw_news_list.extend(money_news)

  displaying_news_list = pd.DataFrame([
    {
      'canonical': news.url,
      'name': news.short_text,
      'score': 0,
      'isotime': news.publishedTime,
      'user_validated_score': 0,
    }
    for news in raw_news_list
  ])
  try:
    stored_news = dataframe_from_csv('./news.csv')
  except FileNotFoundError:
    stored_news = pd.DataFrame(columns=['name', *embedding_columns])
  print("Getting cached and missing embedding vectors...")
  embedding_error, displaying_news_list = add_missing_news_embeddings(
    displaying_news_list, stored_news, embedding_columns,
  )
  if embedding_error != EmbeddingError.OK:
    print(term.white_on_red('Some news embeddings are still missing after lookup and embedding.'))
    raise SystemExit(1)
  print("Loading user preference scores...")
  user_preferences = load_user_preference(user_id=1, db_connection=db_connection)
  user_scores = user_preferences.set_index('name')['score']
  displaying_news_list['score'] = displaying_news_list['name'].map(user_scores).fillna(0).astype('int64')
    
  displaying_news_list = displaying_news_list.sort_values(
    by=['isotime', 'score'],
    ascending=[False, False],
    kind='stable',
  )  
  candidate_news_list = displaying_news_list.copy()
  client = OpenAI()
  news_context_error, news_context_response_id = select_relevant_news_ids(
    candidate_news_list, client=client,
  )
  if news_context_error != ResponsesAPIError.OK or news_context_response_id is None:
    print(term.white_on_red(f'News context setup failed: {news_context_error.name}'))
    raise SystemExit(1)
  previous_response_id: list[str | None] = [None]
  print("Getting user summary query...")
  response_lines: list[str] = []

  # Canonical URLs are only used for the Responses API lookup, not saved in news.csv.
  displaying_news_list = displaying_news_list.drop(columns=['canonical'])
  
  with term.cbreak():
    frames_per_second = 2000
    repl_loop(
      term, 
      displaying_news_list, 
      lambda term : term.inkey(timeout=1/frames_per_second), 
      save_news_csv,
      dataframe_from_csv,
      on_query_submit=lambda query: update_summary(
        query, candidate_news_list, raw_news_list, client,
        news_context_response_id, previous_response_id,
      ),
      save_user_preference=lambda news: save_news_sql_state(news, db_connection),
    )
