from typing import Callable, Any
from zoneinfo import ZoneInfo
import datetime

import pandas as pd
import numpy as np
from blessed import Terminal

from feed import FeedElement, NewsFetchError
from fetchers.thairath import fetch_news, request_news_page
from fetchers.thairath_money import fetch_news as fetch_thairath_money_news
from openai_tasks import (
  EmbeddingError,
  add_news_embeddings, 
  predict_scores_for_fetched_news,
  select_relevant_news_ids,
  request_selected_news_bodies,
  ResponsesAPIError,
)
from ui import get_fetch_until, repl_loop
from common import clamp, embedding_columns
from csv_io import save_news_csv, dataframe_from_csv

if __name__ == "__main__":
  term = Terminal()
  print(term.clear, end='')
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
      'user_validated_score': False,
    }
    for news in raw_news_list
  ])
  print("Getting embedding vectors of news titles...")
  embedding_error, displaying_news_list = add_news_embeddings(displaying_news_list, embedding_columns)
  if embedding_error != EmbeddingError.OK:
    print(term.white_on_red(f'Embedding request failed: {embedding_error.name}'))
    raise SystemExit(1)
  print("Training preference predictor...")  
  try:
    predict_scores_for_fetched_news("./news.csv", displaying_news_list, dataframe_from_csv, embedding_columns)
  except FileNotFoundError:
    print(term.white_on_orange("No ./news.csv, defaulting all news to be neutral..."))
  except Exception as e:
    print(term.white_on_orange(e, "\ndefaulting all news to be neutral..."))
    
  displaying_news_list = displaying_news_list.sort_values(
    by=['isotime', 'score'],
    ascending=[False, False],
    kind='stable',
  )
  candidate_news_list = displaying_news_list.copy()
  print("Getting user summary query...")
  response_lines: list[str] = []

  def update_summary(query: str) -> list[str]:
    current_time = datetime.datetime.now().astimezone().isoformat()
    selection_error, selected_urls = select_relevant_news_ids(
      candidate_news_list, query=query, current_time=current_time,
    )
    if selection_error != ResponsesAPIError.OK:
      return [f'News selection failed: {selection_error.name}']
    body_error, response_text = request_selected_news_bodies(
      raw_news_list, selected_urls, query=query, current_time=current_time,
    )
    if body_error != ResponsesAPIError.OK:
      return [f'Article summary failed: {body_error.name}']
    return response_text.splitlines()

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
      on_query_submit=update_summary,
    )
