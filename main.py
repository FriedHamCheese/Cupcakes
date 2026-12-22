from typing import Callable, Any
from zoneinfo import ZoneInfo
import datetime

import pandas as pd
from blessed import Terminal

from news_fetch import (
  NewsElement,
  NewsFetchError,
  EmbeddingError,
  news_fetch,
  request_news_page, 
  page_to_news_json_list, 
  add_news_embeddings, 
  predict_scores_for_fetched_news,
  select_relevant_news_ids,
  request_selected_news_bodies,
  ResponsesAPIError,
)
from ui import get_fetch_until, repl_loop
from common import clamp, embedding_columns
from csv_io import save_news_csv, dataframe_from_csv

def add_datetime_to_news(news_list: list[NewsElement]) -> None:
  for news in news_list:
    timestamp = pd.to_datetime(news['publishTime'].strip(), errors='coerce', utc=True)
    news['isotime'] = timestamp.tz_convert('Asia/Bangkok') if pd.notna(timestamp) else pd.NaT

if __name__ == "__main__":
  term = Terminal()
  print(term.clear, end='')
  fetch_until: datetime.datetime = get_fetch_until(term)
  
  raw_news_list: list[NewsElement] = []
  urls: list[str] = [
    'https://www.thairath.co.th/news/society/all-latest',
    'https://www.thairath.co.th/news/politic/all-latest',
    'https://www.thairath.co.th/news/crime/all-latest',
    'https://www.thairath.co.th/news/local/all-latest',
  ]
  
  for url in urls:
    print("Fetching from", url)
    fetch_error, news_from_url = news_fetch(
      url=url,
      fetch_until=fetch_until,
      request_response=request_news_page,
      parse_response=page_to_news_json_list,
      max_response_bytes=1024*1024
    )
    if fetch_error != NewsFetchError.OK:
      print(term.white_on_red(f'News fetch failed: {fetch_error.name}'))
    raw_news_list.extend(news_from_url)

  add_datetime_to_news(raw_news_list)
  displaying_news_list = pd.DataFrame([
    {
      'canonical': news['canonical'],
      'name': news['title'].strip(),
      'publishTime': news['publishTime'],
      'score': 0,
      'isotime': news['isotime'],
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
  print("Getting user summary query...")
  user_preference = 'Get today\'s E20 gas price and gold bar buy/sell prices'
  current_time = datetime.datetime.now().astimezone().isoformat()
  response_lines: list[str] = []
  responses_error, selected_news_urls = select_relevant_news_ids(
    displaying_news_list,
    query=user_preference,
    current_time=current_time,
  )
  if responses_error == ResponsesAPIError.OK:
    print('Selected news URLs:', selected_news_urls)
    body_error, response_text = request_selected_news_bodies(
      raw_news_list,
      selected_news_urls,
      query=user_preference,
      current_time=current_time,
    )
    if body_error == ResponsesAPIError.OK:
      print(response_text)
      response_lines = response_text.splitlines()
    else:
      print(term.white_on_red(f'Article body Responses API request failed: {body_error.name}'))
  else:
    print(term.white_on_red(f'News selection Responses API request failed: {responses_error.name}'))

  # Canonical URLs are only used for the Responses API lookup, not saved in news.csv.
  displaying_news_list = displaying_news_list.drop(columns=['canonical', 'publishTime'])
  
  with term.cbreak():
    frames_per_second = 2000
    repl_loop(
      term, 
      displaying_news_list, 
      lambda term : term.inkey(timeout=0.1), 
      save_news_csv,
      dataframe_from_csv,
      side_lines=response_lines,
    )
