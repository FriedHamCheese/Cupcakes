import datetime
import json
import uuid
from zoneinfo import ZoneInfo
from typing import Any, Callable

import bs4
import certifi
import pandas as pd
import requests

from feed import (
  FeedElement,
  NewsFetchError,
  get_response_body_from_request,
)

THAIRATH_FEED_SOURCE: str = 'thairath'
THAIRATH_PUBLISHTIME_TIMEZONE = ZoneInfo("Asia/Bangkok")

def request_news_page(url: str) -> requests.Response:
  return requests.get(
    url,
    headers={"user-agent": "Chrome/158.0.0.0 (Windows NT 10.0; Win64; x64)"},
    timeout=2.0,
    verify=certifi.where(),
    stream=True,
  )


def fetch_news_body(url: str) -> str:
  response: requests.Response = request_news_page(url)
  response.raise_for_status()
  article: bs4.PageElement | None = bs4.BeautifulSoup(response.text, 'html.parser').find(
    'div', class_='__item_article-content'
  )
  if article is None:
    return ''
  return article.get_text(' ', strip=True)


def get_news_body_from_url(url: str, context: Any) -> str:
  return fetch_news_body(url)


def extract_news_json_from_page(body: str) -> dict[str, Any] | None:
  html_doc: bs4.BeautifulSoup = bs4.BeautifulSoup(body, 'html.parser')
  section: bs4.PageElement | None = html_doc.find('script', id='__NEXT_DATA__')
  if section is None:
    return None
  if not section.contents:
    return None
  content: bs4.PageElement = section.contents[0]
  if not isinstance(content, bs4.element.NavigableString):
    return None
  try:
    parsed: Any = json.loads(str(content))
  except json.JSONDecodeError:
    return None
  return parsed if isinstance(parsed, dict) else None


def page_to_feed_elements(
  body: str,
  extract_json: Callable[[str], dict[str, Any] | None] = extract_news_json_from_page,
) -> tuple[NewsFetchError, list[FeedElement]]:
  page_json: dict[str, Any] | None = extract_json(body)
  if page_json is None:
    return NewsFetchError.INVALID_JSON_SECTION, []
  try:
    items: Any = page_json['props']['initialState']['common']['data']['items']
  except (KeyError, TypeError):
    return NewsFetchError.UNEXPECTED_JSON_STRUCTURE, []
  if not isinstance(items, list):
    return NewsFetchError.UNEXPECTED_JSON_STRUCTURE, []

  result: list[FeedElement] = []
  for item in items:
    if not isinstance(item, dict):
      continue
    title: Any = item.get('title')
    article_url: Any = item.get('canonical')
    published: Any = item.get('publishTime')
    if not isinstance(title, str) or not title.strip():
      continue
    if not isinstance(article_url, str) or not article_url.strip():
      continue
    if not isinstance(published, str) or not published.strip():
      continue
    try:
      #Note to self: thairath has iso format with utc offset in string
      timestamp: datetime.datetime = datetime.datetime.fromisoformat(published)
      published_time: pd.Timestamp = pd.Timestamp(timestamp)
    except (ValueError, OverflowError):
      continue
    result.append(FeedElement(
      short_text=title.strip(), uuid=str(uuid.uuid4()), url=article_url.strip(),
      publishedTime=published_time, feed_source=THAIRATH_FEED_SOURCE,
      get_body_from_url=get_news_body_from_url,
    ))
  return NewsFetchError.OK, result


def fetch_news(
  url: str,
  fetch_until: pd.Timestamp,
  request_response: Callable[[str], requests.Response] = request_news_page,
  max_response_bytes: int = 1024 * 1024,
  parse_response: Callable[[str], tuple[NewsFetchError, list[FeedElement]]] = page_to_feed_elements,
) -> tuple[NewsFetchError, list[FeedElement]]:
  page_id: int = 1
  fetched: list[FeedElement] = []
  cutoff: pd.Timestamp = pd.Timestamp(fetch_until)
  stop: bool = False
  while not stop:
    error: NewsFetchError
    body: str
    error, body = get_response_body_from_request(
      f'{url}?page={page_id}', request_response, max_response_bytes,
    )
    if error != NewsFetchError.OK:
      return error, fetched
    page: list[FeedElement]
    error, page = parse_response(body)
    if error != NewsFetchError.OK:
      return error, fetched
    if not page:
      break
    for item in page:
      print(item, cutoff)
      news_before_cutoff: bool = item.publishedTime < cutoff
      if news_before_cutoff:
        stop = True
        break
      item_title: str = item.short_text

      def has_matching_title(fetched_item: FeedElement) -> bool:
        fetched_title: str = fetched_item.short_text
        return fetched_title == item_title

      duplicate_title: bool = any(has_matching_title(fetched_item) for fetched_item in fetched)
      if not duplicate_title:
        fetched.append(item)
    page_id += 1
  return NewsFetchError.OK, fetched
