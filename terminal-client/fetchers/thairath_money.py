import datetime
import json
import uuid
from typing import Any, Callable

import bs4
import pandas as pd
import requests

from feed import FeedElement, NewsFetchError, get_response_body_from_request
from fetchers.thairath import request_news_page

THAIRATH_MONEY_FEED_SOURCE: str = 'thairath-money'
THAIRATH_MONEY_API_URL: str = (
  'https://api.thairath.co.th/tr-api/v1.1/thairath-online/load-more'
  '?path=money%2Flatest&key=archive&ts='
)
UTC_TIMEZONE: datetime.timezone = datetime.timezone.utc
MILLISECONDS_PER_DAY: int = 86_400_000


def get_news_body_from_url(url: str, context: Any) -> str:
  response: requests.Response = request_news_page(url)
  response.raise_for_status()
  soup: bs4.BeautifulSoup = bs4.BeautifulSoup(response.text, 'html.parser')
  paragraphs: list[bs4.PageElement] = soup.find_all('div', class_='article-paragraph')
  return '\n'.join(paragraph.get_text(' ', strip=True) for paragraph in paragraphs)


def response_body_to_json(body: str) -> tuple[NewsFetchError, dict[str, Any] | None]:
  try:
    response_json: Any = json.loads(body)
  except json.JSONDecodeError:
    return NewsFetchError.JSON_DECODE_ERROR, None
  if not isinstance(response_json, dict):
    return NewsFetchError.UNEXPECTED_JSON_STRUCTURE, None
  return NewsFetchError.OK, response_json


def extract_items_from_json(
  response_json: dict[str, Any],
) -> tuple[NewsFetchError, list[dict[str, Any]]]:
  try:
    items: Any = response_json['items']['contents'][0]['items']
  except (KeyError, IndexError, TypeError):
    return NewsFetchError.UNEXPECTED_JSON_STRUCTURE, []
  if not isinstance(items, list):
    return NewsFetchError.UNEXPECTED_JSON_STRUCTURE, []
  return NewsFetchError.OK, [item for item in items if isinstance(item, dict)]


def item_to_feed_element(item: dict[str, Any]) -> FeedElement | None:
  title: Any = item.get('title')
  article_url: Any = item.get('canonical')
  published: Any = item.get('publishTime')
  if not isinstance(title, str) or not title.strip():
    return None
  if not isinstance(article_url, str) or not article_url.strip():
    return None
  if not isinstance(published, str) or not published.strip():
    return None
  try:
    timestamp: datetime.datetime = datetime.datetime.fromisoformat(published)
    published_time: pd.Timestamp = pd.Timestamp(timestamp)
    if published_time.tzinfo is None:
      published_time = published_time.tz_localize(UTC_TIMEZONE)
    else:
      published_time = published_time.tz_convert(UTC_TIMEZONE)
  except (ValueError, OverflowError):
    return None
  return FeedElement(
    short_text=title.strip(),
    uuid=str(uuid.uuid4()),
    url=article_url.strip(),
    publishedTime=published_time,
    feed_source=THAIRATH_MONEY_FEED_SOURCE,
    get_body_from_url=get_news_body_from_url,
  )


def page_json_to_feed_elements(
  response_json: dict[str, Any],
) -> tuple[NewsFetchError, list[FeedElement]]:
  error: NewsFetchError
  items: list[dict[str, Any]]
  error, items = extract_items_from_json(response_json)
  if error != NewsFetchError.OK:
    return error, []
  elements: list[FeedElement] = []
  for item in items:
    element: FeedElement | None = item_to_feed_element(item)
    if element is not None:
      elements.append(element)
  return NewsFetchError.OK, elements


def fetch_news(
  fetch_until: pd.Timestamp,
  current_time: pd.Timestamp,
  request_response: Callable[[str], requests.Response] = request_news_page,
  max_response_bytes: int = 1024 * 1024,
) -> tuple[NewsFetchError, list[FeedElement]]:
  cutoff: pd.Timestamp = pd.Timestamp(fetch_until)
  if cutoff.tzinfo is None:
    cutoff = cutoff.tz_localize(UTC_TIMEZONE)
  else:
    cutoff = cutoff.tz_convert(UTC_TIMEZONE)
  cursor_time: pd.Timestamp = pd.Timestamp(current_time) + pd.Timedelta(days=1)
  if cursor_time.tzinfo is None:
    cursor_time = cursor_time.tz_localize(UTC_TIMEZONE)
  else:
    cursor_time = cursor_time.tz_convert(UTC_TIMEZONE)
  cursor_time = cursor_time.normalize()

  fetched: list[FeedElement] = []
  while cursor_time >= cutoff.normalize():
    cursor_ms: int = int(cursor_time.timestamp() * 1000)
    page_url: str = f'{THAIRATH_MONEY_API_URL}{cursor_ms}'
    error: NewsFetchError
    body: str
    error, body = get_response_body_from_request(page_url, request_response, max_response_bytes)
    if error != NewsFetchError.OK:
      return error, fetched

    response_json: dict[str, Any] | None
    error, response_json = response_body_to_json(body)
    if error != NewsFetchError.OK or response_json is None:
      return error, fetched

    page: list[FeedElement]
    error, page = page_json_to_feed_elements(response_json)
    if error != NewsFetchError.OK:
      return error, fetched
    if not page:
      return NewsFetchError.OK, fetched

    oldest_news_time: pd.Timestamp = min(element.publishedTime for element in page)
    for item in page:
      if item.publishedTime < cutoff:
        continue
      duplicate_title: bool = any(
        fetched_item.short_text == item.short_text
        for fetched_item in fetched
      )
      if not duplicate_title:
        fetched.append(item)

    if oldest_news_time < cutoff:
      return NewsFetchError.OK, fetched
    cursor_time -= pd.Timedelta(days=1)

  return NewsFetchError.OK, fetched
