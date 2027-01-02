from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable

import pandas as pd
import requests

GetBodyFromUrl = Callable[[str, Any], str]


def empty_body_from_url(url: str, context: Any) -> str:
  return ''


@dataclass
class FeedElement:
  short_text: str
  uuid: str
  url: str
  publishedTime: pd.Timestamp
  feed_source: str
  get_body_from_url: GetBodyFromUrl = empty_body_from_url
  get_body_context: Any = None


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


def get_response_body_from_request(
  url: str,
  request_response: Callable[[str], requests.Response],
  max_response_bytes: int,
) -> tuple[NewsFetchError, str]:
  """Fetch and decode one page, enforcing a byte limit."""
  try:
    response = request_response(url)
    if response.status_code != 200:
      return NewsFetchError.HTTP_STATUS_NOT_OK, ''
    body = bytearray()
    for chunk in response.iter_content(chunk_size=1024):
      if chunk:
        body.extend(chunk)
        if len(body) > max_response_bytes:
          return NewsFetchError.RESPONSE_TOO_LARGE, ''
    return NewsFetchError.OK, body.decode('utf-8')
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
