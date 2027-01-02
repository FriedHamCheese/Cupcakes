import datetime
import unittest
from typing import Any

import requests

from news_fetch import (
  NewsFetchError,
  extract_news_json_from_page,
  page_to_news_json_list,
  news_fetch,
)


class TestExtractNewsJsonFromPage(unittest.TestCase):
  def test_extracts_json_object_from_script(self):
    body = '<html><script id="__NEXT_DATA__">{"props":{"value":1}}</script></html>'

    extracted = extract_news_json_from_page(body)

    self.assertEqual(extracted, {'props': {'value': 1}})

  def test_returns_none_when_script_section_is_missing(self):
    body = '<html><script id="other">{"props":{}}</script></html>'

    self.assertIsNone(extract_news_json_from_page(body))

  def test_returns_none_when_script_content_is_html_tag(self):
    body = '<html><script id="__NEXT_DATA__"><span>not text</span></script></html>'

    self.assertIsNone(extract_news_json_from_page(body))

  def test_returns_none_for_broken_json(self):
    body = '<html><script id="__NEXT_DATA__">{"props":</script></html>'

    self.assertIsNone(extract_news_json_from_page(body))

  def test_returns_none_when_json_is_not_an_object(self):
    body = '<html><script id="__NEXT_DATA__">[1, 2, 3]</script></html>'

    self.assertIsNone(extract_news_json_from_page(body))


class TestPageToNewsJsonList(unittest.TestCase):
  def test_extracts_compatible_news_from_nested_json(self):
    news_items = [
      {
        'id': index,
        'title': f'Story {index}',
        'publishTime': f'2026-01-0{index}T12:00:00+07:00',
        'isotime': f'2026-01-0{index}T12:00:00+07:00',
      }
      for index in range(1, 5)
    ]
    page_json = {'props': {'initialState': {'common': {'data': {'items': news_items}}}}}

    error, parsed_news = page_to_news_json_list('ignored body', lambda _: page_json)

    self.assertEqual(error, NewsFetchError.OK)
    self.assertEqual(parsed_news, news_items)

  def test_returns_invalid_json_section_when_extractor_returns_none(self):
    error, parsed_news = page_to_news_json_list('ignored body', lambda _: None)

    self.assertEqual(error, NewsFetchError.INVALID_JSON_SECTION)
    self.assertEqual(parsed_news, [])

  def test_returns_unexpected_structure_when_items_path_is_missing(self):
    error, parsed_news = page_to_news_json_list('ignored body', lambda _: {'props': {}})

    self.assertEqual(error, NewsFetchError.UNEXPECTED_JSON_STRUCTURE)
    self.assertEqual(parsed_news, [])

  def test_filters_incompatible_news_items(self):
    compatible_news = {
      'id': 1,
      'title': 'Compatible story',
      'publishTime': '2026-01-02T12:00:00+07:00',
    }
    incompatible_news = [
      {'id': '2', 'title': 'String ID', 'publishTime': '2026-01-02T12:00:00+07:00'},
      {'id': 0, 'title': 'Nonpositive ID', 'publishTime': '2026-01-02T12:00:00+07:00'},
    ]
    page_json = {
      'props': {'initialState': {'common': {'data': {'items': [compatible_news, *incompatible_news]}}}}
    }

    error, parsed_news = page_to_news_json_list('ignored body', lambda _: page_json)

    self.assertEqual(error, NewsFetchError.OK)
    self.assertEqual(parsed_news, [compatible_news])


class TestNewsFetch(unittest.TestCase):
  def fetch_from_pages(self, pages, *, response_overrides=None, parse_errors=None, max_response_bytes=1024):
    requested_page = 0
    response_overrides = response_overrides or {}
    parse_errors = parse_errors or {}

    def request_response(url: str) -> requests.Response:
      nonlocal requested_page
      requested_page += 1
      if requested_page in response_overrides:
        override = response_overrides[requested_page]
        if isinstance(override, Exception):
          raise override
        return override
      response = requests.Response()
      response.status_code = 200
      response.iter_content = lambda chunk_size: iter([str(requested_page - 1).encode('utf-8')])
      return response

    def parse_response(body: str) -> tuple[NewsFetchError, list[dict[str, Any]]]:
      page_index = int(body)
      if page_index + 1 in parse_errors:
        return parse_errors[page_index + 1], []
      return NewsFetchError.OK, pages[page_index]

    return news_fetch(
      url='https://example.test/news',
      fetch_until=datetime.datetime.fromisoformat('2026-01-01T00:00:00+07:00'),
      request_response=request_response,
      parse_response=parse_response,
      max_response_bytes=max_response_bytes,
    )

  def make_news(self, count, start_id=1):
    return [
      {'id': start_id + index, 'title': f'Story {start_id + index}',
       'publishTime': f'2026-01-{index + 2:02d}T12:00:00+07:00'}
      for index in range(count)
    ]

  def test_fetches_compatible_news_from_typical_pages(self):
    page_news = self.make_news(4)
    page_news.append({'id': 5, 'title': 'Oldest story', 'publishTime': '2025-12-31T12:00:00+07:00'})

    error, fetched_news = self.fetch_from_pages([page_news, []])

    self.assertEqual(error, NewsFetchError.OK)
    self.assertEqual(fetched_news, page_news[:4])

  def test_requests_correct_url_for_each_page(self):
    requested_urls = []

    def request_response(url: str) -> requests.Response:
      requested_urls.append(url)
      response = requests.Response()
      response.status_code = 200
      response.iter_content = lambda chunk_size: iter([b'page'])
      return response

    parse_call = 0

    def parse_response(body: str):
      nonlocal parse_call
      parse_call += 1
      return NewsFetchError.OK, self.make_news(1) if parse_call == 1 else []

    error, fetched_news = news_fetch(
      url='https://example.test/news',
      fetch_until=datetime.datetime.fromisoformat('2026-01-01T00:00:00+07:00'),
      request_response=request_response,
      parse_response=parse_response,
      max_response_bytes=1024,
    )

    self.assertEqual(error, NewsFetchError.OK)
    self.assertEqual(fetched_news, self.make_news(1))
    self.assertEqual(requested_urls, [
      'https://example.test/news?page=1',
      'https://example.test/news?page=2',
    ])

  def test_passes_response_body_to_parser(self):
    parser_bodies = []

    def request_response(url: str) -> requests.Response:
      response = requests.Response()
      response.status_code = 200
      response.iter_content = lambda chunk_size: iter([b'body ', b'content'])
      return response

    def parse_response(body: str):
      parser_bodies.append(body)
      return NewsFetchError.OK, []

    error, _ = news_fetch(
      url='https://example.test/news',
      fetch_until=datetime.datetime.fromisoformat('2026-01-01T00:00:00+07:00'),
      request_response=request_response,
      parse_response=parse_response,
      max_response_bytes=1024,
    )

    self.assertEqual(error, NewsFetchError.OK)
    self.assertEqual(parser_bodies, ['body content'])

  def test_oversized_page_returns_prior_news_and_size_error(self):
    prior_news = self.make_news(3)
    large_response = requests.Response()
    large_response.status_code = 200
    large_response.iter_content = lambda chunk_size: iter([b'x' * 20])

    error, fetched_news = self.fetch_from_pages(
      [prior_news], response_overrides={2: large_response}, max_response_bytes=10,
    )

    self.assertEqual(error, NewsFetchError.RESPONSE_TOO_LARGE)
    self.assertEqual(fetched_news, prior_news)

  def test_request_exception_returns_prior_news_and_request_error(self):
    prior_news = self.make_news(3)
    error, fetched_news = self.fetch_from_pages(
      [prior_news], response_overrides={2: requests.ConnectionError()},
    )

    self.assertEqual(error, NewsFetchError.URL_ERROR)
    self.assertEqual(fetched_news, prior_news)

  def test_non_200_response_returns_prior_news_and_status_error(self):
    prior_news = self.make_news(3)
    response = requests.Response()
    response.status_code = 503
    error, fetched_news = self.fetch_from_pages([prior_news], response_overrides={2: response})

    self.assertEqual(error, NewsFetchError.HTTP_STATUS_NOT_OK)
    self.assertEqual(fetched_news, prior_news)

  def test_parse_error_returns_prior_news_and_parse_error(self):
    prior_news = self.make_news(3)
    error, fetched_news = self.fetch_from_pages(
      [prior_news], parse_errors={2: NewsFetchError.UNEXPECTED_JSON_STRUCTURE},
    )

    self.assertEqual(error, NewsFetchError.UNEXPECTED_JSON_STRUCTURE)
    self.assertEqual(fetched_news, prior_news)

  def test_skips_duplicate_ids(self):
    first = {'id': 1, 'title': 'First', 'publishTime': '2026-01-02T12:00:00+07:00'}
    duplicate_id = {'id': 1, 'title': 'Different title', 'publishTime': '2026-01-02T11:00:00+07:00'}
    unique = {'id': 2, 'title': 'Second', 'publishTime': '2026-01-02T10:00:00+07:00'}

    error, fetched_news = self.fetch_from_pages([[first, duplicate_id, unique], []])

    self.assertEqual(error, NewsFetchError.OK)
    self.assertEqual(fetched_news, [first, unique])

  def test_skips_duplicate_names(self):
    first = {'id': 1, 'title': 'Same title', 'publishTime': '2026-01-02T12:00:00+07:00'}
    duplicate_name = {'id': 2, 'title': 'Same title', 'publishTime': '2026-01-02T11:00:00+07:00'}
    unique = {'id': 3, 'title': 'Other title', 'publishTime': '2026-01-02T10:00:00+07:00'}

    error, fetched_news = self.fetch_from_pages([[first, duplicate_name, unique], []])

    self.assertEqual(error, NewsFetchError.OK)
    self.assertEqual(fetched_news, [first, unique])

  def test_deduplicates_pages_with_extra_attributes(self):
    first = {
      'id': 1, 'title': 'First', 'publishTime': '2026-01-02T12:00:00+07:00',
      'category': {'id': 10, 'label': 'News'}, 'tracking': ['a', 'b'],
    }
    duplicate = {
      'id': 1, 'title': 'First', 'publishTime': '2026-01-02T11:00:00+07:00',
      'category': {'id': 11, 'label': 'Other'}, 'tracking': ['c'],
    }
    unique = {
      'id': 2, 'title': 'Second', 'publishTime': '2026-01-02T10:00:00+07:00',
      'author': {'id': 4, 'name': 'Reporter'}, 'tags': ['local', 'latest'],
    }

    error, fetched_news = self.fetch_from_pages([[first, duplicate, unique], []])

    self.assertEqual(error, NewsFetchError.OK)
    self.assertEqual(fetched_news, [first, unique])


if __name__ == '__main__':
  unittest.main()
