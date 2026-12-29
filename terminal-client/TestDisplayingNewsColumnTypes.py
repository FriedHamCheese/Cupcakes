import unittest

import pandas as pd

from csv_io import (
  DisplayingNewsColumnTypeMismatch,
  correct_displaying_news_list_types,
)


class TestDisplayingNewsColumnTypes(unittest.TestCase):
  def test_corrects_missing_numeric_values(self):
    embedding_columns = ['embedding_3', 'embedding_4', 'embedding_5']
    displaying_news_list = pd.DataFrame({
      'name': ['first', 'second'],
      'score': pd.Series([1, pd.NA], dtype='Int64'),
      'isotime': pd.to_datetime([
        '2026-01-01T00:00:00+07:00',
        '2026-01-02T00:00:00+07:00',
      ], utc=True),
      'embedding_3': [0.1, float('nan')],
      'embedding_4': [0.2, 0.3],
      'embedding_5': [0.4, 0.5],
    })

    mismatches = correct_displaying_news_list_types(displaying_news_list, embedding_columns)

    self.assertIsNone(mismatches)
    self.assertEqual(displaying_news_list['score'].tolist(), [1, 0])
    self.assertEqual(displaying_news_list['embedding_3'].tolist(), [0.1, 0.0])

  def test_returns_mismatches_for_invalid_types(self):
    embedding_columns = ['embedding_3']
    displaying_news_list = pd.DataFrame({
      'name': [1],
      'score': [1.5],
      'isotime': [pd.Timestamp('2026-01-01')],
      'embedding_3': [1],
    })

    mismatches = correct_displaying_news_list_types(displaying_news_list, embedding_columns)

    self.assertEqual(mismatches, DisplayingNewsColumnTypeMismatch.NAME)

  def test_returns_mismatch_for_unknown_column(self):
    displaying_news_list = pd.DataFrame({
      'name': pd.Series(dtype='string'),
      'score': pd.Series(dtype='int64'),
      'isotime': pd.Series(dtype='datetime64[ns, UTC]'),
      'embedding_3': pd.Series(dtype='float64'),
      'extra': pd.Series(dtype='object'),
    })

    mismatch = correct_displaying_news_list_types(displaying_news_list, ['embedding_3'])

    self.assertEqual(mismatch, DisplayingNewsColumnTypeMismatch.UNKNOWN_COLUMN)


if __name__ == '__main__':
  unittest.main()
