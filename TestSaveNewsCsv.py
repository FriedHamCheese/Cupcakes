import unittest

import pandas as pd

from csv_io import save_news_csv


class TestSaveNewsCsv(unittest.TestCase):
  def discard_write(self, dataframe, path):
    pass

  def make_news_frame(self, rows, include_validation_column=False):
    columns = ['name', 'score', 'isotime', 'embedding_3', 'embedding_4', 'embedding_5']
    frame = pd.DataFrame(rows, columns=columns)
    frame['name'] = frame['name'].astype(str)
    frame['isotime'] = pd.to_datetime(frame['isotime'], utc=True)
    for column in ['embedding_3', 'embedding_4', 'embedding_5']:
      frame[column] = frame[column].astype('float64')
    frame['score'] = frame['score'].astype('int64')
    if include_validation_column:
      frame['user_validated_score'] = pd.Series(dtype='bool') if frame.empty else False
    return frame

  def assert_news_equal(self, actual, expected):
    pd.testing.assert_frame_equal(
      actual.reset_index(drop=True),
      expected.reset_index(drop=True),
      check_dtype=True,
      check_like=True,
    )

  def test_merge_typical(self):
    correct_path = 'cookies.csv'
    embedding_columns = [f'embedding_{index}' for index in range(3, 6)]
    columns = ['name', 'score', 'isotime', *embedding_columns]

    old_news = pd.DataFrame(
      [
        ['replace-1', 0, '2026-01-01T00:00:00+07:00', 1.0, 1.1, 1.2],
        ['replace-2', 0, '2026-01-02T00:00:00+07:00', 2.0, 2.1, 2.2],
        ['replace-3', 0, '2026-01-03T00:00:00+07:00', 3.0, 3.1, 3.2],
        ['keep-old', 4,  '2026-01-04T00:00:00+07:00', 4.0, 4.1, 4.2],
      ],
      columns=columns,
    )
    OLD_NEWS_COPY = old_news.copy(deep=True)
    
    new_news = pd.DataFrame(
      [
        ['replace-1', 1, pd.to_datetime('2026-01-06T00:00:00+07:00', utc=True), 10.0, 10.1, 10.2, False],
        ['replace-2', 2, pd.to_datetime('2026-01-07T00:00:00+07:00', utc=True), 20.0, 20.1, 20.2, False],
        ['replace-3', 3, pd.to_datetime('2026-01-08T00:00:00+07:00', utc=True), 30.0, 30.1, 30.2, False],
        ['new-item', 5,  pd.to_datetime('2026-01-05T00:00:00+07:00', utc=True), 50.0, 50.1, 50.2, False],
      ],
      columns=[*columns, 'user_validated_score'],
    )

    written_news: list[pd.DataFrame] = []

    def get_old_news(path: str) -> pd.DataFrame:
      self.assertEqual(path, correct_path)
      return old_news.copy()

    def capture_write(dataframe: pd.DataFrame, path: str) -> None:
      self.assertEqual(path, correct_path)
      written_news.append(dataframe.copy(deep=True))

    saved_news: pd.DataFrame = save_news_csv(
      path=correct_path,
      new_news=new_news,
      maximum_rows=1024,
      read_old_news=get_old_news,
      write_dataframe=capture_write,
    )

    self.assertTrue(old_news.equals(OLD_NEWS_COPY))
    expected_news = pd.DataFrame(
      [
        ['replace-1', 1, '2026-01-06T00:00:00+07:00', 10.0, 10.1, 10.2],
        ['replace-2', 2, '2026-01-07T00:00:00+07:00', 20.0, 20.1, 20.2],
        ['replace-3', 3, '2026-01-08T00:00:00+07:00', 30.0, 30.1, 30.2],
        ['keep-old', 4, '2026-01-04T00:00:00+07:00', 4.0, 4.1, 4.2],
        ['new-item', 5, '2026-01-05T00:00:00+07:00', 50.0, 50.1, 50.2],
      ],
      columns=columns,
    )
    expected_news['isotime'] = pd.to_datetime(expected_news['isotime'], utc=True)

    pd.testing.assert_frame_equal(
      saved_news,
      expected_news,
      check_dtype=True,
      check_like=True
    )
    self.assertEqual(len(written_news), 1)
    pd.testing.assert_frame_equal(written_news[0], saved_news)
  #test_merge_typical()

  def test_no_older_file(self):
    new_news = self.make_news_frame([
      ['new-1', 1, '2026-01-01T00:00:00+00:00', 1.0, 1.1, 1.2],
      ['new-2', 0, '2026-01-02T00:00:00+00:00', 2.0, 2.1, 2.2],
    ], include_validation_column=True)
    expected_news = new_news.drop(columns=['user_validated_score'])

    path = 'news.csv'
    saved_news = save_news_csv(
      path, new_news, 1024,
      lambda _: (_ for _ in ()).throw(FileNotFoundError()),
      self.discard_write,
    )

    self.assert_news_equal(saved_news, expected_news)

  def test_empty_new_news_preserves_old_news(self):
    columns = ['name', 'score', 'isotime', 'embedding_3', 'embedding_4', 'embedding_5']
    old_news = self.make_news_frame([
      ['old-1', 1, '2026-01-01T00:00:00+00:00', 1.0, 1.1, 1.2],
      ['old-2', 0, '2026-01-02T00:00:00+00:00', 2.0, 2.1, 2.2],
    ])
    new_news = self.make_news_frame([], include_validation_column=True)

    path = 'news.csv'
    saved_news = save_news_csv(path, new_news, 1024, lambda _: old_news.copy(), self.discard_write)

    self.assert_news_equal(saved_news, old_news)

  def test_missing_file_and_empty_new_news_returns_typed_empty_frame(self):
    expected_news = self.make_news_frame([])
    new_news = self.make_news_frame([], include_validation_column=True)

    path = 'news.csv'
    saved_news = save_news_csv(
      path, new_news, 1024,
      lambda _: (_ for _ in ()).throw(FileNotFoundError()),
      self.discard_write,
    )

    self.assert_news_equal(saved_news, expected_news)

  def test_maximum_rows_drops_oldest_news(self):
    old_news = self.make_news_frame([
      [f'news-{day}', day % 2, f'2026-01-{day:02d}T00:00:00+00:00', float(day), float(day) + 0.1, float(day) + 0.2]
      for day in range(1, 6)
    ])
    new_news = self.make_news_frame([
      ['news-6', 1, '2026-01-06T00:00:00+00:00', 6.0, 6.1, 6.2],
    ], include_validation_column=True)

    path = 'news.csv'
    saved_news = save_news_csv(path, new_news, 5, lambda _: old_news.copy(), self.discard_write)

    self.assertEqual(len(saved_news), 5)
    self.assertNotIn('news-1', saved_news['name'].tolist())
    self.assertIn('news-6', saved_news['name'].tolist())


if __name__ == '__main__':
  unittest.main()
