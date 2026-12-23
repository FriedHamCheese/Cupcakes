from common import clamp
from csv_io import DisplayingNewsColumnTypeMismatch, correct_displaying_news_list_types
from blessed import Terminal
import pandas as pd

import time
import datetime
from typing import Callable, Any
from zoneinfo import ZoneInfo
import textwrap
from wcwidth import wcswidth
from dataclasses import dataclass, field
from enum import Enum
import threading
import queue

class WindowFocus(Enum):
  NEWS = 0
  SUMMARY = 1
  QUERY = 2

@dataclass
class NewsState:
  displaying_news_list: pd.DataFrame
  term: Terminal
  section_states: list[tuple[str, int, bool]] = field(default_factory=lambda: [
    ('For you', 1, True), ('Maybe', 0, True), ('Probably not', -1, True),
  ])
  tab_lines: list[int] = field(default_factory=list)

@dataclass
class SummaryState:
  lines: list[str]

@dataclass
class QueryState:
  text: str = ''
  on_submit: Callable[[str], None] | None = None

def get_fetch_until(term: Terminal) -> datetime.datetime:
  while True:
    print(term.clear_eol + term.black_on_white("Fetch until yy-mm-dd hh-mm:") + ' ', end='')
    timestr: str = input()
    try:
      fetch_until = datetime.datetime.strptime(timestr, "%Y-%m-%d %H-%M").replace(
        tzinfo=ZoneInfo("Asia/Bangkok")
      )
      print(term.clear, end='')
      return fetch_until
    except ValueError:
      print(term.white_on_red("Incorrect time format."), end='')

class Window:
  def __init__(
    self,
    xpos: int,
    ypos: int,
    width: int,
    height: int,
    wrap_lines: bool = False,
  ) -> None:
    self.xpos = xpos
    self.ypos = ypos
    self.width = width
    self.height = height
    self.wrap_lines = wrap_lines
    self.start_print_at_line = 0
    self.cursor_ypos = 0
    self.cursor_xpos = 0
    self.raw_line_buffer: list[str] = []

  def create_raw_line_buffer(self) -> list[str]:
    return []

  def handle_key(self, key: Any) -> bool:
    key_name: str | None = getattr(key, 'name', None)
    if key_name == 'KEY_UP':
      if self.cursor_ypos > 0:
        self.cursor_ypos -= 1
      elif self.start_print_at_line > 0:
        self.start_print_at_line -= 1
      return True
    if key_name == 'KEY_DOWN':
      if self.cursor_ypos < self.height - 1:
        self.cursor_ypos += 1
      else:
        self.start_print_at_line += 1
      return True
    return False

  @staticmethod
  def wrap_line_buffer(line_buffer: list[str], width: int, wrap_lines: bool) -> list[str]:
    if not wrap_lines:
      return [str(line) for line in line_buffer]
    visible_lines: list[str] = []
    for line in line_buffer:
      visible_lines.extend(textwrap.wrap(str(line), width=width))
    return visible_lines

  @staticmethod
  def fill_line_buffer(
    line_buffer: list[str], width: int, height: int, start_at_line: int,
    styles: dict[int, Callable[[str], str]] | None = None,
  ) -> list[str]:
    formatted: list[str] = []
    for row in range(height):
      line_index = start_at_line + row
      text = line_buffer[line_index] if line_index < len(line_buffer) else ''
      text = text.ljust(width)
      if styles and line_index in styles:
        text = styles[line_index](text)
      formatted.append(text)
    return formatted

  @staticmethod
  def add_scrollbar(line_buffer: list[str], height: int, start_at_line: int) -> list[str]:
    no_need_scrollbar = len(line_buffer) <= height
    if no_need_scrollbar:
      return line_buffer
    for row in range(height):
      line_buffer[row] += '│'
    thumb_height = max(1, int(height * height / len(line_buffer)))
    thumb_start = clamp(int(start_at_line / len(line_buffer) * height), 0, height - thumb_height)
    for row in range(thumb_start, min(height, thumb_start + thumb_height)):
      line_buffer[row] += '█'
    return line_buffer

  def get_terminal_lines(
    self,
    styles: dict[int, Callable[[str], str]] | None = None,
  ) -> list[str]:
    if self.width < 1 or self.height < 1:
      return []
    self.raw_line_buffer = self.create_raw_line_buffer()
    visible_lines: list[str] = self.wrap_line_buffer(self.raw_line_buffer, self.width, self.wrap_lines)
    if not self.wrap_lines:
      visible_lines = [line[:self.width] for line in visible_lines]

    SCROLLBAR_WIDTH = 1
    self.start_print_at_line = clamp(
      self.start_print_at_line, 0, max(0, len(visible_lines) - self.height)
    )
    displayed: list[str] = self.fill_line_buffer(
      visible_lines, self.width-SCROLLBAR_WIDTH, self.height, self.start_print_at_line, styles,
    )
    return self.add_scrollbar(displayed, self.height, self.start_print_at_line)

class NewsWindow(Window):
  @staticmethod
  def build_news_line_buffer(state: NewsState, width: int, expanded_line_index: int) -> list[str]:
    lines: list[str] = []
    tab_lines: list[int] = []
    for section_name, section_score, is_open in state.section_states:
      section_start = len(lines)
      lines.append(f"{'v' if is_open else '>'} {section_name}")
      if is_open:
        for _, news in state.displaying_news_list.iterrows():
          if news['score'] != section_score:
            continue
          news_line_index = len(lines)
          lines.append(f"  {str(news['name'])[:max(0, width - 2)]}")
          if expanded_line_index == news_line_index:
            lines.append(f"    score: {news['score']}  time: {news['isotime']}  validated: {news['user_validated_score']}")
      tab_lines.append(section_start)
    state.tab_lines = tab_lines
    return lines
  
  def __init__(self, state: NewsState, *, xpos: int, ypos: int, width: int, height: int):
    super().__init__(xpos, ypos, width, height)
    self.state = state

  def create_raw_line_buffer(self) -> list[str]:
    return self.build_news_line_buffer(self.state, self.width, self.start_print_at_line + self.cursor_ypos)

  def get_styles(self) -> dict[int, Callable[[str], str]]:
    colors: tuple[Callable[[str], str], ...] = (
      self.state.term.white_on_green, self.state.term.white_on_orange, self.state.term.white_on_red,
    )
    styles: dict[int, Callable[[str], str]] = {
      line: colors[index] for index, line in enumerate(self.state.tab_lines)
    }
    if self.cursor_ypos < self.height:
      selected_line: int = self.start_print_at_line + self.cursor_ypos
      if selected_line not in styles:
        styles[selected_line] = self.state.term.black_on_white
    return styles

  def handle_key(self, key: Any) -> bool:
    if super().handle_key(key):
      return True
    key_name: str | None = key.name
    lines: list[str] = self.raw_line_buffer
    line_index: int = self.start_print_at_line + self.cursor_ypos
    if key_name == 'KEY_ENTER':
      for section_index, tab_line in enumerate(self.state.tab_lines):
        if line_index == tab_line:
          states = self.state.section_states
          name, score, is_open = states[section_index]
          states[section_index] = (name, score, not is_open)
          return True
      cursor_at_news = 0 <= line_index < len(lines)
      if cursor_at_news:
        title = lines[line_index].strip()
        matches = self.state.displaying_news_list['name'] == title
        if matches.any():
          row_index = self.state.displaying_news_list[matches].index[0]
          frame = self.state.displaying_news_list
          frame.at[row_index, 'score'] = clamp(int(frame.at[row_index, 'score']) + 1, -1, 1)
          return True
    if not getattr(key, 'is_sequence', False) and key in ('+', '-'):
      cursor_at_news = 0 <= line_index < len(lines)
      if cursor_at_news:
        title = lines[line_index].strip()
        matches = self.state.displaying_news_list['name'] == title
        if matches.any():
          row_index = self.state.displaying_news_list[matches].index[0]
          frame = self.state.displaying_news_list
          delta = 1 if key == '+' else -1
          frame.at[row_index, 'score'] = clamp(int(frame.at[row_index, 'score']) + delta, -1, 1)
          return True
    return False


class SummaryWindow(Window):
  @staticmethod
  def build_summary_line_buffer(state: SummaryState) -> list[str]:
    return [str(line) for line in state.lines]
  
  def __init__(self, state: SummaryState, *, xpos: int, ypos: int, width: int, height: int):
    super().__init__(xpos, ypos, width, height, wrap_lines=True)
    self.state = state

  def create_raw_line_buffer(self) -> list[str]:
    return self.build_summary_line_buffer(self.state)

  def handle_key(self, key: Any) -> bool:
    return super().handle_key(key)


class QueryWindow(Window):
  def __init__(self, state: QueryState, *, xpos: int, ypos: int, width: int, height: int):
    super().__init__(xpos, ypos, width, height, wrap_lines=True)
    self.state = state

  def create_raw_line_buffer(self) -> list[str]:
    self.cursor_xpos = len(self.state.text) + len('Query: ')
    return [f"Query: {self.state.text}"]

  def handle_key(self, key: Any) -> bool:
    key_name: str | None = getattr(key, 'name', None)
    if not key.is_sequence and key == '':
      return False
    if key_name == 'KEY_ENTER' or key in ('\n', '\r'):
      callback: Callable[[str], None] | None = self.state.on_submit
      if callback is not None:
        callback(self.state.text)
      self.state.text = ''
      return True
    if key_name in ('KEY_BACKSPACE', 'KEY_DELETE'):
      self.state.text = self.state.text[:-1]
      return True
    if not getattr(key, 'is_sequence', False) and isinstance(key, str) and key.isprintable():
      self.state.text += key
      return True
    return False

def repl_loop(
  term: Terminal, 
  displaying_news_list: pd.DataFrame, 
  get_key: Callable[[Terminal], Any],
  save_news_csv: Callable[[str, pd.DataFrame, int, Callable[[str], pd.DataFrame]], None],
  read_old_news: Callable[[str], pd.DataFrame],
  on_query_submit: Callable[[str], list[str]],
  ) -> None:
  redraw = True
  
  stop_query_worker = False
  focused_window = WindowFocus.NEWS
  query_height = 1
  LINE_FOR_TITLE = 1
  news_state = NewsState(displaying_news_list=displaying_news_list, term=term)
  summary_state = SummaryState(lines=["Waiting for query..."])
  query_requests: queue.Queue[str] = queue.Queue()
  query_state = QueryState(on_submit=lambda s: query_requests.put(s))

  news_window = NewsWindow(news_state, xpos=0, ypos=LINE_FOR_TITLE, width=0, height=0)
  summary_window = SummaryWindow(summary_state, xpos=0, ypos=LINE_FOR_TITLE, width=0, height=0)
  
  def request_summary_loop() -> None:
    while not stop_query_worker:
      if query_requests.empty(): 
        SECONDS_FOR_EMPTY_REQUEST = 0.1
        time.sleep(SECONDS_FOR_EMPTY_REQUEST)
        continue
      query: str = query_requests.get()
      summary_state.lines = ["Summarizing..."]
      summary_state.lines = on_query_submit(query)

  query_worker = threading.Thread(target=request_summary_loop, name='summary-query-worker')
  query_worker.start()
  query_state.on_submit = query_requests.put
  query_window = QueryWindow(query_state, xpos=0, ypos=0, width=0, height=query_height)
  query_window.cursor_xpos = len('Query: ')
  query_requests.put("Get gas price of E20 and gold bar buy/sell price")
  
  def draw_screen() -> None:
    pane_width = max(1, int(term.width * 3/4))

    print(term.move_xy(0,0) + term.clear_eol + term.center(term.bold('Cupcakes')))
    
    #just be query height
    #use clamp
    visible_query_height = min(query_height, max(1, term.height - LINE_FOR_TITLE - 1))
    content_height = max(0, term.height - LINE_FOR_TITLE - visible_query_height - 1)
    side_xpos = pane_width
    side_width = max(0, term.width - side_xpos)
    news_window.width, news_window.height = pane_width, content_height
    news_window.xpos, news_window.ypos = 0, LINE_FOR_TITLE
    news_window.width, news_window.height = pane_width, content_height
    news_display = news_window.get_terminal_lines(news_window.get_styles())

    summary_window.xpos, summary_window.ypos = side_xpos, LINE_FOR_TITLE
    summary_window.width, summary_window.height = side_width, content_height
    summary_display = summary_window.get_terminal_lines()
    for row in range(content_height):
      print(term.move_xy(news_window.xpos, news_window.ypos + row) + term.clear_eol + term.normal + news_display[row] + term.normal, end='')
      print(term.move_xy(summary_window.xpos, summary_window.ypos + row) + term.normal + summary_display[row] + term.normal, end='')

    query_window.xpos, query_window.ypos = 0, LINE_FOR_TITLE + content_height
    query_window.width, query_window.height = term.width, visible_query_height
    query_display = query_window.get_terminal_lines()
    for row, query_line in enumerate(query_display):
      print(term.move_xy(query_window.xpos, query_window.ypos + row) + term.normal + query_line + term.normal, end='')

    focused: Window = (news_window, summary_window, query_window)[focused_window.value]
    if focused_window == WindowFocus.QUERY:
      term.cursor_shape(term.CursorShape.BLINKING_BAR)
    elif focused_window == WindowFocus.SUMMARY:
      term.cursor_shape(term.CursorShape.STEADY_BLOCK)
    else:
      term.cursor_shape(term.CursorShape.DEFAULT)
    print(
      term.move_xy(
        focused.xpos + focused.cursor_xpos,
        clamp(focused.ypos + focused.cursor_ypos, lower=focused.ypos, upper=term.height - 1),
      ),
      end='',
      flush=True,
    )
  
  while True:
    if redraw:
      draw_screen()
      redraw = False
    
    key = get_key(term)
    if key.name == 'KEY_TAB':
      focused_window = WindowFocus((focused_window.value + 1) % len(WindowFocus))
      redraw = True
      continue
    pressed_exit_key = not key.is_sequence and key == 'q' and focused_window != WindowFocus.QUERY
    if pressed_exit_key:
      stop_query_worker = True
      displaying_news_list = displaying_news_list.drop(columns='user_validated_score')
      column_type_mismatches = correct_displaying_news_list_types(
        displaying_news_list,
        [column for column in displaying_news_list.columns if column.startswith('embedding_')],
      )
      if column_type_mismatches is not None:
        print(term.white_on_red(f"Cannot save news: {column_type_mismatches.value}"))
        continue
      print(term.clear + "Saving...", end='', flush=True)
      save_news_csv('news.csv', displaying_news_list, 128, read_old_news)
      query_requests.put(None)
      query_worker.join()
      return
    if focused_window == WindowFocus.NEWS:
      if news_window.handle_key(key):
        redraw = True
        continue
    elif focused_window == WindowFocus.SUMMARY:
      if summary_window.handle_key(key):
        redraw = True
      continue
    elif focused_window == WindowFocus.QUERY:
      if query_window.handle_key(key):
        redraw = True
      continue
    if not getattr(key, 'is_sequence', False) and key == 'q':
      continue
