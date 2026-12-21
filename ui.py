from common import clamp
from csv_io import DisplayingNewsColumnTypeMismatch, correct_displaying_news_list_types
from blessed import Terminal
import pandas as pd

import datetime
from typing import Callable, Any
from zoneinfo import ZoneInfo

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
      
def repl_loop(
  term: Terminal, 
  displaying_news_list: pd.DataFrame, 
  get_key: Callable[[Terminal], Any],
  save_news_csv: Callable[[str, pd.DataFrame, int, Callable[[str], pd.DataFrame]], None],
  read_old_news: Callable[[str], pd.DataFrame],
  ) -> None:
  redraw = True
  
  target_cursor_ypos = 0
  line_for_you_tab = 0
  line_maybe_tab = 0
  line_maybe_not_tab = 0
  for_you_tab_on = True
  maybe_tab_on = True
  maybe_not_tab_on = True
  
  start_at_line: int = 0
  line_buffer: list[str] = []
  
  def draw_screen() -> None:
    nonlocal line_for_you_tab, line_maybe_tab, line_maybe_not_tab, start_at_line, target_cursor_ypos
    line_buffer.clear()
    max_news_name_characters = max(0, term.width - 4)

    sections = [
      ('For you', 1, for_you_tab_on, term.white_on_green),
      ('Maybe', 0, maybe_tab_on, term.white_on_orange),
      ('Probably not', -1, maybe_not_tab_on, term.white_on_red),
    ]
    tab_lines: list[int] = []

    for section_name, section_score, is_open, _ in sections:
      tab_line = len(line_buffer)
      tab_lines.append(tab_line)
      line_buffer.append(f"{'v' if is_open else '>'} {section_name}")

      if not is_open:
        continue

      for row_index, news in displaying_news_list.iterrows():
        if news['score'] != section_score:
          continue

        title = str(news['name'])[:max_news_name_characters]
        line_buffer.append(f"  {title}")

        if target_cursor_ypos+start_at_line == len(line_buffer)-1:
          line_buffer.append(
            f"    score: {news['score']}  time: {news['isotime']}  "
            f"validated: {news['user_validated_score']}"
          )

    LINE_FOR_TITLE = 1

    if target_cursor_ypos < 0: 
      start_at_line = clamp(value=start_at_line-1, lower=0, upper=len(line_buffer)-1)
      target_cursor_ypos = 0
    if target_cursor_ypos > term.height:
      if len(line_buffer) - start_at_line >= term.height :
        start_at_line = clamp(value=start_at_line+1, lower=0, upper=len(line_buffer)-term.height-1)
      target_cursor_ypos = term.height

    print(term.clear, end='')
    print(term.center(term.bold('Cupcakes')))
    
    line_for_you_tab, line_maybe_tab, line_maybe_not_tab = tab_lines
    
    content_height = max(0, term.height - LINE_FOR_TITLE - 1)
    for screen_line in range(content_height):
      buffer_line = start_at_line + screen_line
      if buffer_line >= len(line_buffer):
        break
      text = line_buffer[buffer_line]
      tab_color = None
      for i, line in enumerate(tab_lines):
        if line == buffer_line:
          tab_color = sections[i][3]
          break
      if tab_color:
        print(tab_color(text))
      elif target_cursor_ypos == screen_line:
        print(term.black_on_white(text))
      else:
        print(text)
    print(term.move_y(clamp(value=target_cursor_ypos+LINE_FOR_TITLE-1, lower=LINE_FOR_TITLE, upper=term.height-1)))
  
  def get_index_of_news_at_cursor() -> pd.Series | None:
    line_index: int = start_at_line + target_cursor_ypos
    if line_index in [line_for_you_tab, line_maybe_tab, line_maybe_not_tab]:
      return None

    line: str = line_buffer[start_at_line+target_cursor_ypos].strip()
    #Should handle duplicate or no news
    return displaying_news_list[displaying_news_list['name'] == line].head(1).index[0]
    
  def toggle_tab_if_cursor_on_tab() -> bool:
    nonlocal for_you_tab_on, maybe_tab_on, maybe_not_tab_on
    line_index: int = start_at_line + target_cursor_ypos
    if line_index == line_for_you_tab:
      for_you_tab_on = not for_you_tab_on
    elif line_index == line_maybe_tab:
      maybe_tab_on = not maybe_tab_on
    elif line_index == line_maybe_not_tab:
      maybe_not_tab_on = not maybe_not_tab_on
    else:
      return False
    return True
  
  while True:
    if redraw:
      draw_screen()
      redraw = False
      
    key = get_key(term)
    if key.is_sequence:
      match(key.name):
        case 'KEY_UP':
          target_cursor_ypos -= 1
          redraw = True
        case 'KEY_DOWN':
          target_cursor_ypos += 1
          redraw = True
        case 'KEY_ENTER':
          print(term.clear, flush=True)
          if not toggle_tab_if_cursor_on_tab(): 
            news_index = get_index_of_news_at_cursor()
            if news_index is not None:
              displaying_news_list.at[news_index, "score"] = clamp(
                value=displaying_news_list.at[news_index, "score"]+1,
                lower=-1,
                upper=1
              )
          redraw = True
    else:
      match(key):
        case '+':
          news_index = get_index_of_news_at_cursor()
          displaying_news_list.at[news_index, "score"] = clamp(
            value=displaying_news_list.at[news_index, "score"]+1,
            lower=-1,
            upper=1
          )
          redraw = True
        case '-':
          news_index = get_index_of_news_at_cursor()
          displaying_news_list.at[news_index, "score"] = clamp(
            value=displaying_news_list.at[news_index, "score"]-1,
            lower=-1,
            upper=1
          )
          redraw = True
        case 'q':
          print(term.clear, flush=True)
          displaying_news_list: pd.DataFrame = displaying_news_list.drop(columns="user_validated_score")
          column_type_mismatches = correct_displaying_news_list_types(
            displaying_news_list,
            [column for column in displaying_news_list.columns if column.startswith('embedding_')],
          )
          if column_type_mismatches is not None:
            print(term.white_on_red(
              f"Cannot save news: {column_type_mismatches.value}"
            ))
            continue
          save_news_csv('news.csv', displaying_news_list, 1024, read_old_news)
          return
