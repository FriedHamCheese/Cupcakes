from common import embedding_columns

import sqlite3
import pandas as pd

def save_user_preference(displaying_news_list: pd.DataFrame, user_id: int, db_connection: sqlite3.Connection) -> None:
  user_validated_news: pd.DataFrame = displaying_news_list[displaying_news_list["user_validated_score"] == 1]
  sql_insert_parameters: list[tuple[int, str, int]] = []
  for row in user_validated_news.itertuples():
    sql_insert_parameters.append((user_id, row.name, row.score))

  db_cursor: sqlite3.Cursor = db_connection.cursor()
  db_cursor.executemany("""
      INSERT INTO Thairath_Thairath_UserNewsScore(user_id, title, score) VALUES (?, ?, ?)
      ON CONFLICT(user_id, title) DO UPDATE SET score = EXCLUDED.score
    """, 
    sql_insert_parameters
  )
  db_connection.commit()

def load_user_preference(user_id: int, db_connection: sqlite3.Connection) -> pd.DataFrame:
  db_cursor: sqlite3.Cursor = db_connection.cursor()
  db_cursor.execute(
    "SELECT title, score FROM Thairath_Thairath_UserNewsScore WHERE user_id = ?", 
    (user_id,),
  )
  
  #Add fetch-until-empty later
  return pd.DataFrame(db_cursor.fetchall(), columns=["name", "score"])
  
def insert_new_news_id(displaying_news_list, db_connection):
  try:
    db_connection.executemany(
      "INSERT INTO Thairath_Thairath_NewsID (title) VALUES (?) ON CONFLICT(title) DO NOTHING",
      [(title,) for title in displaying_news_list['name'].dropna().drop_duplicates().tolist()],
    )
    db_connection.commit()
  except Exception as e:
    print(e)
    
