import sqlite3
import os

def main():
  DATABASE_FILE = './thairath_thairath.db'
  confirm_delete: str = input(f"Delete {DATABASE_FILE} [y/n]: ")
  if confirm_delete == 'y':
    try:
      os.remove(DATABASE_FILE)
    except FileNotFoundError:
      pass
  elif confirm_delete == 'n':
    return
  else:
    return

  db_connection: sqlite3.Connection = sqlite3.connect(DATABASE_FILE, autocommit=False)
  try:
    db_connection.execute("""
      CREATE TABLE News(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        title VARCHAR(160) NOT NULL UNIQUE,
        url VARCHAR(255) NOT NULL UNIQUE,
        published_epoch UNSIGNED BIGINT
      );
    """)
    
    db_connection.execute("""
      CREATE TABLE NewsBody(
        id INTEGER,
        last_access_epoch UNSIGNED BIGINT,
        body VARCHAR(65535) NOT NULL,
        CONSTRAINT prikey PRIMARY KEY (id)
      );
    """)

    db_connection.execute("""
      CREATE TABLE UserLLMConversation(
        user_id INTEGER NOT NULL UNIQUE,
        last_access_epoch UNSIGNED BIGINT NOT NULL,
        response_id VARCHAR(64),
        CONSTRAINT prikey PRIMARY KEY (user_id)
      );
    """)    
    
    db_connection.execute("""
      CREATE TABLE UserNewsPreference(
        news_id INTEGER NOT NULL,
        user_id INTEGER NOT NULL,
        score TINYINT NOT NULL,
        CONSTRAINT prikey PRIMARY KEY (news_id, user_id)
      );
    """)
    
    db_connection.commit()
  except Exception as e:
    db_connection.rollback()
    print(e)
  
main()