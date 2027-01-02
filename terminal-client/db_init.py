from common import embedding_columns

import sqlite3
import os

def main():
  confirm_delete: str = input("Delete cupcakes.db [y/n]: ")
  if confirm_delete == 'y':
    try:
      os.remove('./cupcakes.db')
    except FileNotFoundError:
      pass
  elif confirm_delete == 'n':
    return
  else:
    return

  db_connection: sqlite3.Connection = sqlite3.connect("cupcakes.db", autocommit=False)
  sql_embedded_columns: str = ','.join(f"{column} NOT NULL" for column in embedding_columns)
  
  try:
    db_connection.execute(f"""
      CREATE TABLE User(
        id BIGINT AUTO_INCREMENT PRIMARY KEY,
        email VARCHAR(64) NOT NULL
      );
    """)
    
    db_connection.execute("""
      CREATE TABLE Feed(
        service_id UNSIGNED TINYINT NOT NULL,
        subservice_id UNSIGNED TINYINT NOT NULL,
        subservice_feed_id UNSIGNED SMALLINT NOT NULL,
        url VARCHAR(255) NOT NULL,
        
        CONSTRAINT prikey PRIMARY KEY (service_id, subservice_id, subservice_feed_id)
      );
    """)

    db_connection.execute("""
      CREATE TABLE Service(
        service_id UNSIGNED TINYINT NOT NULL,
        name VARCHAR(64) NOT NULL UNIQUE,
        
        CONSTRAINT prikey PRIMARY KEY (service_id)
      );
    """)
    db_connection.execute("""
      CREATE TABLE Subservice(
        service_id UNSIGNED TINYINT NOT NULL,
        id UNSIGNED TINYINT NOT NULL,
        name VARCHAR(64) NOT NULL UNIQUE,
        
        CONSTRAINT prikey PRIMARY KEY (service_id, id)
      );
    """)

    db_connection.execute("""
      CREATE TABLE Thairath_Thairath_NewsID(
        title VARCHAR(160) NOT NULL UNIQUE,
        id INTEGER PRIMARY KEY AUTOINCREMENT
      );
    """)

    #title should have a truncating algorithm since we match title as logic
    db_connection.execute(f"""
      CREATE TABLE Thairath_Thairath_UserNewsScore(
        user_id UNSIGNED BIGINT NOT NULL,
        title VARCHAR(160) NOT NULL,
        score TINYINT NOT NULL,
        CONSTRAINT prikey PRIMARY KEY (user_id, title)
      );
    """)
    db_connection.commit()
  except Exception as e:
    print(e)
    db_connection.rollback()
  
main()