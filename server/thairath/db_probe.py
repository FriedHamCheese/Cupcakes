import sqlite3

conn = sqlite3.connect("./thairath_thairath.db", autocommit=True)

while True:
  query = input("SQL query: ")
  if query == 'q': break
  res = conn.execute(query).fetchall()
  if res is None: continue
  for row in res:
    print('\t', row)