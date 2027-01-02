# Cupcakes - Easily digestible feeds.
### To be a feed aggregator for reducing time on catching up with feeds.
### Currently is a fetcher/aggregator for different Thairath news topics with news personalisation and LLM summary.

This ended up making me reading news daily instead of every 3 days because there's no pictures, so scrolling effort isn't much, which also cuts down reading time by 37%.

To get this personalisation, I just mark a few gas, gold and practical topics as interesting; GBDT with embedding vectors does the predicting based on last 128 news titles.
512-dimension vectors for news titles and GBDT does the rest :)

### Recent move to client-server with Flask backend, Next.js frontend , SQLite3 database
<img width="1920" height="1080" alt="Screenshot 2027-01-01 212441" src="https://github.com/user-attachments/assets/b9365e0b-a196-46f4-88a0-538fc363f59c" />

### Before client-server change, terminal origins throwing line buffers around ;)
<img width="1115" height="628" alt="Screenshot 2026-12-24 183114" src="https://github.com/user-attachments/assets/f98bd317-464b-46ce-aa25-4b8cc71810f2" />

## Targets
- [x] typical scraper for Thairath
- [x] CLI UI, yes with blessed
- [x] News personalisation using sklearn GBDT and embedding vectors 
- [x] LLM summary
- [x] Thairath Money scraper (yes the page works differently)
- [x] LLM pipeline optimisations - yes prompt caching and using response ids
- [ ] email alerting
- [ ] LLM safety and limiting
- [x] Use SQL, seeing data store complexity - planned to use sqlite3
- [ ] user-service-subservice structure, scalable design for more feeds; wip
  - [ ] GitHub with CVEV5 as subservice, want to read this daily xd
- [x] client-server architecture
  - Flask backend, Next.js frontend (pretty much hands-off, im backend person), SQLite3 database (will change to postgres or mysql, it's sad)
- [ ] Logging practices
