"use client";

import { useEffect, useRef, useState } from "react";

type Feed = {
  id: number;
  title: string;
  url: string;
  publishedTime: string;
  predicted_score: number;
};

type FeedsResponse = { feeds?: Feed[]; error?: string };

function formatPublishedTime(value: string): string {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
}

function orderedFeeds(feeds: Feed[], scores: Record<number, number>): Feed[] {
  return [...feeds].sort((a, b) => {
    const scoreDifference = (scores[b.id] ?? b.predicted_score) - (scores[a.id] ?? a.predicted_score);
    return scoreDifference || Date.parse(b.publishedTime) - Date.parse(a.publishedTime);
  });
}

export default function FeedPanel({
  initialFeeds,
  defaultFrom,
  defaultUntil,
}: {
  initialFeeds: Feed[];
  defaultFrom: string;
  defaultUntil: string;
}) {
  const [feeds, setFeeds] = useState(initialFeeds);
  const [scores, setScores] = useState<Record<number, number>>({});
  const [from, setFrom] = useState(defaultFrom);
  const [until, setUntil] = useState(defaultUntil);
  const [isLoading, setIsLoading] = useState(false);
  const [pendingIds, setPendingIds] = useState<number[]>([]);
  const [error, setError] = useState("");
  const loadedRange = useRef(`${defaultFrom}|${defaultUntil}`);
  const requestVersion = useRef(0);

  useEffect(() => {
    const rangeKey = `${from}|${until}`;
    if (rangeKey === loadedRange.current || !from || !until) return;

    const fromDate = new Date(from);
    const untilDate = new Date(until);
    if (Number.isNaN(fromDate.getTime()) || Number.isNaN(untilDate.getTime()) || fromDate > untilDate) {
      setError("Choose a valid time range.");
      setIsLoading(false);
      return;
    }

    const version = ++requestVersion.current;
    const controller = new AbortController();
    const timer = window.setTimeout(async () => {
      setIsLoading(true);
      setError("");
      try {
        const response = await fetch("/api/feeds", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ from: fromDate.toISOString(), until: untilDate.toISOString() }),
          signal: controller.signal,
        });
        const data = (await response.json()) as FeedsResponse;
        if (!response.ok) throw new Error(data.error ?? "Could not load feeds.");
        if (requestVersion.current === version) {
          setFeeds(data.feeds ?? []);
          setScores({});
          loadedRange.current = rangeKey;
        }
      } catch (cause) {
        if (!controller.signal.aborted && requestVersion.current === version) {
          setError(cause instanceof Error ? cause.message : "Could not load feeds.");
        }
      } finally {
        if (requestVersion.current === version) setIsLoading(false);
      }
    }, 350);

    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [from, until]);

  async function bumpScore(feed: Feed, delta: -1 | 1) {
    const oldScore = scores[feed.id] ?? feed.predicted_score;
    const nextScore = Math.max(-1, Math.min(1, oldScore + delta));
    if (nextScore === oldScore || pendingIds.includes(feed.id)) return;

    setScores((current) => ({ ...current, [feed.id]: nextScore }));
    setPendingIds((current) => [...current, feed.id]);
    setError("");
    try {
      const response = await fetch("/api/scores", {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify([{ news_id: feed.id, score: nextScore }]),
      });
      if (!response.ok) throw new Error("Could not save score.");
    } catch (cause) {
      setScores((current) => ({ ...current, [feed.id]: oldScore }));
      setError(cause instanceof Error ? cause.message : "Could not save score.");
    } finally {
      setPendingIds((current) => current.filter((id) => id !== feed.id));
    }
  }

  const sortedFeeds = orderedFeeds(feeds, scores);

  return (
    <section className="panel feed-panel" id="feed" aria-labelledby="feed-title">
      <div className="panel-heading feed-heading">
        <h2 id="feed-title">News feed</h2>
        <span className="item-count">{isLoading ? "loading…" : `${feeds.length} stories`}</span>
      </div>
      <div className="feed-range-form">
        <label>from <input type="datetime-local" value={from} onChange={(event) => setFrom(event.target.value)} /></label>
        <label>until <input type="datetime-local" value={until} onChange={(event) => setUntil(event.target.value)} /></label>
        {isLoading && <span className="range-loading">loading…</span>}
      </div>
      {error && <p className="feed-error" role="status">{error}</p>}
      {feeds.length === 0 ? (
        <div className="empty-state">
          <span className="empty-glyph">◌</span>
          <p>No stories loaded.</p>
          <small>Check that the Thairath service is running.</small>
        </div>
      ) : (
        <div className="feed-groups">
          {([1, 0, -1] as const).map((score) => {
            const scoredFeeds = sortedFeeds.filter((feed) => (scores[feed.id] ?? feed.predicted_score) === score);
            const label = score > 0 ? "+1" : String(score);
            return (
              <details className="score-group" key={score} open={score === 1}>
                <summary className="score-group-heading">
                  <span>{label}</span><span>{scoredFeeds.length}</span>
                </summary>
                <ol className="feed-list">
                  {scoredFeeds.map((feed) => {
                    const currentScore = scores[feed.id] ?? feed.predicted_score;
                    const isPending = pendingIds.includes(feed.id);
                    return (
                      <li className="feed-item" key={feed.id}>
                        <div className="feed-copy">
                          <a href={feed.url} target="_blank" rel="noreferrer" className="feed-title">{feed.title}</a>
                          <time dateTime={feed.publishedTime}>{formatPublishedTime(feed.publishedTime)}</time>
                        </div>
                        <div className="score-controls" aria-label={`Score ${currentScore}`}>
                          <button type="button" disabled={isPending || currentScore >= 1} onClick={() => bumpScore(feed, 1)} aria-label={`Increase score for ${feed.title}`}>+</button>
                          <span>{currentScore > 0 ? "+" : ""}{currentScore}</span>
                          <button type="button" disabled={isPending || currentScore <= -1} onClick={() => bumpScore(feed, -1)} aria-label={`Decrease score for ${feed.title}`}>−</button>
                        </div>
                      </li>
                    );
                  })}
                </ol>
              </details>
            );
          })}
        </div>
      )}
    </section>
  );
}
