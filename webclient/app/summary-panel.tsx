"use client";

import { FormEvent, useState } from "react";

type SummaryResponse = {
  summary?: string;
  error?: string;
};

export default function SummaryPanel() {
  const [query, setQuery] = useState("");
  const [summary, setSummary] = useState("");
  const [error, setError] = useState("");
  const [isWaiting, setIsWaiting] = useState(false);

  async function submitQuery(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!query.trim() || isWaiting) return;

    setIsWaiting(true);
    setError("");
    setSummary("");
    try {
      const response = await fetch("/api/summary", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: query.trim() }),
      });
      const data = (await response.json()) as SummaryResponse;
      if (!response.ok) throw new Error(data.error ?? "Summary request failed.");
      setSummary(data.summary ?? "");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Summary request failed.");
    } finally {
      setIsWaiting(false);
    }
  }

  return (
    <aside className="panel summary-panel" id="summary" aria-labelledby="summary-title">
      <div className="panel-heading">
        <h2 id="summary-title">Summary</h2>
      </div>
      <form className="summary-form" onSubmit={submitQuery}>
        <textarea
          id="summary-query"
          name="query"
          rows={5}
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          placeholder="Ask about a topic, event, or detail…"
          required
        />
        <button type="submit" disabled={isWaiting || !query.trim()}>
          {isWaiting ? "Waiting…" : "Summarize"} <span aria-hidden="true">{isWaiting ? "◌" : "↗"}</span>
        </button>
      </form>
      <div className="summary-result" aria-live="polite">
        <span className="eyebrow">response</span>
        <p>{isWaiting ? "Working on it…" : error || summary || "Your summary will show up here."}</p>
      </div>
    </aside>
  );
}
