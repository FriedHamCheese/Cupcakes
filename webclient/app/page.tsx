import { connection } from "next/server";
import SummaryPanel from "./summary-panel";
import FeedPanel from "./feed-panel";

type Feed = {
  id: number;
  title: string;
  url: string;
  publishedTime: string;
  predicted_score: number;
};

type FeedsResponse = {
  feeds?: Feed[];
};

async function loadFeeds(from: Date, until: Date): Promise<Feed[]> {
  const serverUrl = (process.env.THAIRATH_SERVER_URL ?? "http://127.0.0.1:5000").replace(/\/$/, "");

  try {
    const response = await fetch(`${serverUrl}/feeds`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ from: from.toISOString(), until: until.toISOString() }),
      cache: "no-store",
    });
    if (!response.ok) return [];

    const data = (await response.json()) as FeedsResponse;
    return (data.feeds ?? []).sort(
      (a, b) => b.predicted_score - a.predicted_score || Date.parse(b.publishedTime) - Date.parse(a.publishedTime),
    );
  } catch {
    return [];
  }
}

function formatDateTimeInput(value: Date): string {
  return value.toISOString().slice(0, 16);
}

export default async function Home() {
  await connection();
  const until = new Date();
  const from = new Date(until.getTime() - 24 * 60 * 60 * 1000);
  const feeds = await loadFeeds(from, until);

  return (
    <main className="workspace">
      <header className="topbar">
        <a className="brand" href="/" aria-label="Cupcakes home">
          <span className="brand-mark">🧁</span> cupcakes
        </a>
        <span className="topbar-note">news console / local service</span>
      </header>

      <div className="columns">
        <aside className="panel service-panel" aria-label="Services">
          <div className="panel-heading">
            <h1>Services</h1>
          </div>
          <nav className="service-nav">
            <div className="service-group">
              <a className="service-link selected" href="#thairath">
                <span className="status-dot" /> Thairath
              </a>
              <div className="subservice-group">
                <a className="subservice-link selected" href="#feed">Thairath</a>
                <a className="subservice-link" href="#money">Thairath Money</a>
              </div>
            </div>
            <div className="service-group">
              <a className="service-link muted-link" href="#github">GitHub</a>
              <div className="subservice-group">
                <a className="subservice-link" href="#github">Repositories</a>
              </div>
            </div>
          </nav>
          <div className="service-footer">
            <span className="eyebrow">connection</span>
            <span><span className="status-dot" /> service ready</span>
          </div>
        </aside>

        <FeedPanel
          initialFeeds={feeds}
          defaultFrom={formatDateTimeInput(from)}
          defaultUntil={formatDateTimeInput(until)}
        />

        <SummaryPanel />
      </div>
    </main>
  );
}

