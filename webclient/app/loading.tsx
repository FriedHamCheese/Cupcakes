export default function Loading() {
  return (
    <main className="workspace" aria-busy="true">
      <header className="topbar">
        <span className="brand"><span className="brand-mark">🧁</span> cupcakes</span>
        <span className="topbar-note">loading feed…</span>
      </header>
      <div className="columns">
        <aside className="panel service-panel" />
        <section className="panel feed-panel" />
        <aside className="panel summary-panel" />
      </div>
    </main>
  );
}
