export async function PATCH(request: Request) {
  const serverUrl = (process.env.THAIRATH_SERVER_URL ?? "http://127.0.0.1:5000").replace(/\/$/, "");
  let body: unknown;

  try {
    body = await request.json();
  } catch {
    return Response.json({ error: "Request body must be JSON." }, { status: 400 });
  }

  try {
    const response = await fetch(`${serverUrl}/scores`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      cache: "no-store",
    });
    const responseBody = await response.text();
    return new Response(responseBody, {
      status: response.status,
      headers: { "Content-Type": response.headers.get("Content-Type") ?? "application/json" },
    });
  } catch {
    return Response.json({ error: "Could not reach the Thairath service." }, { status: 502 });
  }
}
