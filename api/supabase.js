const ALLOWED_TABLES = new Set([
  "alerts",
  "analysis_runs",
  "notification_history",
]);

function stripQuotes(raw) {
  if (!raw || typeof raw !== "string") return "";
  return raw.trim().replace(/^['"]+|['"]+$/g, "").trim();
}

function normalizeSupabaseUrl(raw) {
  const trimmed = stripQuotes(raw).replace(/\/+$/, "");
  if (!trimmed) return null;
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol !== "https:") return null;
    if (!parsed.hostname.endsWith(".supabase.co")) return null;
    return `${parsed.protocol}//${parsed.host}`;
  } catch {
    return null;
  }
}

function buildSupabaseHeaders(apiKey, extra = {}) {
  const headers = {
    apikey: apiKey,
    Accept: "application/json",
    ...extra,
  };
  if (!apiKey.startsWith("sb_publishable_")) {
    headers.Authorization = `Bearer ${apiKey}`;
  }
  return headers;
}

module.exports = async function handler(req, res) {
  res.setHeader("Cache-Control", "no-store, max-age=0");

  const query =
    req.query && Object.keys(req.query).length > 0
      ? req.query
      : Object.fromEntries(
          new URL(req.url || "/", "http://localhost").searchParams.entries()
        );

  const supabaseUrl = normalizeSupabaseUrl(
    process.env.SUPABASE_URL ||
      process.env.NEXT_PUBLIC_SUPABASE_URL ||
      process.env.VITE_SUPABASE_URL
  );
  const supabaseKey = stripQuotes(
    process.env.SUPABASE_KEY ||
      process.env.SUPABASE_ANON_KEY ||
      process.env.SUPABASE_PUBLISHABLE_KEY ||
      process.env.NEXT_PUBLIC_SUPABASE_KEY ||
      process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY ||
      process.env.NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY
  );

  if (req.method === "GET" && query.action === "status") {
    return res.status(200).json({
      configured: Boolean(supabaseUrl && supabaseKey),
      hasUrl: Boolean(supabaseUrl),
      hasKey: Boolean(supabaseKey),
      runtime: "vercel-nodejs",
    });
  }

  if (!supabaseUrl || !supabaseKey) {
    return res.status(200).json({
      configured: false,
      message:
        "Variables SUPABASE_URL et SUPABASE_KEY non configurées sur Vercel.",
    });
  }

  if (req.method === "GET" && query.action === "scientific_results") {
    try {
      const endpoint = `${supabaseUrl}/rest/v1/app_settings?key=eq.halbouni_hybrid_results_v1&select=value&limit=1`;
      const upstream = await fetch(endpoint, {
        headers: buildSupabaseHeaders(supabaseKey),
      });
      const text = await upstream.text();
      if (!upstream.ok) {
        return res.status(upstream.status).json({
          configured: true,
          error: `Erreur Supabase HTTP ${upstream.status}`,
          detail: text.slice(0, 300),
        });
      }
      const rows = text ? JSON.parse(text) : [];
      if (!Array.isArray(rows) || !rows.length || !rows[0].value) {
        return res.status(404).json({
          configured: true,
          found: false,
          error: "Résultats scientifiques non encore synchronisés dans Supabase.",
        });
      }
      const data = JSON.parse(rows[0].value);
      return res.status(200).json({
        configured: true,
        found: true,
        source: "supabase",
        data,
      });
    } catch (err) {
      return res.status(502).json({
        configured: true,
        error: "Erreur lors de la lecture des résultats scientifiques Supabase.",
        detail: String(err && err.message ? err.message : err),
      });
    }
  }

  try {
    if (req.method === "GET") {
      const table = String(query.table || "alerts");
      if (!ALLOWED_TABLES.has(table)) {
        return res.status(400).json({ error: "Table non autorisée." });
      }

      const limitRaw = Number(query.limit || 250);
      const limit = Number.isFinite(limitRaw)
        ? Math.min(Math.max(Math.trunc(limitRaw), 1), 1000)
        : 250;

      const orderCol =
        table === "alerts"
          ? "last_seen.desc"
          : table === "analysis_runs"
          ? "id.desc"
          : "id.desc";

      const endpoint = `${supabaseUrl}/rest/v1/${table}?select=*&order=${encodeURIComponent(
        orderCol
      )}&limit=${limit}`;

      const upstream = await fetch(endpoint, {
        headers: buildSupabaseHeaders(supabaseKey),
      });

      const text = await upstream.text();
      if (!upstream.ok) {
        return res.status(upstream.status).json({
          configured: true,
          error: `Erreur Supabase HTTP ${upstream.status}`,
          detail: text.slice(0, 300),
        });
      }

      const rows = text ? JSON.parse(text) : [];
      return res.status(200).json({
        configured: true,
        table,
        count: Array.isArray(rows) ? rows.length : 0,
        rows,
      });
    }

    if (req.method === "PATCH") {
      const body =
        typeof req.body === "string" ? JSON.parse(req.body || "{}") : req.body || {};
      const alertId = String(body.alert_id || "").trim();
      const status = String(body.status || "").trim();
      const allowedStatuses = new Set([
        "OPEN",
        "ACKNOWLEDGED",
        "RESOLVED",
        "FALSE_POSITIVE",
      ]);
      if (!alertId || !allowedStatuses.has(status)) {
        return res.status(400).json({ error: "Paramètres invalides." });
      }

      const endpoint = `${supabaseUrl}/rest/v1/alerts?alert_id=eq.${encodeURIComponent(
        alertId
      )}`;
      const upstream = await fetch(endpoint, {
        method: "PATCH",
        headers: buildSupabaseHeaders(supabaseKey, {
          "Content-Type": "application/json",
          Prefer: "return=representation",
        }),
        body: JSON.stringify({ status }),
      });

      const text = await upstream.text();
      if (!upstream.ok) {
        return res.status(upstream.status).json({
          error: `Erreur mise à jour Supabase HTTP ${upstream.status}`,
          detail: text.slice(0, 300),
        });
      }
      return res.status(200).json({ ok: true, alert_id: alertId, status });
    }

    return res.status(405).json({ error: "Méthode non supportée." });
  } catch (err) {
    return res.status(500).json({
      error: "Erreur interne passerelle Vercel-Supabase",
      detail: String(err && err.message ? err.message : err),
    });
  }
};
