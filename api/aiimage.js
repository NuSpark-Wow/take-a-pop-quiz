// "See a Realistic AI Image" — makes one realistic picture with Gemini when the learner taps the button.
// Mr. Paul writes the picture description while writing the lesson (the "ai_image" field in ask.js),
// so the picture always matches the topic. Nothing is saved: the picture goes straight to the page.
//
// Vercel settings:
//   GEMINI_API_KEY        required (your Google AI Studio key)
//   GEMINI_IMAGE_MODEL    optional (default gemini-2.5-flash-image)

const IMAGE_MODEL = process.env.GEMINI_IMAGE_MODEL || "gemini-2.5-flash-image";
const BAD = /\b(nude|naked|nsfw|sex|erotic|corpse|gore|blood|weapon|gun|bomb|explosive|execution|torture|drug)\b/i;

module.exports = async (req, res) => {
  res.setHeader("Cache-Control", "no-store");
  if (req.method === "OPTIONS") { res.statusCode = 204; return res.end(); }
  if (req.method !== "POST") return json(res, 405, { error: "Method not allowed" });
  if (!(await require("./_lwgate")(req, res, "pop-quiz"))) return;
  if (!allowedRequest(req)) return json(res, 403, { error: "not_allowed", message: "This tool only works on NuSpark websites." });
  if (!process.env.GEMINI_API_KEY) return json(res, 500, { error: "Realistic AI images aren't set up yet." });

  let body = req.body || {};
  if (typeof body === "string") { try { body = JSON.parse(body); } catch (e) { body = {}; } }
  const prompt = String(body.prompt || "").replace(/\s+/g, " ").trim().slice(0, 1500);
  if (prompt.length < 10 || BAD.test(prompt)) return json(res, 400, { error: "No picture to make for this one." });

  const change = String(body.change || "").replace(/\s+/g, " ").trim().slice(0, 400);
  const edit = body.edit && /^image\/(png|jpeg|webp)$/.test(String(body.edit.type || "")) && body.edit.data ? body.edit : null;
  if (change && BAD.test(change)) return json(res, 400, { error: "That change can't be made." });
  const rules = "Photorealistic and technically accurate, in full natural color (not black and white, not a sketch). Show the parts in their true positions. Absolutely no text, labels, letters, numbers, logos or watermarks anywhere in the picture. No people. Family-friendly.";
  const parts = edit && change
    ? [{ text: `Edit this picture. Make this change: ${change}\nKeep everything else the same unless the change says otherwise. The picture shows: ${prompt}\n${rules}` }, { inline_data: { mime_type: edit.type, data: edit.data } }]
    : [{ text: prompt + "\n\n" + rules }];
  try {
    const r = await fetch(`https://generativelanguage.googleapis.com/v1beta/models/${IMAGE_MODEL}:generateContent`, {
      method: "POST",
      headers: { "x-goog-api-key": process.env.GEMINI_API_KEY, "Content-Type": "application/json" },
      body: JSON.stringify({ contents: [{ role: "user", parts }], generationConfig: { responseModalities: ["TEXT", "IMAGE"] } }),
    });
    const data = await r.json();
    if (!r.ok) { console.error("gemini error:", JSON.stringify(data).slice(0, 400)); return json(res, 502, { error: "The picture couldn't be made this time. Please try again." }); }
    const outParts = (data && data.candidates && data.candidates[0] && data.candidates[0].content && data.candidates[0].content.parts) || [];
    const img = outParts.map(p => p.inlineData || p.inline_data).find(d => d && d.data);
    if (!img) return json(res, 200, { declined: true, error: "The picture AI couldn't make this one. Try again, or try another topic." });
    return json(res, 200, { type: img.mimeType || img.mime_type || "image/png", data: img.data });
  } catch (e) {
    console.error("aiimage error:", e && e.message);
    return json(res, 502, { error: "The picture couldn't be made this time. Please try again." });
  }
};

function json(res, code, obj) {
  res.statusCode = code;
  res.setHeader("content-type", "application/json");
  res.end(JSON.stringify(obj));
}

// ---------- website lock (same as the rest of this tool) ----------
function allowedRequest(req) {
  if (String(process.env.LOCK_OFF || "") === "1") return true;
  const sites = ["nusparkpublishing.com", "nusparkmarketing.com", "nusparklearnwow.com"]
    .concat(String(process.env.ALLOWED_SITES || "").split(",").map(s => s.trim().toLowerCase().replace(/^https?:\/\//, "").replace(/\/.*$/, "")).filter(Boolean));
  const host = String(req.headers["x-forwarded-host"] || req.headers.host || "").toLowerCase().split(":")[0];
  const ok = u => {
    try {
      const h = new URL(u).hostname.toLowerCase();
      return h === host || h === "localhost" || h === "127.0.0.1" || sites.some(d => h === d || h.endsWith("." + d));
    } catch (e) { return false; }
  };
  const origin = req.headers.origin, ref = req.headers.referer || req.headers.referrer;
  if (origin && origin !== "null") return ok(origin);
  if (ref) return ok(ref);
  return false;
}
