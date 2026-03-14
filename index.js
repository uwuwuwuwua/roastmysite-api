/**
 * RoastMySite — Production Backend (Gemini Edition)
 * ──────────────────────────────────────────────────
 * Uses Google Gemini API instead of OpenAI.
 * Gemini 1.5 Flash is free up to 15 requests/min, 1500/day.
 * Get your free key at: aistudio.google.com
 */
 
"use strict";
 
require("dotenv").config();
 
const express   = require("express");
const cors      = require("cors");
const puppeteer = require("puppeteer");
const rateLimit = require("express-rate-limit");
const { GoogleGenerativeAI } = require("@google/generative-ai");
 
// ─── CONFIG ──────────────────────────────────────────────────────────────────
 
const CONFIG = {
  port:            process.env.PORT || 3000,
  geminiApiKey:    process.env.GEMINI_API_KEY,
  googleApiKey:    process.env.GOOGLE_API_KEY,   // optional, for PageSpeed
  nodeEnv:         process.env.NODE_ENV || "development",
  scrapeTimeoutMs: 20_000,
  aiRetryAttempts: 2,
  rateLimitWindow: 60 * 60 * 1000, // 1 hour
  rateLimitMax:    10,
};
 
if (!CONFIG.geminiApiKey) {
  console.error("❌  GEMINI_API_KEY is not set.");
  console.error("    Get a free key at: https://aistudio.google.com");
  process.exit(1);
}
 
// ─── GEMINI CLIENT ───────────────────────────────────────────────────────────
// gemini-1.5-flash: free tier, fast, more than good enough for this use case.
// gemini-1.5-pro:   better reasoning, still has a free tier (slower).
 
const genAI = new GoogleGenerativeAI(CONFIG.geminiApiKey);
const geminiModel = genAI.getGenerativeModel({
  model: "gemini-1.5-flash",
  generationConfig: {
    temperature:      0.6,
    responseMimeType: "application/json", // forces pure JSON — no markdown fences
  },
});
 
// ─── CUSTOM ERROR CLASS ───────────────────────────────────────────────────────
 
class AppError extends Error {
  constructor(message, code = "UNKNOWN_ERROR", status = 500) {
    super(message);
    this.code   = code;
    this.status = status;
  }
}
 
// ─── BROWSER POOL ─────────────────────────────────────────────────────────────
 
let browser = null;
 
async function getBrowser() {
  if (!browser || !browser.connected) {
    browser = await puppeteer.launch({
      headless: "new",
      args: [
        "--no-sandbox",
        "--disable-setuid-sandbox",
        "--disable-dev-shm-usage",
        "--disable-gpu",
      ],
    });
    console.log("🌐 Browser launched");
  }
  return browser;
}
 
async function closeBrowser() {
  if (browser) {
    await browser.close();
    browser = null;
    console.log("🌐 Browser closed");
  }
}
 
// ─── VALIDATION ──────────────────────────────────────────────────────────────
 
const BLOCKED_HOSTS = [
  "localhost", "127.0.0.1", "0.0.0.0", "::1",
  "169.254.", "10.", "192.168.", "172.",
];
 
function validateAndNormaliseUrl(raw) {
  if (!raw || typeof raw !== "string") {
    throw new AppError("URL is required.", "MISSING_URL", 400);
  }
 
  const trimmed = raw.trim();
  if (trimmed.length > 2048) {
    throw new AppError("URL is too long.", "URL_TOO_LONG", 400);
  }
 
  const withScheme = trimmed.startsWith("http") ? trimmed : "https://" + trimmed;
 
  let parsed;
  try {
    parsed = new URL(withScheme);
  } catch {
    throw new AppError("Invalid URL format.", "INVALID_URL", 400);
  }
 
  if (!["http:", "https:"].includes(parsed.protocol)) {
    throw new AppError("Only HTTP and HTTPS URLs are allowed.", "INVALID_PROTOCOL", 400);
  }
 
  const host = parsed.hostname.toLowerCase();
  if (BLOCKED_HOSTS.some((b) => host.startsWith(b) || host === b)) {
    throw new AppError("Private or local URLs are not allowed.", "BLOCKED_URL", 400);
  }
 
  return parsed.href;
}
 
// ─── SCRAPER ─────────────────────────────────────────────────────────────────
 
async function scrapeSite(url) {
  const b    = await getBrowser();
  const page = await b.newPage();
 
  await page.setRequestInterception(true);
  page.on("request", (req) => {
    if (["image", "media", "font"].includes(req.resourceType())) {
      req.abort();
    } else {
      req.continue();
    }
  });
 
  await page.setViewport({ width: 1280, height: 800 });
  await page.setUserAgent(
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
  );
 
  try {
    await page.goto(url, {
      waitUntil: "domcontentloaded",
      timeout:   CONFIG.scrapeTimeoutMs,
    });
 
    await new Promise((r) => setTimeout(r, 1500));
 
    const data = await page.evaluate(() => {
      const texts = (sel, limit) =>
        [...document.querySelectorAll(sel)]
          .map((el) => (el.innerText || "").trim())
          .filter(Boolean)
          .slice(0, limit ?? Infinity);
 
      const getMeta = (name) =>
        document.querySelector(`meta[name="${name}"]`)?.content ||
        document.querySelector(`meta[property="${name}"]`)?.content ||
        "";
 
      const bodyHtml    = document.body?.innerHTML?.toLowerCase() || "";
      const bodyText    = document.body?.innerText || "";
      const trustWords  = ["review", "testimonial", "guarantee", "trusted", "verified", "rated", "customers", "★", "⭐"];
      const ctaKeywords = ["sign up", "get started", "try", "buy", "start", "join", "subscribe", "book", "contact", "download"];
      const allLinks    = texts("button, a", 40);
 
      return {
        title:      document.title || "",
        metaDesc:   getMeta("description"),
        ogTitle:    getMeta("og:title"),
        h1:         texts("h1"),
        h2:         texts("h2", 6),
        buttons:    allLinks.slice(0, 20),
        bodyText:   bodyText.slice(0, 3000),
        hasHttps:   location.protocol === "https:",
        trustCount: trustWords.filter((w) => bodyHtml.includes(w)).length,
        ctaCount:   allLinks.filter((t) => ctaKeywords.some((k) => t.toLowerCase().includes(k))).length,
        hasForm:    document.querySelectorAll("form").length > 0,
        imageCount: document.querySelectorAll("img").length,
        wordCount:  bodyText.split(/\s+/).filter(Boolean).length,
      };
    });
 
    // Re-enable images just for the screenshot
    await page.setRequestInterception(false);
    const screenshot = await page.screenshot({
      encoding: "base64",
      fullPage:  false,
      type:      "jpeg",
      quality:   80,
    });
 
    await page.close();
    return { ...data, screenshot };
 
  } catch (err) {
    await page.close();
    if (err instanceof AppError) throw err;
    throw new AppError(
      `Could not load page: ${err.message}`,
      "SCRAPE_FAILED",
      422
    );
  }
}
 
// ─── PAGE SPEED ───────────────────────────────────────────────────────────────
 
async function getPageSpeed(url) {
  if (!CONFIG.googleApiKey) {
    return { performanceScore: null, loadTime: null, mobileFriendly: null, fcp: null };
  }
 
  try {
    const endpoint =
      `https://www.googleapis.com/pagespeedonline/v5/runPagespeed` +
      `?url=${encodeURIComponent(url)}&key=${CONFIG.googleApiKey}&strategy=mobile`;
 
    const res  = await fetch(endpoint, { signal: AbortSignal.timeout(10_000) });
    const json = await res.json();
 
    if (json.error) {
      console.warn("PageSpeed API error:", json.error.message);
      return { performanceScore: null, loadTime: null, mobileFriendly: null, fcp: null };
    }
 
    const cats   = json.lighthouseResult?.categories;
    const audits = json.lighthouseResult?.audits;
 
    return {
      performanceScore: Math.round((cats?.performance?.score  ?? 0) * 100),
      loadTime:         audits?.interactive?.displayValue      ?? null,
      mobileFriendly:   Math.round((cats?.["best-practices"]?.score ?? 0) * 100),
      fcp:              audits?.["first-contentful-paint"]?.displayValue ?? null,
    };
  } catch (err) {
    console.warn("PageSpeed fetch failed:", err.message);
    return { performanceScore: null, loadTime: null, mobileFriendly: null, fcp: null };
  }
}
 
// ─── AI ANALYSIS (GEMINI) ────────────────────────────────────────────────────
 
function buildPrompt(siteData, speedData) {
  return `
You are a brutally honest conversion rate optimisation (CRO) expert with 15 years of experience.
Analyse this website data and return ONLY a valid JSON object — no explanation, no markdown.
 
── SITE DATA ──────────────────────────────────────────
Title:               ${siteData.title           || "MISSING"}
Meta description:    ${siteData.metaDesc        || "MISSING"}
H1 tags:             ${siteData.h1.join(" | ")  || "NONE"}
H2 tags:             ${siteData.h2.join(" | ")  || "NONE"}
CTA buttons:         ${siteData.buttons.join(" | ") || "NONE"}
Has HTTPS:           ${siteData.hasHttps}
Trust signals found: ${siteData.trustCount}
CTA keywords found:  ${siteData.ctaCount}
Has a form:          ${siteData.hasForm}
Word count:          ${siteData.wordCount}
Image count:         ${siteData.imageCount}
Body text:           ${siteData.bodyText}
 
── SPEED DATA ─────────────────────────────────────────
Performance score:   ${speedData.performanceScore ?? "unavailable"}/100
Load time:           ${speedData.loadTime         ?? "unavailable"}
Mobile score:        ${speedData.mobileFriendly   ?? "unavailable"}/100
First contentful:    ${speedData.fcp              ?? "unavailable"}
 
── REQUIRED JSON SCHEMA ───────────────────────────────
{
  "overallScore": <integer 0-100>,
  "verdict": "<2 punchy sentences. Name the single biggest problem. Be specific to THIS site, not generic.>",
  "modules": {
    "firstImpression":   { "score": <0-100>, "issues": ["<specific issue>", "<specific issue>", "<specific issue>"] },
    "conversionKillers": { "score": <0-100>, "issues": ["<specific issue>", "<specific issue>", "<specific issue>"] },
    "trustScore":        { "score": <0-100>, "issues": ["<specific issue>", "<specific issue>", "<specific issue>"] },
    "designQuality":     { "score": <0-100>, "issues": ["<specific issue>", "<specific issue>", "<specific issue>"] },
    "seoScore":          { "score": <0-100>, "issues": ["<specific issue>", "<specific issue>", "<specific issue>"] }
  },
  "headlineFix": {
    "before": "<exact current H1 or page title>",
    "after":  "<rewritten headline — specific, benefit-driven, under 12 words>"
  },
  "quickWins": [
    "<most impactful single fix they can do today>",
    "<second quick win>",
    "<third quick win>"
  ]
}
`.trim();
}
 
async function analyseWithAI(siteData, speedData) {
  const prompt = buildPrompt(siteData, speedData);
 
  for (let attempt = 1; attempt <= CONFIG.aiRetryAttempts; attempt++) {
    try {
      const result = await geminiModel.generateContent(prompt);
      const raw    = result.response.text();
 
      // Gemini with responseMimeType:"application/json" returns clean JSON,
      // but strip fences anyway as a safety net
      const clean  = raw.replace(/^```(?:json)?|```$/gm, "").trim();
      const parsed = JSON.parse(clean);
 
      // Shape validation
      if (
        typeof parsed.overallScore !== "number" ||
        !parsed.modules ||
        !parsed.headlineFix ||
        !Array.isArray(parsed.quickWins)
      ) {
        throw new Error("Response missing required fields");
      }
 
      return parsed;
 
    } catch (err) {
      console.warn(`Gemini attempt ${attempt} failed: ${err.message}`);
      if (attempt === CONFIG.aiRetryAttempts) {
        throw new AppError(
          "AI analysis failed. Please try again in a moment.",
          "AI_FAILED",
          503
        );
      }
      await new Promise((r) => setTimeout(r, 1000));
    }
  }
}
 
// ─── EXPRESS APP ─────────────────────────────────────────────────────────────
 
const app = express();
 
app.use(cors({
  origin: CONFIG.nodeEnv === "production"
    ? process.env.FRONTEND_URL || "*"
    : "*",
}));
 
app.use(express.json({ limit: "10kb" }));
 
app.use((req, _res, next) => {
  console.log(`${new Date().toISOString()}  ${req.method}  ${req.path}`);
  next();
});
 
// ─── RATE LIMITER ─────────────────────────────────────────────────────────────
 
const roastLimiter = rateLimit({
  windowMs:        CONFIG.rateLimitWindow,
  max:             CONFIG.rateLimitMax,
  standardHeaders: true,
  legacyHeaders:   false,
  message: {
    error: "Too many roasts from this IP. Come back in an hour.",
    code:  "RATE_LIMITED",
  },
});
 
// ─── ROUTES ───────────────────────────────────────────────────────────────────
 
app.get("/health", (_req, res) => {
  res.json({
    status:       "ok",
    uptime:       process.uptime(),
    browserReady: browser?.connected ?? false,
    ai:           "gemini-1.5-flash",
    timestamp:    new Date().toISOString(),
  });
});
 
app.get("/", (_req, res) => {
  res.json({ status: "RoastMySite API 🔥", ai: "gemini-1.5-flash", version: "1.0.0" });
});
 
app.post("/roast", roastLimiter, async (req, res) => {
  let url;
 
  try {
    url = validateAndNormaliseUrl(req.body?.url);
  } catch (err) {
    return res.status(err.status || 400).json({ error: err.message, code: err.code });
  }
 
  try {
    console.log(`🔍 Scraping: ${url}`);
    const [siteData, speedData] = await Promise.all([
      scrapeSite(url),
      getPageSpeed(url),
    ]);
 
    console.log(`🤖 Gemini analysing: ${url}`);
    const report = await analyseWithAI(siteData, speedData);
 
    return res.json({
      url,
      screenshot: siteData.screenshot,
      speed:      speedData,
      report,
      analysedAt: new Date().toISOString(),
    });
 
  } catch (err) {
    console.error(`Roast error [${err.code || "UNKNOWN"}]:`, err.message);
    return res.status(err.status || 500).json({
      error: err.message || "Something went wrong. Please try again.",
      code:  err.code    || "SERVER_ERROR",
    });
  }
});
 
app.use((_req, res) => {
  res.status(404).json({ error: "Route not found", code: "NOT_FOUND" });
});
 
app.use((err, _req, res, _next) => {
  console.error("Unhandled express error:", err);
  res.status(500).json({ error: "Internal server error", code: "SERVER_ERROR" });
});
 
// ─── START ────────────────────────────────────────────────────────────────────
 
const server = app.listen(CONFIG.port, async () => {
  console.log(`\n🔥 RoastMySite (Gemini) running on port ${CONFIG.port}`);
  console.log(`   ENV:     ${CONFIG.nodeEnv}`);
  console.log(`   Gemini:  ${CONFIG.geminiApiKey ? "✅ connected" : "❌ MISSING KEY"}`);
  console.log(`   Google:  ${CONFIG.googleApiKey ? "✅ PageSpeed enabled" : "⚠️  not set (speed scores disabled)"}`);
  await getBrowser();
});
 
// ─── GRACEFUL SHUTDOWN ────────────────────────────────────────────────────────
 
async function shutdown(signal) {
  console.log(`\n${signal} — shutting down gracefully`);
  server.close(async () => {
    await closeBrowser();
    console.log("✅ Shutdown complete");
    process.exit(0);
  });
  setTimeout(() => process.exit(1), 10_000);
}
 
process.on("SIGTERM", () => shutdown("SIGTERM"));
process.on("SIGINT",  () => shutdown("SIGINT"));
process.on("unhandledRejection", (reason) => {
  console.error("Unhandled rejection:", reason);
});