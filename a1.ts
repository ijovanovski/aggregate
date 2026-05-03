import { Ollama } from "ollama";
import { existsSync, readFileSync, writeFileSync, unlinkSync } from "fs";
import { resolve } from "path";
import { spawn, type ChildProcess } from "child_process";
import puppeteer from "puppeteer";
import sharp from "sharp";
import Parser from "rss-parser";
import Database from "better-sqlite3";
import cron, { type ScheduledTask } from "node-cron";

const client = new Ollama();

// ---------------------------------------------------------------------------
// llama-server  — OpenAI-compatible REST wrapper around the Homebrew build
// ---------------------------------------------------------------------------
const GEMMA4_GGUF = resolve(
  "/Users/ijovanovski/llama-models/gemma-4-E2B-it-Uncensored-MAX.Q8_0.gguf",
);
const LLAMA_SERVER_PORT = 8765;
const LLAMA_SERVER_URL = `http://127.0.0.1:${LLAMA_SERVER_PORT}`;

let _llamaServerProc: ChildProcess | null = null;

async function ensureLlamaServer(): Promise<void> {
  // If already running, ping it
  if (_llamaServerProc) {
    try {
      const r = await fetch(`${LLAMA_SERVER_URL}/health`);
      if (r.ok) return;
    } catch {
      // fall through and restart
    }
  }

  // Check if something is already listening on the port
  try {
    const r = await fetch(`${LLAMA_SERVER_URL}/health`);
    if (r.ok) return;
  } catch {
    // not running yet
  }

  console.log("🦙  Starting llama-server…");
  _llamaServerProc = spawn(
    "/opt/homebrew/bin/llama-server",
    [
      "-m",
      GEMMA4_GGUF,
      "--port",
      String(LLAMA_SERVER_PORT),
      "-ngl",
      "99",
      "--no-mmap",
    ],
    { stdio: ["ignore", "pipe", "pipe"] },
  );

  _llamaServerProc.stderr?.on("data", (d: Buffer) => {
    const line = d.toString().trim();
    if (line.includes("server listening") || line.includes("model loaded")) {
      console.log(`  [llama-server] ${line}`);
    }
  });

  // Wait until /health returns OK (up to 60s)
  const deadline = Date.now() + 60_000;
  while (Date.now() < deadline) {
    await new Promise((r) => setTimeout(r, 500));
    try {
      const r = await fetch(`${LLAMA_SERVER_URL}/health`);
      if (r.ok) {
        console.log("✅  llama-server ready\n");
        return;
      }
    } catch {
      // still starting
    }
  }
  throw new Error("llama-server failed to start within 60s");
}

async function llamaChat(
  messages: Array<{ role: string; content: string }>,
  onChunk?: (text: string) => void,
): Promise<string> {
  await ensureLlamaServer();

  const stream = onChunk !== undefined;
  const resp = await fetch(`${LLAMA_SERVER_URL}/v1/chat/completions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model: "gemma4-2b", messages, stream }),
  });

  if (!resp.ok) {
    throw new Error(`llama-server error: ${resp.status} ${await resp.text()}`);
  }

  if (!stream) {
    const json = (await resp.json()) as {
      choices: Array<{ message: { content: string } }>;
    };
    return json.choices[0]?.message?.content?.trim() ?? "";
  }

  // SSE streaming
  const reader = resp.body!.getReader();
  const decoder = new TextDecoder();
  let full = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    const chunk = decoder.decode(value, { stream: true });
    for (const line of chunk.split("\n")) {
      if (!line.startsWith("data: ")) continue;
      const data = line.slice(6).trim();
      if (data === "[DONE]") break;
      try {
        const parsed = JSON.parse(data) as {
          choices: Array<{ delta: { content?: string } }>;
        };
        const text = parsed.choices[0]?.delta?.content ?? "";
        if (text) {
          onChunk!(text);
          full += text;
        }
      } catch {
        // partial JSON, skip
      }
    }
  }
  return full;
}

/** Simple timer utility */
const timer = {
  start: () => performance.now(),
  end: (start: number, label: string) => {
    const ms = (performance.now() - start).toFixed(0);
    console.log(`⏱️  ${label}: ${ms}ms`);
    return parseInt(ms);
  },
};

/**
 * Convert any image buffer to optimized format for vision model.
 * @param buffer - Raw image buffer
 * @param maxDim - Max width/height in pixels (default: 1024)
 * @param quality - JPEG quality 1-100 (default: 85)
 */
async function prepareImage(
  buffer: Buffer,
  maxDim = 1024,
  quality = 85,
): Promise<{ base64: string; sizeKB: number }> {
  const t = timer.start();
  const processed = await sharp(buffer)
    .resize({
      width: maxDim,
      height: maxDim,
      fit: "inside",
      withoutEnlargement: true,
    })
    .jpeg({ quality })
    .toBuffer();
  const sizeKB = Math.round(processed.length / 1024);
  timer.end(t, `Image processing (${maxDim}px, q${quality}, ${sizeKB}KB)`);
  return { base64: processed.toString("base64"), sizeKB };
}

export const answerMyQuestion = async (question: string) => {
  await llamaChat([{ role: "user", content: question }], (text) =>
    process.stdout.write(text),
  );
  console.log();
};

/**
 * Ask a question about an image.
 * @param question - The question to ask about the image
 * @param imagePath - Local file path or a URL to an image
 * @param model - Ollama vision model to use (default: qwen2.5vl:7b)
 */
export const answerWithImage = async (
  question: string,
  imagePath: string,
  model = "gemma4:2b",
) => {
  const totalStart = timer.start();
  let imageData: string;

  if (imagePath.startsWith("http://") || imagePath.startsWith("https://")) {
    // Fetch remote image and convert to PNG
    const fetchStart = timer.start();
    const response = await fetch(imagePath, {
      headers: {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)",
      },
    });
    const contentType = response.headers.get("content-type") ?? "";
    const buffer = Buffer.from(await response.arrayBuffer());
    timer.end(fetchStart, `Fetch image (${contentType})`);
    imageData = (await prepareImage(buffer)).base64;
  } else {
    // Read local file and convert to PNG
    const readStart = timer.start();
    const buffer = readFileSync(resolve(imagePath));
    timer.end(readStart, "Read local file");
    imageData = (await prepareImage(buffer)).base64;
  }

  console.log(`\nAsking: "${question}"\nImage: ${imagePath}\n`);

  const inferStart = timer.start();
  const stream = await client.chat({
    model,
    messages: [
      {
        role: "user",
        content: question,
        images: [imageData],
      },
    ],
    think: false,
    stream: true,
  });

  let firstTokenTime: number | null = null;
  for await (const chunk of stream) {
    if (firstTokenTime === null) {
      firstTokenTime = timer.end(inferStart, "Time to first token (TTFT)");
    }
    process.stdout.write(chunk.message.content);
  }
  timer.end(inferStart, "Total inference time");
  timer.end(totalStart, "TOTAL");
  console.log("\n");
};

/**
 * Benchmark different compression settings for an image.
 */
// export const benchmarkCompression = async (imagePath: string) => {
//   let buffer: Buffer;
//   if (imagePath.startsWith("http://") || imagePath.startsWith("https://")) {
//     const response = await fetch(imagePath, {
//       headers: {
//         "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)",
//       },
//     });
//     buffer = Buffer.from(await response.arrayBuffer());
//   } else {
//     buffer = readFileSync(resolve(imagePath));
//   }

//   const settings = [
//     { maxDim: 1024, quality: 85 },
//     { maxDim: 768, quality: 85 },
//     { maxDim: 512, quality: 85 },
//     { maxDim: 512, quality: 60 },
//     { maxDim: 384, quality: 60 },
//   ];

//   console.log("\n📊 Compression Benchmark\n");
//   console.log("| Resolution | Quality | Size (KB) |");
//   console.log("|------------|---------|-----------|");

//   for (const { maxDim, quality } of settings) {
//     const { sizeKB } = await prepareImage(buffer, maxDim, quality);
//     console.log(`| ${maxDim}px     | ${quality}      | ${sizeKB}KB       |`);
//   }

//   console.log("\n");
// };

/**
 * Extract invoice properties from an image and return as JSON.
 * @param imagePath - Local file path or a URL to an invoice image
 * @param model - Ollama vision model to use (default: qwen2.5vl:7b)
 */
// export const extractInvoiceToJson = async (
//   imagePath: string,
//   model = "gemma4:2b",
//   maxDim = 1024, // Keep high resolution for best OCR accuracy
//   quality = 85,
// ) => {
//   const totalStart = timer.start();
//   let imageData: string;

//   if (imagePath.startsWith("http://") || imagePath.startsWith("https://")) {
//     const fetchStart = timer.start();
//     const response = await fetch(imagePath, {
//       headers: {
//         "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)",
//       },
//     });
//     const buffer = Buffer.from(await response.arrayBuffer());
//     timer.end(fetchStart, "Fetch image");
//     imageData = (await prepareImage(buffer, maxDim, quality)).base64;
//   } else {
//     const readStart = timer.start();
//     const buffer = readFileSync(resolve(imagePath));
//     timer.end(readStart, "Read local file");
//     imageData = (await prepareImage(buffer, maxDim, quality)).base64;
//   }

//   console.log(`\nExtracting invoice data from: ${imagePath}\n`);

//   const prompt = `Analyze this invoice image and extract all information into a JSON object with the following structure:
// {
//   "vendor": {
//     "name": "",
//     "address": "",
//     "phone": "",
//     "email": "",
//     "website": ""
//   },
//   "customer": {
//     "name": "",
//     "address": "",
//     "phone": "",
//     "email": ""
//   },
//   "invoice": {
//     "number": "",
//     "date": "",
//     "dueDate": "",
//     "currency": ""
//   },
//   "items": [
//     {
//       "description": "",
//       "quantity": 1,
//       "unitPrice": 0,
//       "total": 0
//     }
//   ],
//   "subtotal": 0,
//   "discount": { "percentage": 0, "amount": 0 },
//   "tax": { "percentage": 0, "amount": 0 },
//   "total": 0,
//   "paymentTerms": "",
//   "notes": ""
// }

// Return ONLY the JSON object, no markdown, no explanation.`;

//   const inferStart = timer.start();
//   const result = await client.chat({
//     model,
//     messages: [{ role: "user", content: prompt, images: [imageData] }],
//     think: false,
//     stream: false,
//     format: "json",
//   });
//   timer.end(inferStart, "Ollama inference");

//   // Strip markdown code fences if present
//   let content = result.message.content.trim();
//   content = content.replace(/^```(?:json)?\n?/i, "").replace(/\n?```$/i, "");
//   timer.end(totalStart, "TOTAL");

//   try {
//     const json = JSON.parse(content);
//     console.log(JSON.stringify(json, null, 2));
//     return json;
//   } catch {
//     console.log("Raw response:", content);
//     return content;
//   }
// };

/**
 * Screenshot a webpage and analyze it with the vision model.
 * @param question - The question to ask about the page
 * @param pageUrl - URL of the webpage to screenshot
 * @param model - Ollama vision model to use (default: qwen2.5vl:7b)
 */
// export const analyzeWebpage = async (
//   question: string,
//   pageUrl: string,
//   model = "gemma4:2b",
// ) => {
//   const totalStart = timer.start();
//   console.log(`\nScreenshotting: ${pageUrl}\n`);

//   const browserStart = timer.start();
//   const browser = await puppeteer.launch({ headless: true });
//   const page = await browser.newPage();
//   await page.setViewport({ width: 1440, height: 900 });
//   await page.setUserAgent(
//     "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
//   );
//   await page.setExtraHTTPHeaders({ "Accept-Language": "en-US,en;q=0.9" });
//   timer.end(browserStart, "Browser launch + setup");

//   const navStart = timer.start();
//   await page.goto(pageUrl, { waitUntil: "networkidle2", timeout: 30000 });
//   // Extra wait for JS-rendered content
//   await new Promise((r) => setTimeout(r, 2000));
//   timer.end(navStart, "Page navigation + load");

//   const screenshotStart = timer.start();
//   const screenshotBuffer = await page.screenshot({
//     fullPage: false,
//     type: "png",
//   });
//   timer.end(screenshotStart, "Screenshot capture");

//   // Save screenshot so you can inspect what the browser actually loaded
//   writeFileSync(resolve("last-screenshot.png"), screenshotBuffer);
//   console.log("Screenshot saved → last-screenshot.png\n");
//   await browser.close();

//   const imageData = Buffer.from(screenshotBuffer).toString("base64");

//   console.log(`Asking: "${question}"\n`);

//   const inferStart = timer.start();
//   const stream = await client.chat({
//     model,
//     messages: [{ role: "user", content: question, images: [imageData] }],
//     think: false,
//     stream: true,
//   });

//   let firstTokenTime: number | null = null;
//   for await (const chunk of stream) {
//     if (firstTokenTime === null) {
//       firstTokenTime = timer.end(inferStart, "Time to first token (TTFT)");
//     }
//     process.stdout.write(chunk.message.content);
//   }
//   timer.end(inferStart, "Total inference time");
//   timer.end(totalStart, "TOTAL");
//   console.log("\n");
// };

// ---------------------------------------------------------------------------
// NEWS AGENT — fetch front-page headlines from global RSS feeds every 5 min
// ---------------------------------------------------------------------------

const rssParser = new Parser<
  Record<string, unknown>,
  {
    "media:content"?: { $?: { url?: string } };
    "media:thumbnail"?: { $?: { url?: string } };
    "media:group"?: {
      "media:thumbnail"?: { $?: { url?: string } } | { $?: { url?: string } }[];
    };
  }
>({
  headers: { "User-Agent": "Mozilla/5.0 (compatible; NewsBot/1.0)" },
  customFields: {
    item: ["media:content", "media:thumbnail", "media:group"],
  },
});

const NEWS_SOURCES = [
  { name: "BBC News", url: "https://feeds.bbci.co.uk/news/rss.xml" },
  { name: "NPR News", url: "https://feeds.npr.org/1001/rss.xml" },
  { name: "ABC News", url: "https://abcnews.go.com/abcnews/topstories" },
  { name: "CNN", url: "https://rss.cnn.com/rss/edition.rss" },
  { name: "The Guardian", url: "https://www.theguardian.com/world/rss" },
  { name: "Al Jazeera", url: "https://www.aljazeera.com/xml/rss/all.xml" },
  {
    name: "NY Times",
    url: "https://rss.nytimes.com/services/xml/rss/nyt/HomePage.xml",
  },
  { name: "DW News", url: "https://rss.dw.com/xml/rss-en-all" },

  // Requested Sources
  { name: "RT News", url: "https://www.rt.com/rss/" },
  {
    name: "CNBC",
    url: "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=401&id=10000311",
  },
  { name: "FOX News", url: "http://feeds.foxnews.com/foxnews/latest" },
  {
    name: "Bloomberg Markets",
    url: "https://feeds.bloomberg.com/markets/news.rss",
  },

  // Popular in Twitter (X) Community
  {
    name: "Reuters",
    url: "https://www.reutersagency.com/feed/?best-topics=top-news&post_type=best",
  },
  {
    name: "WSJ World News",
    url: "https://feeds.a.dj.com/rss/RSSWorldNews.xml",
  },
  { name: "The Verge", url: "https://www.theverge.com/rss/index.xml" },
  { name: "Breitbart", url: "https://feeds.feedburner.com/breitbart" },
  { name: "New York Post", url: "https://nypost.com/feed/" },
];

interface NewsItem {
  source: string;
  title: string;
  link: string;
  pubDate: string;
  snippet: string;
  imageUrl: string;
}

function extractImageUrl(item: {
  enclosure?: { url?: string; type?: string };
  "media:content"?: { $?: { url?: string } };
  "media:thumbnail"?: { $?: { url?: string } };
  "media:group"?: {
    "media:thumbnail"?: { $?: { url?: string } } | { $?: { url?: string } }[];
  };
}): string {
  // 1. media:content (most common in modern feeds)
  const mc = item["media:content"]?.$?.url;
  if (mc) return mc;
  // 2. media:thumbnail
  const mt = item["media:thumbnail"]?.$?.url;
  if (mt) return mt;
  // 3. media:group > media:thumbnail
  const mg = item["media:group"]?.["media:thumbnail"];
  if (mg) {
    const thumb = Array.isArray(mg) ? mg[0] : mg;
    if (thumb?.$?.url) return thumb.$.url;
  }
  // 4. enclosure (podcasts / image attachments)
  if (item.enclosure?.url && item.enclosure.type?.startsWith("image/")) {
    return item.enclosure.url;
  }
  return "";
}

async function fetchNewsHeadlines(maxPerSource = 50): Promise<NewsItem[]> {
  const results = await Promise.allSettled(
    NEWS_SOURCES.map(async (source) => {
      const feed = await rssParser.parseURL(source.url);
      return feed.items.slice(0, maxPerSource).map((item) => ({
        source: source.name,
        title: (item.title ?? "(no title)").trim(),
        link: item.link ?? "",
        pubDate: item.pubDate ?? item.isoDate ?? new Date().toISOString(),
        snippet: (item.contentSnippet ?? item.summary ?? item.content ?? "")
          .replace(/<[^>]+>/g, "") // strip any residual HTML tags
          .replace(/\s+/g, " ")
          .trim()
          .slice(0, 600),
        imageUrl: extractImageUrl(item),
      }));
    }),
  );

  const headlines: NewsItem[] = [];
  for (const result of results) {
    if (result.status === "fulfilled") {
      headlines.push(...result.value);
    } else {
      console.warn("⚠️  Feed failed:", result.reason?.message ?? result.reason);
    }
  }

  // Sort newest-first
  headlines.sort(
    (a, b) => new Date(b.pubDate).getTime() - new Date(a.pubDate).getTime(),
  );
  return headlines;
}

// ---------------------------------------------------------------------------
// DEDUPLICATION + HISTORY — SQLite-backed persistence
// ---------------------------------------------------------------------------
const NEWS_DB_PATH = resolve("news.db");
const LEGACY_SEEN_STORE = resolve("news-seen.json");

const newsDb = new Database(NEWS_DB_PATH);
newsDb.pragma("journal_mode = WAL");
newsDb.exec(`
  CREATE TABLE IF NOT EXISTS seen_items (
    dedup_key TEXT PRIMARY KEY,
    link TEXT NOT NULL,
    source TEXT NOT NULL,
    title TEXT NOT NULL,
    first_seen_at TEXT NOT NULL,
    last_seen_at TEXT NOT NULL
  );

  CREATE TABLE IF NOT EXISTS headline_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dedup_key TEXT NOT NULL,
    source TEXT NOT NULL,
    title TEXT NOT NULL,
    link TEXT NOT NULL,
    pub_date TEXT NOT NULL,
    snippet TEXT NOT NULL,
    image_url TEXT NOT NULL,
    ingested_at TEXT NOT NULL
  );

  CREATE INDEX IF NOT EXISTS idx_headline_history_ingested_at
    ON headline_history (ingested_at DESC);
  CREATE INDEX IF NOT EXISTS idx_headline_history_source
    ON headline_history (source);
  CREATE INDEX IF NOT EXISTS idx_headline_history_dedup_key
    ON headline_history (dedup_key);
`);

const isSeenStmt = newsDb.prepare(
  "SELECT 1 AS seen FROM seen_items WHERE dedup_key = ? LIMIT 1",
);

const upsertSeenStmt = newsDb.prepare(`
  INSERT INTO seen_items (dedup_key, link, source, title, first_seen_at, last_seen_at)
  VALUES (@dedupKey, @link, @source, @title, @seenAt, @seenAt)
  ON CONFLICT(dedup_key) DO UPDATE SET
    link = excluded.link,
    source = excluded.source,
    title = excluded.title,
    last_seen_at = excluded.last_seen_at
`);

const insertHistoryStmt = newsDb.prepare(`
  INSERT INTO headline_history (
    dedup_key,
    source,
    title,
    link,
    pub_date,
    snippet,
    image_url,
    ingested_at
  ) VALUES (
    @dedupKey,
    @source,
    @title,
    @link,
    @pubDate,
    @snippet,
    @imageUrl,
    @ingestedAt
  )
`);

const searchHistoryStmt = newsDb.prepare(`
  SELECT source, title, link, pub_date, snippet, ingested_at
  FROM headline_history
  WHERE lower(title) LIKE @query
    OR lower(snippet) LIKE @query
    OR lower(source) LIKE @query
  ORDER BY datetime(ingested_at) DESC
  LIMIT @limit
`);

function dedupKeyFor(
  item: Pick<NewsItem, "link" | "source" | "title">,
): string {
  const link = item.link.trim();
  if (link) return `link:${link}`;
  return `fallback:${item.source.trim().toLowerCase()}|${item.title.trim().toLowerCase()}`;
}

function migrateLegacySeenStore(): void {
  if (!existsSync(LEGACY_SEEN_STORE)) return;

  try {
    const legacy = JSON.parse(readFileSync(LEGACY_SEEN_STORE, "utf-8"));
    if (!Array.isArray(legacy) || legacy.length === 0) return;

    const seenAt = new Date().toISOString();
    const migrateTx = newsDb.transaction((urls: unknown[]) => {
      for (const url of urls) {
        if (typeof url !== "string") continue;
        const link = url.trim();
        if (!link) continue;
        upsertSeenStmt.run({
          dedupKey: `link:${link}`,
          link,
          source: "legacy",
          title: "(migrated)",
          seenAt,
        });
      }
    });

    migrateTx(legacy);
    unlinkSync(LEGACY_SEEN_STORE); // remove so migration never re-runs
    console.log(
      `🗄️  Migrated legacy seen-store (${legacy.length} URLs) into news.db`,
    );
  } catch (error) {
    console.warn(
      "⚠️  Could not migrate legacy news-seen.json:",
      error instanceof Error ? error.message : String(error),
    );
  }
}

function isHeadlineSeen(item: NewsItem): boolean {
  const row = isSeenStmt.get(dedupKeyFor(item)) as { seen: number } | undefined;
  return Boolean(row?.seen);
}

const persistHeadlinesTx = newsDb.transaction(
  (headlines: NewsItem[], ingestedAt: string) => {
    for (const item of headlines) {
      const dedupKey = dedupKeyFor(item);
      upsertSeenStmt.run({
        dedupKey,
        link: item.link,
        source: item.source,
        title: item.title,
        seenAt: ingestedAt,
      });

      insertHistoryStmt.run({
        dedupKey,
        source: item.source,
        title: item.title,
        link: item.link,
        pubDate: item.pubDate,
        snippet: item.snippet,
        imageUrl: item.imageUrl,
        ingestedAt,
      });
    }
  },
);

function persistHeadlines(headlines: NewsItem[]): void {
  if (headlines.length === 0) return;
  persistHeadlinesTx(headlines, new Date().toISOString());
}

function searchNewsHistory(query: string, limit = 20): string[] {
  const normalized = query.trim().toLowerCase();
  if (!normalized) return [];

  const rows = searchHistoryStmt.all({
    query: `%${normalized}%`,
    limit,
  }) as Array<{
    source: string;
    title: string;
    link: string;
    pub_date: string;
    snippet: string;
    ingested_at: string;
  }>;

  return rows.map(
    (row) =>
      `[${row.source}] ${row.title} (${row.pub_date})\n${row.link}\n${row.snippet.slice(0, 180)}`,
  );
}

migrateLegacySeenStore();

// ---------------------------------------------------------------------------
// GOAL / ALERT MATCHING
// ---------------------------------------------------------------------------
interface NewsGoal {
  id: string;
  label: string;
  emoji: string;
  keywords: string[];
}

const GOALS_PATH = resolve("news-goals.json");

const DEFAULT_GOALS: NewsGoal[] = [
  {
    id: "ai",
    label: "AI & Tech",
    emoji: "🤖",
    keywords: [
      "AI",
      "artificial intelligence",
      "OpenAI",
      "Google AI",
      "Microsoft",
      "LLM",
      "GPT",
      "ChatGPT",
      "Gemini",
      "tech giant",
      "machine learning",
    ],
  },
  {
    id: "war",
    label: "War & Conflict",
    emoji: "⚔️",
    keywords: [
      "war",
      "airstrike",
      "missile",
      "attack",
      "troops",
      "military",
      "killed",
      "conflict",
      "ceasefire",
      "invasion",
      "offensive",
    ],
  },
  {
    id: "economy",
    label: "Economy",
    emoji: "📈",
    keywords: [
      "inflation",
      "recession",
      "oil price",
      "Fed",
      "interest rate",
      "stock market",
      "GDP",
      "unemployment",
      "tariff",
      "trade war",
      "bond",
    ],
  },
  {
    id: "climate",
    label: "Climate",
    emoji: "🌱",
    keywords: [
      "climate",
      "emissions",
      "carbon",
      "flood",
      "wildfire",
      "drought",
      "renewable energy",
      "COP",
      "net zero",
      "temperature",
    ],
  },
  {
    id: "politics",
    label: "Politics",
    emoji: "🏛️",
    keywords: [
      "Trump",
      "Biden",
      "election",
      "Congress",
      "Senate",
      "White House",
      "president",
      "vote",
      "policy",
      "democrat",
      "republican",
    ],
  },
  {
    id: "health",
    label: "Health",
    emoji: "🏥",
    keywords: [
      "vaccine",
      "pandemic",
      "virus",
      "outbreak",
      "WHO",
      "FDA",
      "cancer",
      "drug",
      "hospital",
      "disease",
      "epidemic",
    ],
  },
];

function loadGoals(): NewsGoal[] {
  try {
    return JSON.parse(readFileSync(GOALS_PATH, "utf-8")) as NewsGoal[];
  } catch {
    writeFileSync(GOALS_PATH, JSON.stringify(DEFAULT_GOALS, null, 2), "utf-8");
    return DEFAULT_GOALS;
  }
}

function matchGoals(item: NewsItem, goals: NewsGoal[]): NewsGoal[] {
  const text = `${item.title} ${item.snippet}`.toLowerCase();
  return goals.filter((g) =>
    g.keywords.some((kw) => text.includes(kw.toLowerCase())),
  );
}

// ---------------------------------------------------------------------------
// LLM ANALYSIS
// ---------------------------------------------------------------------------
async function analyzeHeadlinesWithLLM(
  headlines: NewsItem[],
  _model = "gemma4:2b",
): Promise<string> {
  const list = headlines
    .slice(0, 25)
    .map(
      (h, i) =>
        `${i + 1}. [${h.source}] ${h.title}${h.snippet ? " — " + h.snippet.slice(0, 120) : ""}`,
    )
    .join("\n");

  const prompt = `You are a senior news analyst. Analyze these fresh headlines and write a sharp intelligence briefing.

HEADLINES:
${list}

Structure your response exactly like this:

🔴 **BREAKING / URGENT**
<one line per urgent story, or "None" if nothing critical>

🌍 **TOP THEMES**
<3–5 bullet points on major themes you see across sources>

📊 **STORY OF THE HOUR**
<The single most important story and a 2-sentence explanation of why it matters>

👁 **WATCH LIST**
<2–3 developing stories worth monitoring closely>

💡 **ANALYST NOTE**
<One sharp, insightful observation the headlines reveal when read together>

Be direct, analytical, and specific. No filler. Max 250 words total.`;

  const result = await llamaChat([{ role: "user", content: prompt }]);
  return result.trim();
}

// ---------------------------------------------------------------------------
// FILE OUTPUT
// ---------------------------------------------------------------------------
async function appendNewsToFile(
  headlines: NewsItem[],
  analysis: string,
  goals: NewsGoal[],
  dedupStats: { total: number; newCount: number },
  outputPath = "news-headlines.md",
) {
  const now = new Date();
  const runTime = now.toISOString();
  const prettyTime = now.toUTCString();

  const banner = [
    ``,
    `---`,
    ``,
    `## 🗞️ NEWS BRIEFING — ${prettyTime}`,
    ``,
    `> **${dedupStats.newCount} new stories** fetched across ${NEWS_SOURCES.length} sources · _${dedupStats.total - dedupStats.newCount} duplicates filtered_`,
    ``,
    `---`,
    ``,
  ].join("\n");

  const analysisBlock = [
    `### 🤖 AI INTELLIGENCE BRIEFING`,
    ``,
    analysis,
    ``,
    `---`,
    ``,
  ].join("\n");

  const lines = headlines.map((item, idx) => {
    const matched = matchGoals(item, goals);
    const tags =
      matched.length > 0
        ? matched.map((g) => `\`${g.emoji} ${g.label}\``).join(" ") + "  "
        : "";
    const body = item.snippet ? `\n\n   > ${item.snippet}` : "";
    const img = item.imageUrl ? `\n\n   ![thumbnail](${item.imageUrl})` : "";
    return `${idx + 1}. ${tags}**[${item.source}]** ${item.title}\n   _${item.pubDate}_  |  ${item.link}${body}${img}`;
  });

  const headlinesBlock =
    [`### 📋 FULL HEADLINES`, ``].join("\n") +
    "\n\n" +
    lines.join("\n\n") +
    "\n";

  const block = banner + analysisBlock + headlinesBlock;

  const filePath = resolve(outputPath);
  let existing = "";
  try {
    existing = readFileSync(filePath, "utf-8");
  } catch {
    // first run — file doesn't exist yet
  }
  writeFileSync(filePath, block + existing, "utf-8");
  console.log(
    `✅  Wrote ${headlines.length} new headlines → ${outputPath} [${runTime}]\n`,
  );
}

export const fetchAndWriteNews = async (
  outputPath = "news-headlines.md",
  maxPerSource = 50,
) => {
  console.log("\n🌐 Fetching front-page headlines from global news sources…\n");
  const t = timer.start();
  const allHeadlines = await fetchNewsHeadlines(maxPerSource);
  timer.end(t, "All feeds fetched");

  // Deduplicate against previously seen URLs
  const newHeadlines = allHeadlines.filter((h) => !isHeadlineSeen(h));
  console.log(
    `🔁  Dedup: ${allHeadlines.length} total · ${newHeadlines.length} new · ${allHeadlines.length - newHeadlines.length} already seen\n`,
  );

  if (newHeadlines.length === 0) {
    console.log("ℹ️  No new headlines since last run.\n");
    return;
  }

  persistHeadlines(newHeadlines);

  const goals = loadGoals();

  // LLM analysis
  console.log("🧠 Running AI analysis on new headlines…\n");
  const aiStart = timer.start();
  const analysis = await analyzeHeadlinesWithLLM(newHeadlines);
  timer.end(aiStart, "LLM analysis");
  console.log("\n" + analysis + "\n");

  await appendNewsToFile(
    newHeadlines,
    analysis,
    goals,
    { total: allHeadlines.length, newCount: newHeadlines.length },
    outputPath,
  );
};

export const startNewsScheduler = (
  intervalMinutes = 5,
  outputPath = "news-headlines.md",
) => {
  const safeInterval = Math.max(1, Math.floor(intervalMinutes));
  const intervalMs = safeInterval * 60 * 1000;
  let running = false;
  let lastRunAt = 0;

  const runIfDue = async (force = false) => {
    const now = Date.now();
    if (!force && now - lastRunAt < intervalMs) return;

    if (running) {
      console.log(
        "⏭️  Previous run is still in progress. Skipping this cron tick.",
      );
      return;
    }

    running = true;
    lastRunAt = now;
    try {
      await fetchAndWriteNews(outputPath);
    } catch (error) {
      console.error("Scheduler run failed:", error);
    } finally {
      running = false;
    }
  };

  console.log(
    `\n📅 News scheduler started — cron tick every minute, run every ${safeInterval} minute(s). Press Ctrl+C to stop.\n`,
  );

  void runIfDue(true);
  if (newsScheduleTask) {
    newsScheduleTask.stop();
    newsScheduleTask.destroy();
  }

  newsScheduleTask = cron.schedule("* * * * *", () => {
    void runIfDue(false);
  });

  newsScheduleTask.start();
};

// ---------------------------------------------------------------------------
// AGENT LOOP — tool-calling news research agent
// ---------------------------------------------------------------------------
let newsScheduleTask: ScheduledTask | null = null;

const AGENT_TOOLS = [
  {
    type: "function",
    function: {
      name: "fetch_latest_news",
      description:
        "Fetch the latest front-page headlines from global news sources. Returns a list of recent stories with titles, sources, and summaries.",
      parameters: { type: "object", properties: {}, required: [] },
    },
  },
  {
    type: "function",
    function: {
      name: "analyze_webpage",
      description:
        "Open a URL with a real browser, screenshot it, and answer a question about what is on the page using vision AI.",
      parameters: {
        type: "object",
        properties: {
          url: { type: "string", description: "The URL to open and analyze" },
          question: {
            type: "string",
            description: "What to find out from the page",
          },
        },
        required: ["url", "question"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "search_news_archive",
      description:
        "Search the saved news headlines archive for stories matching a keyword or topic.",
      parameters: {
        type: "object",
        properties: {
          query: { type: "string", description: "Search term or topic" },
        },
        required: ["query"],
      },
    },
  },
];

export const runAgentLoop = async (
  task: string,
  _model = "gemma4:2b",
  maxSteps = 8,
) => {
  console.log(`\n${"═".repeat(60)}`);
  console.log(`🤖  AGENT TASK: ${task}`);
  console.log(`${"═".repeat(60)}\n`);

  const systemPrompt =
    'You are an intelligent news research agent. Use the available tools to gather information and complete the user\'s task thoroughly. Think step by step. When you have a complete answer, stop calling tools and give your final response.\n\nAvailable tools: fetch_latest_news(), search_news_archive(query), analyze_webpage(url, question). Call them by writing JSON like: {"tool":"fetch_latest_news","args":{}}\n\nWhen done, write your final answer without any JSON.';

  const messages: Array<{ role: string; content: string }> = [
    { role: "system", content: systemPrompt },
    { role: "user", content: task },
  ];

  for (let step = 1; step <= maxSteps; step++) {
    console.log(`\n[Step ${step}/${maxSteps}] Thinking…`);

    const response = await llamaChat(messages);
    messages.push({ role: "assistant", content: response });

    // Check if a tool call is requested
    const toolMatch = response.match(/\{"tool"\s*:\s*"([^"]+)"[^}]*\}/);
    if (!toolMatch) {
      console.log(`\n${"─".repeat(60)}`);
      console.log("🤖  AGENT FINAL ANSWER:\n");
      console.log(response);
      console.log(`${"─".repeat(60)}\n`);
      return;
    }

    let toolCall: { tool: string; args: Record<string, string> };
    try {
      toolCall = JSON.parse(toolMatch[0]) as {
        tool: string;
        args: Record<string, string>;
      };
    } catch {
      console.log("Could not parse tool call, treating as final answer.");
      console.log(response);
      return;
    }

    const name = toolCall.tool;
    const args = toolCall.args ?? {};
    console.log(`  🔧 ${name}(${JSON.stringify(args)})`);

    let toolResult: string;
    try {
      if (name === "fetch_latest_news") {
        const items = await fetchNewsHeadlines(10);
        toolResult = items
          .slice(0, 20)
          .map(
            (h) =>
              `[${h.source}] ${h.title}${h.snippet ? " — " + h.snippet.slice(0, 120) : ""}`,
          )
          .join("\n");
      } else if (name === "search_news_archive") {
        const q = (args["query"] ?? "").trim();
        if (!q) {
          toolResult = "Query is empty. Provide a topic or keyword to search.";
        } else {
          const hits = searchNewsHistory(q, 20);
          toolResult =
            hits.length > 0
              ? hits.join("\n\n")
              : "No matching headlines found in SQLite history.";
        }
      } else {
        toolResult = `Unknown tool: ${name}`;
      }
    } catch (e: unknown) {
      toolResult = `Tool error: ${e instanceof Error ? e.message : String(e)}`;
    }

    console.log(`  ✅  ${toolResult.slice(0, 140)}…`);
    messages.push({ role: "tool" as string, content: toolResult });
  }

  console.log("\n⚠️  Max steps reached without a final answer.\n");
};

// CLI usage:
//   npm run news                                     (single fetch + AI briefing)
//   npm run news-watch                               (fetch every 5 min)
//   npm run agent 'research AI news today'           (tool-calling agent)
//   npm run a1 -- --news-watch --interval 10         (custom interval)
//   npm run a1 -- --agent 'task' --model qwen2.5:7b  (agent with custom model)
//   npm run a1 -- --invoice '<image-url-or-path>'    (extract invoice to JSON)
//   npm run a1 -- '<webpage-url>' 'your question'    (screenshots the page)
//   npm run a1 -- '<image-url-or-path>' 'question'   (direct image)
//   npm run a1 -- 'your text question'               (text only)
//   npm run a1                                       (runs demo)
//
//   Edit news-goals.json to customise alert-matching keywords
const [, , first, ...rest] = process.argv;

const isImageUrl = (s: string) =>
  /\.(jpg|jpeg|png|gif|webp|bmp)(\?.*)?$/i.test(s);

const isUrl = (s: string) =>
  s.startsWith("http://") || s.startsWith("https://");

(async () => {
  try {
    // Agent loop mode
    if (first === "--agent" || first === "-a") {
      const modelIdx = rest.indexOf("--model");
      const agentModel =
        modelIdx !== -1 ? (rest[modelIdx + 1] ?? "gemma4:2b") : "gemma4:2b";
      const taskParts =
        modelIdx === -1
          ? rest
          : rest.filter((_, i) => i !== modelIdx && i !== modelIdx + 1);
      const agentTask = taskParts.join(" ");
      if (!agentTask) {
        console.error('Usage: npm run a1 -- --agent "your research task"');
        process.exit(1);
      }
      await runAgentLoop(agentTask, agentModel);

      // News scheduler mode
    } else if (
      first === "--news-watch" ||
      first === "-nw" ||
      first === "news-watch"
    ) {
      const intervalIdx = rest.indexOf("--interval");
      const intervalMinutes =
        intervalIdx !== -1 ? parseInt(rest[intervalIdx + 1] ?? "5", 10) : 5;
      startNewsScheduler(intervalMinutes);
      return; // keep process alive — scheduler owns the event loop

      // Single news fetch mode
    } else if (first === "--news" || first === "-n" || first === "news") {
      await fetchAndWriteNews();

      // Invoice extraction mode
    } else if (first === "--invoice" || first === "-i") {
      const imagePath = rest[0];
      if (!imagePath) {
        console.error("Usage: npm run a1 -- --invoice <image-url-or-path>");
        process.exit(1);
      }
      console.error("extractInvoiceToJson is currently disabled.");
      process.exit(1);
    } else if (first && isUrl(first)) {
      const question =
        rest.join(" ") ||
        "Describe what you see. Extract any products, prices and descriptions.";
      if (isImageUrl(first)) {
        await answerWithImage(question, first);
      } else {
        console.error(
          "analyzeWebpage is currently disabled. Pass a direct image URL instead.",
        );
        process.exit(1);
      }
    } else if (
      first &&
      !isUrl(first) &&
      /\.(jpg|jpeg|png|gif|webp|bmp)$/i.test(first)
    ) {
      const question =
        rest.join(" ") || "What do you see in this image? Describe it briefly.";
      await answerWithImage(question, first);
    } else if (first) {
      await answerMyQuestion([first, ...rest].join(" "));
    } else {
      // Default demo
      await answerMyQuestion("Hello! What model are you and what can you do?");
    }
  } catch (error) {
    console.error("\nError:", error);
    process.exit(1);
  }
})();
