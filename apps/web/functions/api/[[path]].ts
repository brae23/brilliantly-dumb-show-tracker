/**
 * Cloudflare Pages Function: proxies /api/* -> AWS Lambda Function URL (RESPONSE_STREAM).
 *
 * Keeps the Astro frontend and FastAPI backend on the same origin (zero CORS),
 * streams SSE tokens directly from Lambda without buffering, injects X-Origin-Verify
 * so direct Lambda Function URL hits are rejected with 403, and forwards the
 * edge-verified CF-Connecting-IP header for non-spoofable rate limiting.
 */

interface Env {
  LAMBDA_API_URL?: string;
  ORIGIN_VERIFY_SECRET?: string;
}

const FORWARDED_REQ_HEADERS = [
  "content-type",
  "accept",
  "authorization",
  "user-agent",
] as const;
const FORWARDED_RES_HEADERS = [
  "content-type",
  "cache-control",
  "retry-after",
  "x-request-id",
  "x-accel-buffering",
] as const;

export const onRequest = async (context: {
  request: Request;
  env: Env;
}): Promise<Response> => {
  const { request, env } = context;

  const baseUrl = (env.LAMBDA_API_URL ?? "").trim().replace(/\/+$/, "");
  if (!baseUrl) {
    return new Response(
      JSON.stringify({ detail: "API upstream is not configured." }),
      {
        status: 503,
        headers: {
          "content-type": "application/json",
          "x-content-type-options": "nosniff",
        },
      },
    );
  }

  const incomingUrl = new URL(request.url);
  const upstreamPath = incomingUrl.pathname.replace(/^\/api(\/|$)/, "/");
  const upstreamUrl = `${baseUrl}${upstreamPath}${incomingUrl.search}`;

  const headers = new Headers();
  for (const name of FORWARDED_REQ_HEADERS) {
    const val = request.headers.get(name);
    if (val) headers.set(name, val);
  }

  const originSecret = (env.ORIGIN_VERIFY_SECRET ?? "").trim();
  if (originSecret) {
    headers.set("x-origin-verify", originSecret);
  }

  const clientIp = request.headers.get("cf-connecting-ip");
  if (clientIp) {
    headers.set("cf-connecting-ip", clientIp);
  }
  const clientCountry = request.headers.get("cf-ipcountry");
  if (clientCountry) {
    headers.set("cf-ipcountry", clientCountry);
  }

  const method = request.method.toUpperCase();
  const hasBody = method !== "GET" && method !== "HEAD";

  let upstreamResp: Response;
  try {
    upstreamResp = await fetch(upstreamUrl, {
      method,
      headers,
      body: hasBody ? request.body : undefined,
      redirect: "manual",
    });
  } catch {
    return new Response(
      JSON.stringify({ detail: "Upstream API request failed." }),
      {
        status: 502,
        headers: {
          "content-type": "application/json",
          "x-content-type-options": "nosniff",
        },
      },
    );
  }

  const resHeaders = new Headers();
  for (const name of FORWARDED_RES_HEADERS) {
    const val = upstreamResp.headers.get(name);
    if (val) resHeaders.set(name, val);
  }
  resHeaders.set("x-content-type-options", "nosniff");
  resHeaders.set("x-frame-options", "DENY");
  resHeaders.set("referrer-policy", "strict-origin-when-cross-origin");
  if (!resHeaders.has("cache-control")) {
    resHeaders.set("cache-control", "no-store");
  }

  return new Response(upstreamResp.body, {
    status: upstreamResp.status,
    statusText: upstreamResp.statusText,
    headers: resHeaders,
  });
};
