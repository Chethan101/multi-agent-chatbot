/* Service worker: caches the app shell so the installed app opens instantly.
   API calls (/api/...) always go to the network. Only active over https or
   localhost (browsers require a secure context for service workers). */
const CACHE = "nexus-v4";
const SHELL = ["/", "/index.html", "/styles.css?v=3", "/app.js?v=4", "/manifest.webmanifest",
  "/fonts/overpass-latin.woff2", "/fonts/overpass-latin-ext.woff2", "/icons/mark.svg",
  "/icons/icon-192.png", "/icons/icon-512.png", "/icons/apple-touch-icon.png", "/icons/favicon-64.png"];

self.addEventListener("install", (e) => {
  // "reload": from the server, not from the copies the browser has kept
  e.waitUntil(caches.open(CACHE)
    .then((c) => c.addAll(SHELL.map((path) => new Request(path, { cache: "reload" }))))
    .then(() => self.skipWaiting()));
});

self.addEventListener("activate", (e) => {
  e.waitUntil((async () => {
    const old = (await caches.keys()).filter((k) => k !== CACHE);
    await Promise.all(old.map((k) => caches.delete(k)));
    await self.clients.claim();
    // Versions 1 and 2 left the old page on the screen, sometimes for days: replace it now, once.
    if (old.includes("nexus-v1") || old.includes("nexus-v2")) {
      for (const page of await self.clients.matchAll({ type: "window" })) page.navigate(page.url).catch(() => {});
    }
  })());
});

self.addEventListener("fetch", (e) => {
  const url = new URL(e.request.url);
  if (e.request.method !== "GET" || url.origin !== location.origin || url.pathname.startsWith("/api/")) return; // network only
  // Network first, cache as offline fallback. "no-cache": always ask the server whether the file has changed.
  e.respondWith(
    fetch(e.request.url, { cache: url.pathname.startsWith("/fonts/") ? "default" : "no-cache" })
      .then((res) => { const copy = res.clone(); caches.open(CACHE).then((c) => c.put(e.request, copy)); return res; })
      .catch(() => caches.match(e.request).then((r) => r || caches.match("/")))
  );
});
