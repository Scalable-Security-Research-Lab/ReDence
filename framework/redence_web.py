"""Isolated, read-only Chromium observations and optional Browsertrix WACZ replay."""

import hashlib
import ipaddress
import socket
import ssl
import time
import zipfile
from functools import lru_cache
from urllib.parse import urldefrag, urljoin, urlsplit, urlunsplit

import urllib3
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright

from framework.redence_protocol import evidence, web_url
from framework.tools.page_tools import fetch_page, interact_page, search_web

CAP = 8 * 1024 * 1024


@lru_cache(maxsize=512)
def address(host, port):
    addresses = [
        r[4][0] for r in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    ]
    if not addresses or any(
        not ipaddress.ip_address(ip).is_global or ipaddress.ip_address(ip).is_multicast
        for ip in addresses
    ):
        raise ValueError("Live fetch requires a public address")
    return addresses[0]


class Sources:
    def __init__(self, archive=None):
        self.path = archive
        self.records = None
        self.offline = False
        self.tls = ssl.create_default_context()

    def replay(self):
        from warcio.archiveiterator import ArchiveIterator

        self.offline = True
        if self.records is not None:
            return
        self.records = {}

        def index(stream):
            for rec in ArchiveIterator(stream):
                if rec.rec_type != "response" or not rec.http_headers:
                    continue
                url = rec.rec_headers.get_header("WARC-Target-URI")
                body = rec.content_stream().read(CAP + 1)
                if len(body) <= CAP:
                    self.records.setdefault(
                        url,
                        (
                            int(rec.http_headers.get_statuscode()),
                            dict((k.lower(), v) for k, v in rec.http_headers.headers),
                            body,
                        ),
                    )

        if zipfile.is_zipfile(self.path):
            with zipfile.ZipFile(self.path) as z:
                for name in z.namelist():
                    if name.endswith((".warc", ".warc.gz")):
                        with z.open(name) as stream:
                            index(stream)
        else:
            with open(self.path, "rb") as stream:
                index(stream)

    def get(self, url, deadline):
        fragment = urlsplit(url).fragment
        for _ in range(8):
            if time.monotonic() >= deadline:
                raise TimeoutError("Investigation budget reached")
            if not web_url(url):
                raise ValueError("Invalid public HTTP(S) URL")
            p = urlsplit(url)
            url = p._replace(fragment="").geturl()
            if self.offline:
                if url not in self.records and not p.path:
                    url = p._replace(path="/", fragment="").geturl()
                if url not in self.records:
                    raise ValueError("Resource missing from archive")
                code, headers, body = self.records[url]
            else:
                port = p.port or (443 if p.scheme == "https" else 80)
                if port not in (80, 443):
                    raise ValueError("Unsupported live web port")
                ip = address(p.hostname, port)
                if p.scheme == "https":
                    pool = urllib3.HTTPSConnectionPool(
                        ip,
                        port,
                        server_hostname=p.hostname,
                        assert_hostname=p.hostname,
                        ssl_context=self.tls,
                    )
                else:
                    pool = urllib3.HTTPConnectionPool(ip, port)
                try:
                    path = urlunsplit(("", "", p.path or "/", p.query, ""))
                    resp = pool.urlopen(
                        "GET",
                        path,
                        headers={
                            "Host": p.netloc,
                            "User-Agent": "Mozilla/5.0 ReDence research browser",
                            "Accept-Encoding": "identity",
                        },
                        retries=False,
                        redirect=False,
                        preload_content=False,
                        timeout=urllib3.Timeout(
                            total=min(7, max(0.1, deadline - time.monotonic()))
                        ),
                    )
                    try:
                        code = resp.status
                        headers = {k.lower(): v for k, v in resp.headers.items()}
                        body = resp.read(CAP + 1, decode_content=True)
                    finally:
                        resp.close()
                finally:
                    pool.close()
                if len(body) > CAP:
                    raise ValueError("Resource exceeds capture size")
            if code in (301, 302, 303, 307, 308) and headers.get("location"):
                location = headers["location"]
                url = urljoin(url, location)
                if "#" in location:
                    fragment = urlsplit(url).fragment
                continue
            return (
                urlsplit(url)._replace(fragment=fragment).geturl(),
                code,
                headers.get("content-type", "application/octet-stream"),
                body,
            )
        raise ValueError("Too many redirects")


class Browser:
    def __init__(self, deadline, archive=None, offline=False, artifacts=None):
        self.deadline = deadline
        self.sources = Sources(archive)
        self.picture = None
        self.artifacts = artifacts
        if offline:
            self.sources.replay()
        self.pw = sync_playwright().start()
        self.browser = self.pw.chromium.launch(
            args=[
                "--disable-quic",
                "--force-webrtc-ip-handling-policy=disable_non_proxied_udp",
                "--proxy-server=http://127.0.0.1:9",
                "--proxy-bypass-list=<-loopback>",
            ]
        )
        self.new_context()

    def new_context(self):
        self.input_isolated = False
        self.marked = {}
        self.context = self.browser.new_context(
            service_workers="block",
            accept_downloads=False,
            viewport={"width": 1000, "height": 760},
        )
        self.context.route_web_socket("**/*", lambda ws: ws.close())
        self.page = self.context.new_page()
        self.page.on("dialog", lambda dialog: dialog.dismiss())
        self.preloaded = {}
        self.responses = {}
        self.context.route("**/*", self.route)

    def route(self, route):
        req = route.request
        if req.method not in ("GET", "HEAD") or req.resource_type in (
            "media",
            "font",
            "websocket",
            "eventsource",
        ):
            route.abort()
            return
        try:
            saved = self.preloaded.pop(req.url, None)
            result = saved or self.sources.get(req.url, self.deadline)
            url, code, ctype, body = result
            self.responses[req.url] = (url, code)
            route.fulfill(status=code, content_type=ctype, body=body)
        except Exception:
            route.abort()

    def capture(self, ix):
        snap, self.marked = fetch_page(self.page)
        document, fragment = urldefrag(self.page.url)
        actual, status = self.responses.get(document, (document, 200))
        actual = urlsplit(actual)._replace(fragment=fragment).geturl()
        if status >= 400 or not (
            snap["text"].strip() or snap["links"] or snap["controls"]
        ):
            raise ValueError(f"Page inaccessible or empty (HTTP {status})")
        self.picture = self.page.screenshot(timeout=4500)
        html = self.page.content()
        files = {}
        if self.artifacts:
            self.artifacts.mkdir(parents=True, exist_ok=True)
            for suffix, data in [("png", self.picture), ("html.txt", html.encode())]:
                dest = self.artifacts / (
                    hashlib.sha256(data).hexdigest() + "." + suffix
                )
                if not dest.exists():
                    dest.write_bytes(data)
                files[suffix] = str(dest.resolve())
        return evidence(
            ix,
            "archive" if self.sources.offline else "page",
            actual,
            snap["text"],
            title=snap["title"],
            dom=snap["dom"],
            links=snap["links"],
            controls=snap["controls"],
            html=html[:650],
            artifacts=files,
            recaptcha_indicator_score=snap["recaptcha_indicator_score"],
        )

    def open(self, ix, url):
        if self.input_isolated:
            # The edited document stays disconnected for its entire lifetime.
            self.context.close()
            self.new_context()
        result = self.sources.get(url, self.deadline)
        final, status, _, _ = result
        if status >= 400:
            raise ValueError(f"HTTP {status}")
        parsed = urlsplit(final)
        if not parsed.path:
            final = parsed._replace(path="/").geturl()
        self.preloaded[urldefrag(final).url] = (final, *result[1:])
        navigation_end = min(self.deadline, time.monotonic() + 12)
        self.page.goto(
            final,
            wait_until="commit",
            timeout=max(1, (navigation_end - time.monotonic()) * 1000),
        )
        try:
            self.page.wait_for_load_state(
                "domcontentloaded",
                timeout=max(1, (navigation_end - time.monotonic()) * 1000),
            )
        except PlaywrightTimeoutError:
            # A committed document can already be readable while a third-party script is pending.
            # capture() still requires a successful response and observable page content.
            pass
        return self.capture(ix)

    def interact(self, ix, kind, mark):
        if kind == "fill" and not (self.sources.offline or self.input_isolated):
            # The most recently registered Playwright route runs first. Keep the
            # Python fetch handler and the browser network offline before editing.
            if (kind, mark) not in self.marked:
                raise ValueError("Mark is unavailable on this page")
            self.context.route("**/*", lambda route: route.abort())
            self.context.set_offline(True)
            self.input_isolated = True
        interact_page(
            self.marked,
            kind,
            mark,
            isolated=self.sources.offline or self.input_isolated,
        )
        return self.capture(ix)

    def expand(self, ix, mark):
        return self.interact(ix, "expand", mark)

    def press(self, ix, mark):
        return self.interact(ix, "press", mark)

    def fill(self, ix, mark):
        return self.interact(ix, "fill", mark)

    def search(self, ix, query):
        if self.sources.offline:
            raise ValueError("External search unavailable in offline replay")
        hits = search_web(
            query,
            max_results=5,
            timeout=min(5, max(0.1, self.deadline - time.monotonic())),
        )
        links = [
            {
                "url": x["href"],
                "title": x.get("title", "")[:140],
                "snippet": x.get("body", "")[:400],
            }
            for x in hits
            if web_url(x.get("href"))
        ]
        return evidence(
            ix,
            "search",
            query,
            "\n".join(x["title"] + " " + x["snippet"] for x in links),
            links=links,
        )

    def close(self):
        try:
            self.browser.close()
        finally:
            self.pw.stop()
