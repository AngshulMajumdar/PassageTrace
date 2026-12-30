"""A polite fetcher for pages that search results point to: university sites, repositories, author pages.

It says who it is, obeys each site's robots.txt and crawl delay, opens only pages a search has pointed to, and
gives up when a site refuses. Sites whose terms rule out automated access are never fetched; they are reported as links.
"""
from __future__ import annotations

import ipaddress
import re
import socket
import threading
import time
from typing import Dict, Optional, Tuple
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import requests
from lxml import html as LH

from .text import pdf_text

AGENT = "PassageTrace"
UA = "PassageTrace/0.2 (manuscript similarity checker; obeys robots.txt)"
LINK_ONLY = ("academia.edu", "ssrn.com", "researchgate.net", "sciencedirect.com", "scribd.com")
MAX_BYTES = 30_000_000
MAX_DELAY = 10.0  # a site asking for longer waits than this is reported as a link instead


_NEXT: Dict[str, float] = {}  # host -> when it may be asked again, shared by every check running in this app
_TURN = threading.Lock()


def pace(host: str, gap: float) -> None:
    """Wait for this host's next free slot. Checks running side by side share the slots, so together they stay within its limit."""
    with _TURN:
        at = max(time.time(), _NEXT.get(host, 0.0))
        _NEXT[host] = at + gap
    wait = at - time.time()
    if wait > 0:
        time.sleep(wait)


class Refused(RuntimeError):
    pass


def link_only(url: str) -> bool:
    h = (urlparse(url).hostname or "").lower()
    return any(h == d or h.endswith("." + d) for d in LINK_ONLY)


def _public(host: str) -> bool:
    try:
        return all(ipaddress.ip_address(a[4][0]).is_global for a in socket.getaddrinfo(host, None))
    except (OSError, ValueError):
        return False


class Crawler:
    def __init__(self, check_address: bool = True) -> None:
        self.s = requests.Session()
        self.s.headers["User-Agent"] = UA
        self.rules: Dict[str, Tuple[Optional[RobotFileParser], float]] = {}
        self.locks: Dict[str, threading.Lock] = {}
        self.guard = threading.Lock()
        self.check_address = check_address

    def _get(self, url: str, limit: int = MAX_BYTES, hops: int = 4) -> requests.Response:
        """GET with every redirect checked: public address, https, still not a link-only site."""
        for _ in range(hops):
            u = urlparse(url)
            if u.scheme not in ("https", "http") or not u.hostname or link_only(url) or (self.check_address and not _public(u.hostname)):
                raise Refused("address not allowed")
            r = self.s.get(url, timeout=12, stream=True, allow_redirects=False)
            if r.is_redirect:
                url = urljoin(url, r.headers.get("location", ""))
                continue
            buf = bytearray()
            for c in r.iter_content(65536):
                buf += c
                if len(buf) > limit:
                    raise Refused("file too large")
            r._content = bytes(buf)
            r.url = url
            return r
        raise Refused("too many redirects")

    def _rules(self, url: str) -> Tuple[Optional[RobotFileParser], float]:
        u = urlparse(url)
        base = f"{u.scheme}://{u.netloc}"
        if base not in self.rules:
            rp: Optional[RobotFileParser] = RobotFileParser()
            try:
                r = self._get(base + "/robots.txt", 500_000)
                if r.status_code == 200:
                    rp.parse(r.text.splitlines())
                elif 400 <= r.status_code < 500 and r.status_code not in (401, 403, 429):
                    rp.parse([])  # no rules published
                else:
                    rp = None  # refused or broken: treat as closed
            except (requests.RequestException, Refused):
                rp = None
            delay = float((rp.crawl_delay(AGENT) if rp else 0) or 1.0)
            self.rules[base] = (rp, delay)
        return self.rules[base]

    def allowed(self, url: str) -> bool:
        rp, delay = self._rules(url)
        return rp is not None and delay <= MAX_DELAY and rp.can_fetch(AGENT, url)

    def fetch(self, url: str, follow: bool = True) -> str:
        """Readable text of a page or PDF. Raises Refused when the site does not want automated visits."""
        if link_only(url):
            raise Refused("this site restricts automated access")
        host = urlparse(url).netloc
        with self.guard:
            lock = self.locks.setdefault(host, threading.Lock())
        with lock:
            if not self.allowed(url):
                raise Refused("the site's robots.txt does not allow it")
            pace(host, self._rules(url)[1])
            try:
                r = self._get(url)
            except requests.RequestException as e:
                raise Refused(type(e).__name__)
        if r.status_code != 200:
            raise Refused(f"the site answered {r.status_code}")
        if r.content[:5] == b"%PDF-":
            return pdf_text(r.content)
        if "html" not in r.headers.get("content-type", ""):
            raise Refused("not a page or PDF")
        doc = LH.fromstring(r.content)
        pdf = doc.xpath("//meta[@name='citation_pdf_url']/@content")  # repositories announce the PDF this way
        if pdf and follow:
            try:
                return self.fetch(urljoin(r.url, pdf[0]), follow=False)
            except Refused:
                pass
        for bad in doc.xpath("//script|//style|//nav|//header|//footer|//noscript"):
            bad.drop_tree()
        return re.sub(r"\s+", " ", " ".join(doc.itertext())).strip()
