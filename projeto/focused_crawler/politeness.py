"""
Politeness para a coleta prolongada (dias): rate limiting por domínio e
respeito ao robots.txt.

Usado APENAS pela coleta massiva (crawl_massive.py) — o experimento controlado
não instancia estes componentes, permanecendo inalterado.

Ambas as classes são testáveis sem rede (relógio/sleep e fetcher injetáveis).
"""

from __future__ import annotations

import time
import urllib.robotparser
from typing import Callable, Dict, Optional
from urllib.parse import urljoin, urlparse

import requests

_UA = "Mozilla/5.0 (compatible; FocusedCrawler/1.0)"


class RateLimiter:
    """
    Garante um atraso mínimo entre requisições ao MESMO domínio (crawl-delay) e,
    opcionalmente, um atraso global. Determinístico e injetável para teste.
    """

    def __init__(
        self,
        per_domain_delay_s: float = 1.0,
        global_delay_s: float = 0.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.per_domain_delay_s = per_domain_delay_s
        self.global_delay_s = global_delay_s
        self._clock = clock
        self._sleep = sleep
        self._next_domain: Dict[str, float] = {}
        self._next_global: float = 0.0

    def wait(self, url: str) -> float:
        """Bloqueia até a próxima requisição permitida. Retorna o tempo esperado (s)."""
        dom = urlparse(url).netloc.lower()
        now = self._clock()
        wait_until = max(self._next_domain.get(dom, 0.0), self._next_global)
        waited = 0.0
        if wait_until > now:
            waited = wait_until - now
            self._sleep(waited)
            now = wait_until
        self._next_domain[dom] = now + self.per_domain_delay_s
        self._next_global = now + self.global_delay_s
        return waited


class RobotsCache:
    """
    Cache de robots.txt por domínio (urllib.robotparser). Em caso de falha ao
    obter/parsear o robots.txt, o comportamento é configurável (allow_on_error).
    """

    def __init__(
        self,
        user_agent: str = _UA,
        fetcher: Optional[Callable[[str], Optional[str]]] = None,
        allow_on_error: bool = True,
    ) -> None:
        self.user_agent = user_agent
        self.allow_on_error = allow_on_error
        self._fetch = fetcher or self._default_fetch
        self._cache: Dict[str, Optional[urllib.robotparser.RobotFileParser]] = {}

    def _default_fetch(self, robots_url: str) -> Optional[str]:
        try:
            r = requests.get(robots_url, timeout=10,
                             headers={"User-Agent": self.user_agent})
            return r.text if r.status_code < 400 else None
        except requests.exceptions.RequestException:
            return None

    def _load(self, origin: str) -> Optional[urllib.robotparser.RobotFileParser]:
        try:
            text = self._fetch(urljoin(origin, "/robots.txt"))
            if text is None:
                return None
            rp = urllib.robotparser.RobotFileParser()
            rp.parse(text.splitlines())
            return rp
        except Exception:
            return None

    def allowed(self, url: str) -> bool:
        """True se o user-agent pode buscar a URL segundo o robots.txt do domínio."""
        p = urlparse(url)
        origin = f"{p.scheme}://{p.netloc}"
        if origin not in self._cache:
            self._cache[origin] = self._load(origin)
        rp = self._cache[origin]
        if rp is None:
            return self.allow_on_error
        try:
            return rp.can_fetch(self.user_agent, url)
        except Exception:
            return self.allow_on_error
