"""
Testes de politeness (rate limiting + robots.txt) — coleta massiva.
Sem rede: relógio/sleep e fetcher são injetados.
"""

from __future__ import annotations

from focused_crawler.politeness import RateLimiter, RobotsCache


def test_rate_limiter_atraso_por_dominio():
    t = {"now": 0.0}
    slept = []

    def fake_sleep(s):
        slept.append(s)
        t["now"] += s

    rl = RateLimiter(per_domain_delay_s=2.0, clock=lambda: t["now"], sleep=fake_sleep)

    assert rl.wait("http://a.com/1") == 0.0          # 1ª ao domínio: sem espera
    assert rl.wait("http://a.com/2") == 2.0          # 2ª imediata: espera 2s
    assert slept == [2.0]
    assert rl.wait("http://b.com/1") == 0.0          # outro domínio: sem espera


def test_robots_respeita_disallow():
    robots = "User-agent: *\nDisallow: /private\n"
    rc = RobotsCache(user_agent="TestBot", fetcher=lambda _u: robots)
    assert rc.allowed("http://x.com/publico/pagina") is True
    assert rc.allowed("http://x.com/private/segredo") is False


def test_robots_allow_on_error():
    rc_allow = RobotsCache(fetcher=lambda _u: None, allow_on_error=True)
    assert rc_allow.allowed("http://x.com/qualquer") is True
    rc_block = RobotsCache(fetcher=lambda _u: None, allow_on_error=False)
    assert rc_block.allowed("http://x.com/qualquer") is False


def test_robots_cache_por_dominio():
    calls = {"n": 0}

    def fetcher(_u):
        calls["n"] += 1
        return "User-agent: *\nDisallow:\n"

    rc = RobotsCache(fetcher=fetcher)
    rc.allowed("http://x.com/a")
    rc.allowed("http://x.com/b")     # mesmo domínio → não busca de novo
    assert calls["n"] == 1
