"""Take the screenshots of the Ghostink app and of its browser demo with Playwright (Chromium).

Usage (from the repository root, with the development dependencies installed):
    pip install -r requirements-dev.txt
    python -m playwright install chromium
    python scripts/take_screenshots.py              # both: the Gradio app, then the browser demo
    python scripts/take_screenshots.py --only app   # the Gradio app only
    python scripts/take_screenshots.py --only web   # the browser demo only

Gradio app: the script starts the app in a subprocess (GHOSTINK_NO_BROWSER=1), waits for it, takes
three screenshots after analyzing the example "AI text (test set)": desktop light and desktop dark
as full pages, mobile as the visible screen only, once the app has scrolled to the result
(reports/figures/app_screenshot.png, app_screenshot_dark.png, app_screenshot_mobile.png).

Browser demo: the script starts scripts/serve_web.py in a subprocess (output discarded), waits for
it, waits for the model to load, analyzes the same example and takes two screenshots: desktop light
as a full page (reports/figures/web_demo.png) and mobile (iPhone 13) as the visible screen only,
once the page has scrolled to the result (reports/figures/web_demo_mobile.png).

Each subprocess is stopped at the end, even after an error. The same checks run for both: the
verdict title must not have the body text color, the desktop scroll position must not move, the
mobile result card must be on screen, and the page must not overflow horizontally. Every network
request to a host other than 127.0.0.1 or localhost is recorded and reported at the end.
"""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

import texts  # noqa: E402  visible labels of the interface

URL = "http://127.0.0.1:7860/"
APP_PORT = 7860
WEB_PORT = 8000  # default port of scripts/serve_web.py
WEB_URL = f"http://127.0.0.1:{WEB_PORT}/"
STARTUP_TIMEOUT_S = 120
FIGURES_DIR = ROOT / "reports" / "figures"
LOCAL_HOSTS = {"127.0.0.1", "localhost"}
EXAMPLE_LABEL = texts.EXAMPLE_LABELS[1]  # "AI text (test set)"
DESKTOP = {"viewport": {"width": 1280, "height": 800}, "device_scale_factor": 2}


def port_in_use(host: str = "127.0.0.1", port: int = APP_PORT) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1)
        return sock.connect_ex((host, port)) == 0


def wait_for_app(process: subprocess.Popen, url: str = URL) -> None:
    deadline = time.monotonic() + STARTUP_TIMEOUT_S
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"The server exited during startup (exit code {process.returncode}).")
        try:
            with urllib.request.urlopen(url, timeout=3) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            pass
        time.sleep(1)
    raise TimeoutError(f"The server did not answer on {url} within {STARTUP_TIMEOUT_S} s.")


def stop(process: subprocess.Popen) -> None:
    process.terminate()
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=15)


def run_scenario(page, url: str, output: Path, full_page: bool = True) -> tuple[bool, int, int]:
    """Load the app, analyze the AI example, save a screenshot (full page, or the visible screen only).

    Records the scroll position just before clicking Analyze and after the result. With ``full_page=False``
    (mobile), waits until the app has scrolled so that the top of the result card (#gi-result) is on screen;
    with ``full_page=True`` (desktop), raises if the app changed the scroll position.

    Returns whether `.dark` is set, `document.documentElement.scrollWidth` and the viewport width (CSS px).
    Raises if the verdict title has the body text color (its verdict color was overridden).
    """
    page.goto(url, wait_until="networkidle")
    page.get_by_role("button", name=EXAMPLE_LABEL).click()
    analyze = page.locator("button.gi-primary")  # the Analyze button (elem_classes="gi-primary")
    page.wait_for_function(
        "() => { const b = document.querySelector('button.gi-primary'); return b !== null && !b.disabled; }",
        timeout=30_000,
    )
    analyze.scroll_into_view_if_needed()
    scroll_before = page.evaluate("window.scrollY")
    analyze.click()
    page.locator(".gi-card .gi-card-head").wait_for(state="visible", timeout=120_000)
    page.wait_for_function(
        "label => [...document.querySelectorAll('button')].some(b => b.textContent.trim() === label)",
        arg=texts.BUTTON_ANALYZE,
        timeout=60_000,
    )
    page.wait_for_timeout(1500)  # leaves time for the smooth scroll to end
    if not full_page:
        page.wait_for_function(
            "before => { const r = document.getElementById('gi-result').getBoundingClientRect();"
            " return window.scrollY > before && r.top > -1 && r.top < window.innerHeight; }",  # -1: sub-pixel rounding
            arg=scroll_before,
            timeout=10_000,
        )
    card_top = page.evaluate("Math.round(document.getElementById('gi-result').getBoundingClientRect().top)")
    verdict = page.locator(".gi-card .gi-card-head").inner_text().strip()
    is_dark = page.evaluate("document.querySelector('.dark') !== null")
    scroll_width = page.evaluate("document.documentElement.scrollWidth")
    title_color, body_color = page.evaluate(
        "() => [getComputedStyle(document.querySelector('.gi-card .gi-card-head')).color,"
        " getComputedStyle(document.querySelector('.gi-card .gi-card-explanation')).color]"
    )
    viewport_width = page.viewport_size["width"]
    scroll_after = page.evaluate("window.scrollY")
    viewport_height = page.viewport_size["height"]
    if full_page and scroll_after != scroll_before:
        raise RuntimeError(f"{output.name}: the scroll position moved from {scroll_before} to {scroll_after} px.")
    page.screenshot(path=str(output), full_page=full_page)
    print(
        f"{output.relative_to(ROOT)}: verdict {verdict!r}, full page: {full_page}, "
        f"scrollY {scroll_before} -> {scroll_after} px, result card top at {card_top} px "
        f"in a {viewport_height} px high viewport, "
        f".dark applied: {is_dark}, "
        f"scrollWidth {scroll_width} px for a {viewport_width} px viewport, "
        f"verdict title color {title_color} (body text {body_color})"
    )
    if title_color == body_color:
        raise RuntimeError(f"{output.name}: the verdict title has the body text color {body_color}.")
    return is_dark, scroll_width, viewport_width


def run_web_scenario(page, output: Path, full_page: bool = True) -> tuple[int, int]:
    """Load the browser demo, analyze the AI example, save a screenshot (full page, or the visible screen only).

    Waits for the model to load (the "Loading model" indicator #gi-loading is hidden once the weights are
    decoded). Records the scroll position just before clicking Analyze (#gi-analyze) and after the result.
    With ``full_page=False`` (mobile), waits until the page has scrolled so that the top of the result card
    (#gi-result-card, the target of the automatic scroll) is on screen; with ``full_page=True`` (desktop),
    raises if the page changed the scroll position.

    Returns `document.documentElement.scrollWidth` and the viewport width (CSS px).
    Raises if the verdict title has the body text color (its verdict color was overridden).
    """
    page.goto(WEB_URL, wait_until="networkidle")
    page.locator("#gi-loading").wait_for(state="hidden", timeout=60_000)
    page.get_by_role("button", name=EXAMPLE_LABEL).click()
    page.wait_for_function(
        "() => { const b = document.getElementById('gi-analyze'); return b !== null && !b.disabled; }",
        timeout=30_000,
    )
    analyze = page.locator("#gi-analyze")
    analyze.scroll_into_view_if_needed()
    scroll_before = page.evaluate("window.scrollY")
    analyze.click()
    page.locator("#gi-result .gi-card .gi-card-head").wait_for(state="visible", timeout=30_000)
    page.wait_for_timeout(1500)  # leaves time for the smooth scroll to end
    if not full_page:
        page.wait_for_function(
            "before => { const r = document.getElementById('gi-result-card').getBoundingClientRect();"
            " return window.scrollY > before && r.top > -1 && r.top < window.innerHeight; }",  # -1: sub-pixel rounding
            arg=scroll_before,
            timeout=10_000,
        )
    card_top = page.evaluate("Math.round(document.getElementById('gi-result-card').getBoundingClientRect().top)")
    verdict = page.locator("#gi-result .gi-card-head").inner_text().strip()
    gauge = page.locator("#gi-result .gi-gauge-value")
    gauge_text = gauge.inner_text().strip() if gauge.count() else "no gauge"
    dark_scheme = page.evaluate("window.matchMedia('(prefers-color-scheme: dark)').matches")
    scroll_width = page.evaluate("document.documentElement.scrollWidth")
    title_color, body_color = page.evaluate(
        "() => [getComputedStyle(document.querySelector('#gi-result .gi-card-head')).color,"
        " getComputedStyle(document.querySelector('#gi-result .gi-card-explanation')).color]"
    )
    viewport_width = page.viewport_size["width"]
    scroll_after = page.evaluate("window.scrollY")
    viewport_height = page.viewport_size["height"]
    if full_page and scroll_after != scroll_before:
        raise RuntimeError(f"{output.name}: the scroll position moved from {scroll_before} to {scroll_after} px.")
    page.screenshot(path=str(output), full_page=full_page)
    print(
        f"{output.relative_to(ROOT)}: verdict {verdict!r}, {gauge_text}, full page: {full_page}, "
        f"scrollY {scroll_before} -> {scroll_after} px, result card top at {card_top} px "
        f"in a {viewport_height} px high viewport, "
        f"prefers dark scheme: {dark_scheme}, "
        f"scrollWidth {scroll_width} px for a {viewport_width} px viewport, "
        f"verdict title color {title_color} (body text {body_color})"
    )
    if title_color == body_color:
        raise RuntimeError(f"{output.name}: the verdict title has the body text color {body_color}.")
    return scroll_width, viewport_width


def take_app_screenshots(browser, devices, record) -> None:
    """The three screenshots of the Gradio app, with the app started and stopped here."""
    if port_in_use(port=APP_PORT):
        raise RuntimeError("Port 7860 is already in use: stop the running app before taking the screenshots.")
    env = {**os.environ, "GHOSTINK_NO_BROWSER": "1"}
    process = subprocess.Popen([sys.executable, str(ROOT / "app" / "app.py")], cwd=ROOT, env=env)
    try:
        wait_for_app(process)
        scenarios = [
            (dict(DESKTOP), URL, "app_screenshot.png", True),
            (dict(DESKTOP), URL + "?__theme=dark", "app_screenshot_dark.png", True),
            (dict(devices["iPhone 13"]), URL, "app_screenshot_mobile.png", False),
        ]
        for options, url, name, full_page in scenarios:
            options.pop("default_browser_type", None)
            context = browser.new_context(**options)
            context.on("request", record)
            try:
                is_dark, scroll_width, viewport_width = run_scenario(
                    context.new_page(), url, FIGURES_DIR / name, full_page
                )
            finally:
                context.close()
            if "__theme=dark" in url and not is_dark:
                raise RuntimeError("?__theme=dark did not apply the .dark class.")
            if scroll_width > viewport_width:
                raise RuntimeError(f"{name}: horizontal overflow ({scroll_width} px > {viewport_width} px).")
    finally:
        stop(process)


def take_web_screenshots(browser, devices, record) -> None:
    """The two screenshots of the browser demo, with scripts/serve_web.py started and stopped here."""
    if port_in_use(port=WEB_PORT):
        raise RuntimeError(f"Port {WEB_PORT} is already in use: stop the running server before taking the screenshots.")
    # The server output is discarded: an unread pipe would fill up and block the server.
    process = subprocess.Popen(
        [sys.executable, str(ROOT / "scripts" / "serve_web.py")],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        wait_for_app(process, WEB_URL)
        scenarios = [
            ({**DESKTOP, "color_scheme": "light"}, "web_demo.png", True),
            ({**devices["iPhone 13"], "color_scheme": "light"}, "web_demo_mobile.png", False),
        ]
        for options, name, full_page in scenarios:
            options.pop("default_browser_type", None)
            context = browser.new_context(**options)
            context.on("request", record)
            try:
                scroll_width, viewport_width = run_web_scenario(context.new_page(), FIGURES_DIR / name, full_page)
            finally:
                context.close()
            if scroll_width > viewport_width:
                raise RuntimeError(f"{name}: horizontal overflow ({scroll_width} px > {viewport_width} px).")
    finally:
        stop(process)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Take the screenshots of the Ghostink app and browser demo.")
    parser.add_argument(
        "--only",
        choices=("app", "web"),
        default=None,
        help="take only the Gradio app screenshots (app) or only the browser demo screenshots (web); default: both",
    )
    args = parser.parse_args(argv)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    external: list[str] = []

    def record(request) -> None:
        parsed = urlparse(request.url)
        if parsed.scheme in ("http", "https", "ws", "wss") and parsed.hostname not in LOCAL_HOSTS:
            external.append(request.url)

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        try:
            if args.only in (None, "app"):
                take_app_screenshots(browser, playwright.devices, record)
            if args.only in (None, "web"):
                take_web_screenshots(browser, playwright.devices, record)
        finally:
            browser.close()

    if external:
        print(f"External requests ({len(external)}):")
        for url in sorted(set(external)):
            print(f"  {url}")
    else:
        print("External requests: none")
    return 0


if __name__ == "__main__":
    sys.exit(main())
