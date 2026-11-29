"""Take the screenshots of the Ghostink app with Playwright (Chromium).

Usage (from the repository root, with the development dependencies installed):
    pip install -r requirements-dev.txt
    python -m playwright install chromium
    python scripts/take_screenshots.py

The script starts the app in a subprocess (GHOSTINK_NO_BROWSER=1), waits for it, takes three
screenshots after analyzing the example "AI text (test set)": desktop light and desktop dark as
full pages, mobile as the visible screen only, once the app has scrolled to the result. It then
stops the app, even after an error. Every network request to a host other than 127.0.0.1 or
localhost is recorded and reported at the end.
"""

from __future__ import annotations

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
STARTUP_TIMEOUT_S = 120
FIGURES_DIR = ROOT / "reports" / "figures"
LOCAL_HOSTS = {"127.0.0.1", "localhost"}
EXAMPLE_LABEL = texts.EXAMPLE_LABELS[1]  # "AI text (test set)"


def port_in_use(host: str = "127.0.0.1", port: int = 7860) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1)
        return sock.connect_ex((host, port)) == 0


def wait_for_app(process: subprocess.Popen) -> None:
    deadline = time.monotonic() + STARTUP_TIMEOUT_S
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"The app exited during startup (exit code {process.returncode}).")
        try:
            with urllib.request.urlopen(URL, timeout=3) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            pass
        time.sleep(1)
    raise TimeoutError(f"The app did not answer on {URL} within {STARTUP_TIMEOUT_S} s.")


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


def main() -> int:
    if port_in_use():
        raise RuntimeError("Port 7860 is already in use: stop the running app before taking the screenshots.")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "GHOSTINK_NO_BROWSER": "1"}
    process = subprocess.Popen([sys.executable, str(ROOT / "app" / "app.py")], cwd=ROOT, env=env)
    external: list[str] = []

    def record(request) -> None:
        parsed = urlparse(request.url)
        if parsed.scheme in ("http", "https", "ws", "wss") and parsed.hostname not in LOCAL_HOSTS:
            external.append(request.url)

    try:
        wait_for_app(process)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            try:
                scenarios = [
                    (
                        {"viewport": {"width": 1280, "height": 800}, "device_scale_factor": 2},
                        URL,
                        "app_screenshot.png",
                        True,
                    ),
                    (
                        {"viewport": {"width": 1280, "height": 800}, "device_scale_factor": 2},
                        URL + "?__theme=dark",
                        "app_screenshot_dark.png",
                        True,
                    ),
                    (dict(playwright.devices["iPhone 13"]), URL, "app_screenshot_mobile.png", False),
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
                browser.close()
    finally:
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=15)

    if external:
        print(f"External requests ({len(external)}):")
        for url in sorted(set(external)):
            print(f"  {url}")
    else:
        print("External requests: none")
    return 0


if __name__ == "__main__":
    sys.exit(main())
