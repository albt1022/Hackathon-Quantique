"""Render index.html headless (Playwright + Chromium) at laptop and phone widths, report JS errors."""
import os
from playwright.sync_api import sync_playwright
HERE = os.path.dirname(os.path.abspath(__file__))
with sync_playwright() as p:
    b = p.chromium.launch()
    for w, name, theme in [(1280, "wide", "light"), (420, "phone", "dark")]:
        pg = b.new_page(viewport={"width": w, "height": 900}, color_scheme=theme)
        errs = []
        pg.on("pageerror", lambda e: errs.append(str(e)))
        pg.goto("file://" + os.path.join(HERE, "index.html")); pg.wait_for_timeout(1500)
        pg.screenshot(path=os.path.join(HERE, f"screenshot_{name}.png"), full_page=True)
        print(name, "JS errors:", errs or "none")
    b.close()
