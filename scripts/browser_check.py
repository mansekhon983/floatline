"""Exercise a built report in Chromium. Only the CI browser job needs Playwright."""
import csv
import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright


def check(browser, path, width):
    errors = []
    page = browser.new_page(viewport={"width": width, "height": 900})
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(path.as_uri())
    data = json.loads(page.locator("#run").text_content())
    summary = data["summary"]
    count = len(summary["sites"])
    assert page.locator("#chart svg").count() == 1
    assert page.locator(".heat .cell").count() == count * 26
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    for key, metrics in summary["scores"].items():
        page.locator(f'#choices [data-model="{key}"]').click()
        for adjusted in (False, True):
            page.locator("#adjust").set_checked(adjusted)
            got = page.evaluate("scores(model, 0, T)")
            reference = metrics["adjusted" if adjusted else "raw"]
            for stat in ("wape", "coverage", "mae", "width"):
                assert abs(got[stat] - reference[stat]) < 1e-5, (key, stat)
    page.locator('[data-days="28"]').click()
    page.locator("#site").select_option("1")
    page.locator("#chart").press("Home")
    assert page.locator("#chart").get_attribute("aria-valuenow") == "1"
    page.locator("#chart").press("ArrowRight")
    assert page.locator("#chart").get_attribute("aria-valuenow") == "2"
    page.locator(".heat .cell").first.click()
    assert page.locator("#site").input_value() == "0"
    page.locator('[data-page="planner"]').click()
    page.locator("#buffer").fill("100")
    page.locator("#cap").check()
    page.locator('#policyRows [data-model="neural"]').click()
    assert page.locator("#siteRows tr").count() == count
    assert page.evaluate("""run.budget.every((v,t) =>
        allocations(model,t).reduce((a,b)=>a+b,0) <= v+0.001)""")
    with page.expect_download() as download:
        page.locator("#export").click()
    with download.value.path().open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == count * 28
    assert all(row["buffer_percent"] == "100" and row["fleet_cap"] for row in rows)
    page.locator('[data-page="method"]').click()
    assert "bootstrap" in page.locator("#results").text_content()
    assert not errors, errors
    page.close()


if __name__ == "__main__":
    with sync_playwright() as p:
        browser = p.chromium.launch()
        for arg in sys.argv[1:] or ["demo/index.html"]:
            for width in (390, 1366):
                check(browser, Path(arg).resolve(), width)
                print(f"Passed {arg} at {width}px")
        browser.close()
