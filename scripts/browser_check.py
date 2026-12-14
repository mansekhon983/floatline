"""Exercise a standalone or combined report in Chromium. Requires Playwright."""
import csv
import math
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright


def dataset_id(summary):
    source = summary["source"]
    return f"synthetic{len(summary['sites'])}" if source == "synthetic" else source


def check_forecasts(page, summary, etl):
    count = len(summary["sites"])
    assert page.evaluate("meta.sha256") == summary["sha256"]
    assert page.locator("#site option").count() == count
    assert page.locator("#chart svg").count() == 1
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    audit = page.locator("#audit")
    if etl:
        assert etl["daily_sha256"] == summary["sha256"]
        assert audit.is_visible()
        assert str(etl["audit"]["rows"]) in audit.locator("summary").text_content().replace(",", "")
        audit.locator("summary").click()
        assert page.locator("#auditBody").is_visible()
        counts = page.locator("#auditBody dd").all_text_contents()
        assert [int(x.replace(",", "")) for x in counts] == [
            etl["audit"][k] for k in ("accepted", "invalid", "duplicates", "conflicts")
        ]
        audit.locator("summary").click()
    else:
        assert audit.is_hidden()

    cells = page.locator(".heat .cell")
    assert cells.count() == min(12, count) * 26
    if count > 12:
        page.locator("#next").click()
        assert cells.first.get_attribute("data-site") == "12"
        page.locator("#previous").click()
        assert cells.first.get_attribute("data-site") == "0"

    for key, metrics in summary["scores"].items():
        page.locator(f'#choices [data-model="{key}"]').click()
        for adjusted in (False, True):
            page.locator("#adjust").set_checked(adjusted)
            got = page.evaluate("scores(model, 0, T)")
            reference = metrics["adjusted" if adjusted else "raw"]
            for stat in ("wape", "coverage", "mae", "width"):
                expected = reference[stat]
                if expected is None:
                    assert got[stat] is None
                else:
                    assert math.isclose(got[stat], expected, rel_tol=1e-10, abs_tol=1e-5), (
                        dataset_id(summary), key, adjusted, stat, got[stat], expected
                    )

    page.locator('[data-days="28"]').click()
    assert cells.count() == min(12, count) * 4
    if count > 1:
        page.locator("#site").select_option("1")
    chart = page.locator("#chart")
    chart.press("Home")
    assert chart.get_attribute("aria-valuenow") == "1"
    chart.press("ArrowRight")
    assert chart.get_attribute("aria-valuenow") == "2"
    cells.first.click()
    assert page.locator("#site").input_value() == "0"


def check_planner(page, summary):
    page.locator('[data-page="planner"]').click()
    page.locator("#buffer").fill("100")
    page.locator("#cap").check()
    page.locator('#policyRows [data-model="neural"]').click()
    assert page.locator("#siteRows tr").count() == len(summary["sites"])
    assert page.evaluate("""run.budget.every((v,t) =>
        allocations(model,t).reduce((a,b)=>a+b,0) <= v+0.001)""")
    # One row per forecast plus the rule-of-thumb incumbent; costs follow the ratio.
    assert page.locator("#policyRows tr").count() == 5
    assert page.locator("#policyRows tr.rule").count() == 1
    cheap = page.evaluate("plan(model, network).cost")
    page.locator("#ratio").fill("50")
    page.locator("#ratio").dispatch_event("input")
    assert page.evaluate("plan(model, network).cost") >= cheap
    assert "98.0%" in page.locator("#ratioNote").text_content()
    page.locator("#ratio").fill("9")
    page.locator("#ratio").dispatch_event("input")
    with page.expect_download() as download:
        page.locator("#export").click()
    with download.value.path().open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(summary["sites"]) * 28
    assert {row["atm"] for row in rows} == set(summary["sites"])
    assert all(row["buffer_percent"] == "100" and row["fleet_cap"] for row in rows)
    # Single reports built before the dataset picker have no dataset column.
    if page.locator("#dataset").count() or "dataset" in rows[0]:
        assert {row["dataset"] for row in rows} == {dataset_id(summary)}
    page.locator('[data-page="method"]').click()
    if summary["neural_vs"]["weekday"]["ci95"]:
        assert "bootstrap" in page.locator("#results").text_content()


def switch_dataset(page, index):
    # Switch with a non-default model, period, calibration setting, ATM and date.
    page.locator('[data-page="review"]').click()
    page.locator('#choices [data-model="weekday"]').click()
    page.locator("#adjust").uncheck()
    page.locator("#site").select_option("1")
    page.locator("#chart").press("Home")
    page.locator("#dataset").select_option(str(index))
    assert page.locator("#review").is_visible()
    assert page.locator('#choices [data-model="weekday"]').get_attribute("aria-pressed") == "true"
    assert not page.locator("#adjust").is_checked()
    assert page.locator("#site").input_value() == "0"
    assert page.locator("#chart").get_attribute("aria-valuenow") == "28"
    assert page.locator('[data-days="28"]').get_attribute("aria-pressed") == "true"
    page.locator('[data-days="182"]').click()


def check(browser, path, width):
    errors = []
    page = browser.new_page(viewport={"width": width, "height": 900})
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(path.as_uri())
    # Read the independent reference scores without transferring the full panels.
    runs = page.evaluate("""() => {
        const root = JSON.parse(document.getElementById("run").textContent);
        return [root, ...(root.benchmarks || [])].map(({summary, etl}) => [summary, etl || null]);
    }""")
    picker = page.locator("#dataset")
    if len(runs) > 1:
        assert picker.is_visible()
        assert [dataset_id(summary) for summary, _ in runs] == [
            "tehran", "nn5", "synthetic12", "synthetic120"
        ]
        assert [bool(etl) for _, etl in runs] == [False, False, True, True]
        assert picker.input_value() == "0"
    else:
        assert picker.is_hidden()

    for index, (summary, etl) in enumerate(runs):
        if index:
            switch_dataset(page, index)
        check_forecasts(page, summary, etl)
        check_planner(page, summary)

    if len(runs) > 1:
        picker.select_option("0")
        assert page.locator("#method").is_visible()
        assert page.evaluate("meta.sha256") == runs[0][0]["sha256"]
        page.locator('[data-page="review"]').click()
        assert page.locator("#audit").is_hidden()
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
