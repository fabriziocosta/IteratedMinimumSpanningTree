"""Opt-in browser regression against a separate Explorer workspace.

Run from a Python environment with Playwright installed:
  python webapp/frontend/tests/viewport_pan_browser.py
Set CHROME_EXECUTABLE to use a system Chrome instead of Playwright Chromium.
Build the frontend and install the backend webapp/.venv before running.
"""
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
from urllib.request import urlopen

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[3]
BACKEND = ROOT / "webapp" / ".venv" / "bin" / "python"
SEED = """
import json, numpy as np
from webapp.backend.app.store import Store
s = Store()
xy = np.random.default_rng(19).uniform(-6, 6, (400, 2))
d = s.create_dataset('Pan regression', 'tabular', [
    {'id': str(i), 'vector': p.tolist()} for i, p in enumerate(xy)])
r = s.create_run(d['id'], {'estimator': {}, 'vectorizer': {}}, 'Map')
cp = s.run_dir(r['id']) / 'coordinates.npy'
np.save(cp, xy)
fp = s.run_dir(r['id']) / 'features.npy'
np.save(fp, xy)
s.update_run(r['id'], status='succeeded', coordinate_path=str(cp), feature_path=str(fp))
print(json.dumps({'datasetId': d['id'], 'runId': r['id'],
                  'modality': 'tabular', 'startMode': 'existing',
                  'viewBounds': {'xmin': -6.5, 'xmax': 6.5, 'ymin': -6.5, 'ymax': 6.5},
                  'selectedId': '10', 'selectedPoint': {'x': float(xy[10,0]), 'y': float(xy[10,1])}}))
"""


def check(page, base, session, mode):
    page.add_init_script("sessionStorage.setItem('imste-explorer-session-v1', " + json.dumps(session) + ")")
    page.goto(base)
    name = {"Neighbors": "Neighborhood items", "Outliers": "Outlier candidates", "Agreement": "Agreement: Shared"}[mode]
    if mode != "Neighbors":
        page.get_by_role("button", name=mode, exact=True).click()
    page.wait_for_function(
        """name => document.querySelector('.global-plot .js-plotly-plot')?.data?.some(t => t.name===name && t.x.length)""",
        arg=name)
    plot = page.locator(".global-plot")
    ranges = """() => document.querySelector('.global-plot .js-plotly-plot')._fullLayout.xaxis.range.slice()"""
    initial = page.evaluate(ranges)
    assert page.evaluate("""() => document.querySelector('.global-plot .js-plotly-plot').data.every(t=>t.type==='scattergl')""")
    if mode == "Outliers":
        assert page.locator(".outlier-item").count() == 24
    box = plot.bounding_box()
    x, y = box["x"] + .57 * box["width"], box["y"] + .49 * box["height"]
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 72, y + 45, steps=8)
    assert abs(page.evaluate(ranges)[0] - initial[0]) > .5, "Pan must move the actual axes during drag"
    page.mouse.up()
    page.wait_for_function(
        """before => Math.abs(JSON.parse(sessionStorage.getItem('imste-explorer-session-v1')).viewBounds.xmin-before)>0.5""",
        arg=initial[0])
    after = page.evaluate(ranges)
    assert abs(after[0] - initial[0]) > .5, "Pan must not snap back after release"
    page.locator('.modebar-btn[data-title="Zoom in"]').click(force=True)
    page.wait_for_function(
        """before => {const r=document.querySelector('.global-plot .js-plotly-plot')._fullLayout.xaxis.range;return r[1]-r[0]<before*.75}""",
        arg=after[1]-after[0])
    selected = json.loads(session)["selectedPoint"]
    centered = """point => {const p=document.querySelector('.global-plot .js-plotly-plot')._fullLayout;const x=p.xaxis.range,y=p.yaxis.range;return Math.abs((x[0]+x[1])/2-point.x)<1e-5 && Math.abs((y[0]+y[1])/2-point.y)<1e-5}"""
    page.wait_for_function(centered, arg=selected)
    # Panning is still free; the minus button recenters on the chosen point.
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 60, y + 35, steps=8)
    page.mouse.up()
    page.wait_for_function("""point => {const r=document.querySelector('.global-plot .js-plotly-plot')._fullLayout.xaxis.range;return Math.abs((r[0]+r[1])/2-point.x)>.1}""", arg=selected)
    page.locator('.modebar-btn[data-title="Zoom out"]').click(force=True)
    page.wait_for_function(centered, arg=selected)
    print(f"{mode}: free pan, selection-centered plus/minus, synchronized WebGL traces.")



def check_path(page, base, session):
    page.add_init_script("sessionStorage.setItem('imste-explorer-session-v1', " + json.dumps(session) + ")")
    page.goto(base)
    page.wait_for_function("document.querySelector('.global-plot .js-plotly-plot')?.data?.some(t=>t.x.length)")
    page.get_by_role("button", name="Path", exact=True).click()
    overlay = page.locator(".map-path-overlay")
    box = overlay.bounding_box()

    def draw(coords):
        page.mouse.move(box["x"] + coords[0][0] * box["width"], box["y"] + coords[0][1] * box["height"])
        page.mouse.down()
        for x, y in coords[1:]:
            page.mouse.move(box["x"] + x * box["width"], box["y"] + y * box["height"], steps=20)
        page.mouse.up()
        page.wait_for_function("document.querySelector('.map-path-overlay polyline:nth-child(2)')?.getAttribute('points')?.length>0")
        assert overlay.evaluate("(el)=>getComputedStyle(el).pointerEvents") == "none"

    draw([(.15, .5), (.85, .5)])
    page.wait_for_function("document.querySelectorAll('.path-tile').length>0")
    small = page.locator(".path-results-heading strong").inner_text()
    width = page.get_by_role("spinbutton", name="Path thickness value in percent")
    width.fill("20")
    page.wait_for_function("before => document.querySelector('.path-results-heading strong')?.textContent !== before && document.querySelectorAll('.path-tile').length>0", arg=small)
    wide = page.locator(".path-results-heading strong").inner_text()
    assert int(wide.split()[0].replace(",", "")) > int(small.split()[0].replace(",", ""))
    before = overlay.locator("polyline").nth(1).get_attribute("points")
    page.mouse.move(box["x"] + box["width"]*.5, box["y"] + box["height"]*.5)
    page.mouse.down()
    page.mouse.move(box["x"] + box["width"]*.6, box["y"] + box["height"]*.55, steps=10)
    page.mouse.up()
    page.wait_for_function("before => document.querySelector('.map-path-overlay polyline:nth-child(2)').getAttribute('points')!==before", arg=before)
    assert page.locator(".path-results-heading strong").inner_text() == wide, "Panning must not change path membership"
    page.get_by_role("button", name="Arch", exact=True).click()
    draw([(.15, .65), (.85, .65)])
    assert len(overlay.locator("polyline").nth(1).get_attribute("points").split()) == 49
    page.get_by_role("button", name="Freehand", exact=True).click()
    draw([(.1, .2), (.3, .7), (.6, .3), (.9, .8)])
    assert len(overlay.locator("polyline").nth(1).get_attribute("points").split()) > 3
    page.wait_for_function("document.querySelectorAll('.path-tile').length>0")
    page.locator(".path-tile").first.dblclick()
    page.get_by_role("button", name="Close selected item").click()
    assert page.locator(".path-tile").count() > 0
    page.get_by_role("button", name="Neighbors", exact=True).click()
    assert overlay.count() == 0
    page.get_by_role("button", name="Path", exact=True).click()
    assert overlay.evaluate("(el)=>getComputedStyle(el).pointerEvents") == "none"
    page.get_by_role("button", name="Clear", exact=True).click()
    assert overlay.evaluate("(el)=>getComputedStyle(el).pointerEvents") == "auto"
    print("Path: straight, arch, freehand, expanding corridor, stable membership during pan, inspect/return, mode switch and clear.")


def main():
    with tempfile.TemporaryDirectory(prefix="imste-pan-regression-") as workspace:
        env = {**os.environ, "IMSTE_WEBAPP_WORKSPACE": workspace}
        session = subprocess.check_output([BACKEND, "-c", SEED], cwd=ROOT, env=env, text=True).strip()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        base = f"http://127.0.0.1:{port}"
        with subprocess.Popen([BACKEND, "-m", "webapp.backend.launch", "--host", "127.0.0.1", "--port", str(port)],
                              cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as server:
            try:
                for _ in range(100):
                    try:
                        with urlopen(base + "/api/health", timeout=1):
                            break
                    except OSError:
                        time.sleep(.2)
                else:
                    raise RuntimeError("Isolated Explorer did not start")
                with sync_playwright() as playwright:
                    options = {"headless": True, "args": ["--enable-webgl", "--use-angle=swiftshader"]}
                    if os.environ.get("CHROME_EXECUTABLE"):
                        options["executable_path"] = os.environ["CHROME_EXECUTABLE"]
                    browser = playwright.chromium.launch(**options)
                    for mode in ("Neighbors", "Outliers", "Agreement"):
                        page = browser.new_page(viewport={"width": 1440, "height": 900})
                        check(page, base, session, mode)
                        page.close()
                    page = browser.new_page(viewport={"width": 1440, "height": 900})
                    check_path(page, base, session)
                    page.close()
                    browser.close()
            finally:
                server.terminate()


if __name__ == "__main__":
    main()
