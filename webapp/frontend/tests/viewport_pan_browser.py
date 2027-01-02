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


def check_neighborhood_controls(page):
    controls = page.get_by_role("group", name="Neighborhood display")
    slider = controls.get_by_role("slider", name="Neighborhood width, odd sizes from 3 to 19")
    assert controls.locator("xpath=..").evaluate("(el)=>el.classList.contains('neighborhood-panel')")
    assert not page.locator(".parameters-sidebar .grid-controls").count()
    controls.scroll_into_view_if_needed()
    assert controls.evaluate("(el)=>el.scrollWidth<=el.clientWidth+1")
    assert controls.evaluate("(el)=>Array.from(el.children).every(c=>c.getBoundingClientRect().right<=el.getBoundingClientRect().right+1)")
    initial = slider.input_value()
    slider.fill("11" if initial != "11" else "9")
    assert controls.locator("output").first.inner_text() == f"{slider.input_value()}×{slider.input_value()}"
    page.wait_for_function("document.querySelector('.neighborhood-grid').style.getPropertyValue('--grid-size')===" + json.dumps(slider.input_value()))
    original_shape = "Hexagonal" if controls.get_by_role("button", name="Hexagonal").get_attribute("aria-pressed") == "true" else "Square"
    new_shape = "Square" if original_shape == "Hexagonal" else "Hexagonal"
    controls.get_by_role("button", name=new_shape).click()
    assert controls.get_by_role("button", name=new_shape).get_attribute("aria-pressed") == "true"
    page.get_by_role("button", name="Agreement", exact=True).click()
    assert not controls.count()
    page.get_by_role("button", name="Neighbors", exact=True).click()
    assert controls.get_by_role("button", name=new_shape).get_attribute("aria-pressed") == "true"
    controls.get_by_role("button", name=original_shape).click()
    slider.fill(initial)
    print("Neighborhood controls: in the inspection column, responsive and retained across tabs.")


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
        k=page.get_by_role("slider",name="Neighbors (k)",exact=True)
        k_value=page.get_by_role("spinbutton",name="Neighbors (k) value",exact=True)
        count=page.get_by_role("slider",name="Top candidates",exact=True)
        count_value=page.get_by_role("spinbutton",name="Top candidates value",exact=True)
        assert k.input_value()=="15" and k_value.input_value()=="15"
        assert count.input_value()=="24" and count_value.input_value()=="24"
        k.fill("20")
        assert k_value.input_value()=="20"
        count_value.fill("18")
        assert count.input_value()=="18"
        page.wait_for_function("document.querySelectorAll('.outlier-item').length===18&&document.querySelector('.neighborhood-footer').textContent.includes('k=20')")
        page.get_by_role("button",name="Increase top candidates",exact=True).click()
        assert count_value.input_value()=="19" and count.input_value()=="19"
        count.fill("24")
        k_value.fill("15")
        k_value.press("Enter")
        page.wait_for_function("document.querySelectorAll('.outlier-item').length===24&&document.querySelector('.neighborhood-footer').textContent.includes('k=15')")
        page.locator(".outlier-controls").screenshot(path="/tmp/imste-outlier-sliders.png")
        count.fill("100")
        page.wait_for_function("document.querySelectorAll('.outlier-list > .outlier-item').length===100")
        # Grid rows must honor their content even when the list is much taller
        # than the visible panel; scroll rather than overlapping captions.
        def check_card_layout():
            assert page.locator(".outlier-list").evaluate("(el)=>el.scrollHeight>el.clientHeight")
            assert page.locator(".outlier-list > .outlier-item").evaluate_all("""cards=>cards.every((card,i)=>{const box=card.getBoundingClientRect(),info=card.querySelector('.outlier-item-info').getBoundingClientRect(),preview=card.querySelector('.outlier-preview').getBoundingClientRect();return info.top>=preview.bottom-1&&info.bottom<=box.bottom+1&&cards.slice(0,i).every(other=>{const b=other.getBoundingClientRect();return Math.min(box.right,b.right)-Math.max(box.left,b.left)<=1||Math.min(box.bottom,b.bottom)-Math.max(box.top,b.top)<=1})})""")
        check_card_layout()
        page.locator(".outlier-list").screenshot(path="/tmp/imste-outlier-no-overlap.png")
        count.fill("24")
        page.wait_for_function("document.querySelectorAll('.outlier-list > .outlier-item').length===24")
    if mode=="Agreement":
        k=page.get_by_role("slider",name="Neighbors (k)",exact=True)
        numeric=page.get_by_role("spinbutton",name="Neighbors (k) value",exact=True)
        assert k.input_value()==numeric.input_value()=="15"
        previous=page.locator(".agreement-score").inner_text()
        before=k.bounding_box()
        old_tiles=page.locator(".agreement-groups .agreement-item").count()
        pending=[]
        def hold(route):
            pending.append(route)
        page.route("**/agreement?**",hold)
        k.fill("20")
        assert numeric.input_value()=="20"
        page.wait_for_function("document.querySelector('.agreement-score')?.getAttribute('aria-busy')==='true'")
        page.wait_for_timeout(250)
        assert pending
        assert page.locator(".agreement-score").inner_text()==previous
        assert page.locator(".agreement-groups .agreement-item").count()==old_tiles
        assert k.bounding_box()==before, "Slider must not move while agreement is pending"
        pending[0].continue_()
        page.unroute("**/agreement?**",hold)
        page.wait_for_function("document.querySelector('.agreement-score')?.textContent.includes('/20 preserved')")
        assert k.bounding_box()==before, "Slider must remain fixed when the new score arrives"
        numeric.fill("17")
        assert k.input_value()=="17"
        page.get_by_role("button",name="Decrease neighbors (k)",exact=True).click()
        assert numeric.input_value()=="16"
        k.fill("15")
        page.wait_for_function("document.querySelector('.agreement-score')?.textContent.includes('/15 preserved')")
        page.locator(".agreement-controls").screenshot(path="/tmp/imste-agreement-slider.png")
    box = plot.bounding_box()
    x, y = box["x"] + .57 * box["width"], box["y"] + .49 * box["height"]
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 72, y + 45, steps=8)
    page.wait_for_function("before=>Math.abs(document.querySelector('.global-plot .js-plotly-plot')._fullLayout.xaxis.range[0]-before)>.5", arg=initial[0])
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
    selected_id = json.loads(session)["selectedId"]
    assert page.evaluate("""id=>{const gd=document.querySelector('.global-plot .js-plotly-plot');const t=gd.data.find(t=>t.name==='Selected item');return t?.marker?.line?.color==='#2874c6'&&t.customdata[0]===id&&gd.data.filter(t=>t.meta==='map-highlight'&&t.name!=='Selected item').every(t=>!Array.from(t.customdata??[]).includes(id))}""",arg=selected_id)
    # Find a truly blank location in screen coordinates and click it. This is
    # independent of the current map's world scale and does not rely on an API miss.
    empty=page.evaluate("""()=>{const gd=document.querySelector('.global-plot .js-plotly-plot'), f=gd._fullLayout, r=gd.getBoundingClientRect(), pts=gd.data.filter(t=>t.meta!=='map-highlight'&&t.visible!==false).flatMap(t=>Array.from(t.x,(x,i)=>[f.xaxis.d2p(x),f.yaxis.d2p(t.y[i])]));for(let y=40;y<f._size.h-10;y+=9)for(let x=10;x<f._size.w-10;x+=9)if(pts.every(p=>Math.hypot(p[0]-x,p[1]-y)>16))return [r.left+f._size.l+x,r.top+f._size.t+y];return null}""")
    assert empty
    page.mouse.click(*empty)
    page.wait_for_function("JSON.parse(sessionStorage.getItem('imste-explorer-session-v1')).selectedId===''")
    page.wait_for_function("!document.querySelector('.global-plot .js-plotly-plot').data.some(t=>t.name==='Selected item')")
    page.wait_for_timeout(350)
    if mode=="Outliers":
        assert page.get_by_role("button",name="Outliers",exact=True).get_attribute("aria-pressed")=="true"
    point=page.evaluate("""()=>{const gd=document.querySelector('.global-plot .js-plotly-plot'), f=gd._fullLayout, r=gd.getBoundingClientRect();for(const t of gd.data){if(t.meta==='map-highlight'||t.visible===false)continue;for(let i=0;i<t.x.length;i++){const x=f.xaxis.d2p(t.x[i]),y=f.yaxis.d2p(t.y[i]);if(x>15&&x<f._size.w-15&&y>35&&y<f._size.h-15)return [r.left+f._size.l+x,r.top+f._size.t+y]}}return null}""")
    assert point
    page.mouse.click(*point)
    page.wait_for_function("JSON.parse(sessionStorage.getItem('imste-explorer-session-v1')).selectedId!==''")
    page.wait_for_function("document.querySelector('.global-plot .js-plotly-plot').data.some(t=>t.name==='Selected item'&&t.marker.line.color==='#2874c6')")
    print(f"{mode}: free pan, selection-centered plus/minus, blue selection and empty-space deselection.")



def check_path(page, base, session):
    page.add_init_script("sessionStorage.setItem('imste-explorer-session-v1', " + json.dumps(session) + ")")
    page.goto(base)
    page.wait_for_function("document.querySelector('.global-plot .js-plotly-plot')?.data?.some(t=>t.x.length)")
    page.get_by_role("button", name="Path", exact=True).click()
    overlay = page.locator(".map-path-overlay")
    group = page.locator(".path-controls .renderer-toggle")
    group_box, last_box = group.bounding_box(), group.locator("button").last.bounding_box()
    assert float(group.evaluate("(el)=>parseFloat(getComputedStyle(el).columnGap)"))>=5
    assert group_box["x"] + group_box["width"] - last_box["x"] - last_box["width"] < 8, "Segment background must hug its last alternative"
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
    count=int(wide.split()[0].replace(",",""))
    def coverage():
        ranges=page.locator(".path-tile").evaluate_all("(tiles)=>tiles.map(t=>[Number(t.dataset.start),Number(t.dataset.end),Number(t.dataset.count)])")
        cursor=0
        for start,end,n in ranges:
            assert start==cursor and n==end-start
            cursor=end
        assert cursor==count
        return ranges
    original=coverage()
    assert len(original)<count
    assert page.locator(".path-tile").last.locator(".outlier-item-info span").inner_text().endswith("100%")
    assert "0" in page.locator(".path-tile").first.locator(".outlier-item-info span").inner_text()
    groups=page.locator(".collapsed-path-tile")
    group=groups.nth(groups.count()//2)
    start,end=int(group.get_attribute("data-start")),int(group.get_attribute("data-end"))
    group.click()
    focus=page.locator(".path-band-focus .path-tile")
    assert int(focus.first.get_attribute("data-start"))==start and int(focus.last.get_attribute("data-end"))==end
    assert focus.count()>1
    assert page.locator(".path-band-before").count()==1 and page.locator(".path-band-after").count()==1
    coverage()
    page.locator(".path-results").screenshot(path="/tmp/imste-path-focus-context.png")
    page.get_by_role("button",name="Back one path level").click()
    assert coverage()==original
    group=page.locator(".collapsed-path-tile").nth(groups.count()//2)
    group.click()
    overview=page.get_by_role("button",name="Reset path overview")
    assert overview.inner_text().strip()=="0–100%"
    assert overview.bounding_box()["y"] < page.locator(".path-results").bounding_box()["y"]
    overview.click()
    assert coverage()==original
    assert int(wide.split()[0].replace(",", "")) > int(small.split()[0].replace(",", ""))
    before = overlay.locator("polyline").nth(1).get_attribute("points")
    page.mouse.move(box["x"] + box["width"]*.5, box["y"] + box["height"]*.5)
    page.mouse.down()
    page.mouse.move(box["x"] + box["width"]*.6, box["y"] + box["height"]*.55, steps=10)
    page.mouse.up()
    page.wait_for_function("before => document.querySelector('.map-path-overlay polyline:nth-child(2)').getAttribute('points')!==before", arg=before)
    assert page.locator(".path-results-heading strong").inner_text() == wide, "Panning must not change path membership"
    def position(handle):
        return overlay.locator(f'[data-path-handle="{handle}"]').evaluate("(el)=>{const r=el.getBoundingClientRect();return [r.x+r.width/2,r.y+r.height/2]}")
    def drag_handle(handle, dest):
        start=position(handle)
        page.mouse.move(*start)
        page.mouse.down()
        page.mouse.move(*dest,steps=10)
        page.mouse.up()
        page.wait_for_function("""([handle,dest])=>{const r=document.querySelector('[data-path-handle="'+handle+'"]').getBoundingClientRect();return Math.hypot(r.x+r.width/2-dest[0],r.y+r.height/2-dest[1])<2}""",arg=[handle,dest])
    old_end=position('end')
    start=position('start')
    drag_handle('start',[start[0]+40,start[1]+45])
    assert position('end') == old_end, "Moving one endpoint must not move the other"
    page.get_by_role("button", name="Arch", exact=True).click()
    draw([(.15, .65), (.85, .65)])
    assert len(overlay.locator("polyline").nth(1).get_attribute("points").split()) == 49
    start, end, mid = position('start'), position('end'), position('midpoint')
    drag_handle('midpoint',[mid[0]+10,mid[1]+95])
    assert position('start') == start and position('end') == end
    assert len(overlay.locator("polyline").nth(1).get_attribute("points").split()) == 49
    new_mid = position('midpoint')
    drag_handle('end',[end[0]-30,end[1]+35])
    assert position('midpoint') == new_mid
    options=page.get_by_role("group",name="Path shape").locator("button")
    assert options.all_inner_texts()==["Line","Arch","Bézier","Freehand"]
    assert all(v=="center" for v in options.evaluate_all("(buttons)=>buttons.map(b=>getComputedStyle(b).alignItems)"))
    page.get_by_role("button", name="Bézier", exact=True).click()
    draw([(.15,.55),(.85,.55)])
    assert len(overlay.locator("polyline").nth(1).get_attribute("points").split())==61
    other=position('anchor2')
    first=position('anchor1')
    drag_handle('anchor1',[first[0]+10,first[1]+40])
    assert position('anchor2')==other
    first=position('anchor1')
    drag_handle('anchor2',[other[0]-10,other[1]-35])
    assert position('anchor1')==first
    end=position('end')
    drag_handle('end',[end[0]-30,end[1]+30])
    assert position('anchor1')==first
    page.get_by_role("button", name="Freehand", exact=True).click()
    draw([(.1, .2), (.3, .7), (.6, .3), (.9, .8)])
    assert len(overlay.locator("polyline").nth(1).get_attribute("points").split()) > 3
    page.wait_for_function("document.querySelectorAll('.path-tile').length>0")
    for _ in range(10):
        leaf=page.locator('.path-tile[data-count="1"]')
        if leaf.count(): break
        page.locator(".collapsed-path-tile").first.click()
    assert leaf.count()>0
    leaf.first.click()
    page.wait_for_function("""()=>{const gd=document.querySelector('.global-plot .js-plotly-plot'), t=gd.data.find(t=>t.name==='Selected item'),id=JSON.parse(sessionStorage.getItem('imste-explorer-session-v1')).selectedId;return t?.customdata[0]===id&&t.marker.line.color==='#2874c6'&&!gd.data.some(t=>t.name==='Path instances'&&Array.from(t.customdata??[]).includes(id))}""")
    leaf.first.dblclick()
    page.get_by_role("button", name="Close selected item").click()
    assert page.locator(".path-tile").count() > 0
    page.get_by_role("button", name="Neighbors", exact=True).click()
    assert overlay.count() == 0
    page.get_by_role("button", name="Path", exact=True).click()
    assert overlay.evaluate("(el)=>getComputedStyle(el).pointerEvents") == "none"
    page.get_by_role("button", name="Clear", exact=True).click()
    assert overlay.evaluate("(el)=>getComputedStyle(el).pointerEvents") == "auto"
    print("Path: straight, arch, freehand, expanding corridor, stable membership during pan, inspect/return, mode switch and clear.")


def check_path_touch(browser, base, session):
    page=browser.new_page(viewport={"width":390,"height":844},is_mobile=True,has_touch=True,device_scale_factor=2)
    page.add_init_script("sessionStorage.setItem('imste-explorer-session-v1', " + json.dumps(session) + ")")
    page.goto(base)
    page.wait_for_function("document.querySelector('.global-plot .js-plotly-plot')?.data?.some(t=>t.x.length)")
    page.get_by_role("button", name="Path", exact=True).tap()
    page.get_by_role("button", name="Arch", exact=True).tap()
    shape_group=page.get_by_role("group",name="Path shape")
    assert shape_group.evaluate("(el)=>el.scrollWidth<=el.clientWidth+1")
    overlay=page.locator(".map-path-overlay")
    overlay.scroll_into_view_if_needed()
    page.wait_for_timeout(200)
    cdp=page.context.new_cdp_session(page)
    def touch_drag(start,end):
        cdp.send("Input.dispatchTouchEvent",{"type":"touchStart","touchPoints":[{"x":start[0],"y":start[1]}]})
        for i in range(1,16):
            t=i/15
            cdp.send("Input.dispatchTouchEvent",{"type":"touchMove","touchPoints":[{"x":start[0]+(end[0]-start[0])*t,"y":start[1]+(end[1]-start[1])*t}]})
        cdp.send("Input.dispatchTouchEvent",{"type":"touchEnd","touchPoints":[]})
    box=overlay.bounding_box()
    a=[box["x"]+.2*box["width"],box["y"]+.6*box["height"]]
    b=[box["x"]+.8*box["width"],box["y"]+.6*box["height"]]
    touch_drag(a,b)
    page.wait_for_function("document.querySelector('.map-path-overlay')?.classList.contains('drawing')===false")
    def position(handle):
        return overlay.locator(f'[data-path-handle="{handle}"]').evaluate("(el)=>{const r=el.getBoundingClientRect();return [r.x+r.width/2,r.y+r.height/2]}")
    def edit(handle, delta):
        start=position(handle); dest=[start[0]+delta[0],start[1]+delta[1]]
        touch_drag(start,dest)
        page.wait_for_function("""([handle,dest])=>{const r=document.querySelector('[data-path-handle="'+handle+'"]').getBoundingClientRect();return Math.hypot(r.x+r.width/2-dest[0],r.y+r.height/2-dest[1])<3}""",arg=[handle,dest])
    end=position('end')
    scroll=page.evaluate('window.scrollY')
    edit('start',[25,30])
    assert position('end')==end
    mid=position('midpoint')
    edit('midpoint',[0,70])
    assert position('midpoint')[1]>mid[1]+65
    assert position('end')==end
    assert page.evaluate('window.scrollY') == scroll
    page.wait_for_function("document.querySelectorAll('.path-tile').length>0")
    # The touch targets are at least 44px, and the map did not scroll during the gesture.
    assert overlay.locator('[data-path-handle="start"] .path-handle-hit').evaluate("(el)=>el.getBoundingClientRect().width")>=44
    page.get_by_role("button",name="Bézier",exact=True).tap()
    overlay.scroll_into_view_if_needed()
    page.wait_for_timeout(200)
    box=overlay.bounding_box()
    a=[box["x"]+.2*box["width"],box["y"]+.6*box["height"]]
    b=[box["x"]+.8*box["width"],box["y"]+.6*box["height"]]
    touch_drag(a,b)
    page.wait_for_function("document.querySelector('.map-path-overlay')?.classList.contains('drawing')===false")
    other=position('anchor2')
    edit('anchor1',[0,30])
    assert position('anchor2')==other
    first=position('anchor1')
    edit('anchor2',[0,-25])
    assert position('anchor1')==first
    page.screenshot(path="/tmp/imste-mobile-bezier-handles.png")
    page.wait_for_function("document.querySelectorAll('.path-tile').length>0")
    empty=page.evaluate("""()=>{const gd=document.querySelector('.global-plot .js-plotly-plot'), f=gd._fullLayout, r=gd.getBoundingClientRect(), pts=gd.data.filter(t=>t.meta!=='map-highlight'&&t.visible!==false).flatMap(t=>Array.from(t.x,(x,i)=>[f.xaxis.d2p(x),f.yaxis.d2p(t.y[i])]));for(let y=40;y<f._size.h-10;y+=9)for(let x=10;x<f._size.w-10;x+=9){const xx=r.left+f._size.l+x, yy=r.top+f._size.t+y;if(yy>0&&yy<innerHeight&&gd.contains(document.elementFromPoint(xx,yy))&&pts.every(p=>Math.hypot(p[0]-x,p[1]-y)>20))return [xx,yy]}return null}""")
    assert empty
    page.touchscreen.tap(*empty)
    page.wait_for_function("JSON.parse(sessionStorage.getItem('imste-explorer-session-v1')).selectedId===''")
    assert page.locator(".map-path-overlay").count()==1

    page.screenshot(path="/tmp/imste-mobile-path-handles.png")
    page.close()
    print("Mobile Path: touch drawing, independent endpoints and midpoint, 44px targets.")



def check_agreement_colors(page, base, session):
    page.add_init_script("sessionStorage.setItem('imste-explorer-session-v1', " + json.dumps(session) + ")")
    page.goto(base)
    page.wait_for_function("document.querySelector('.global-plot .js-plotly-plot')?.data?.some(t=>t.x.length)")
    selector=page.get_by_role("combobox",name="Color by metadata")
    size_toggle=page.get_by_role("switch",name="Size by agreement",exact=True)
    from datetime import datetime, timezone, timedelta
    started = (datetime.now(timezone.utc) - timedelta(seconds=12)).isoformat()
    requests = []
    def delay_agreement(route):
        requests.append(route)
        route.fulfill(json={"status":"running", "progress":.25, "k":15, "metric":"euclidean", "started_at":started})
    page.route("**/agreement-colors*", delay_agreement)
    size_toggle.check()
    header = page.locator(".studio-progress")
    bar = header.get_by_role("progressbar", name="Agreement progress")
    page.wait_for_function("document.querySelector('.studio-progress [role=progressbar]')?.getAttribute('aria-valuenow')==='25'")
    assert bar.get_attribute("aria-valuenow")=="25"
    assert "Calculating neighborhood agreement" in header.inner_text()
    assert "Elapsed 0s" not in header.inner_text() and "ETA estimating" not in header.inner_text()
    assert not header.get_by_role("button",name="Pause",exact=True).count()
    before = header.locator(".studio-progress__times").inner_text()
    page.wait_for_timeout(1250)
    assert header.locator(".studio-progress__times").inner_text() != before
    assert requests
    page.unroute("**/agreement-colors*", delay_agreement)
    page.wait_for_function("""()=>{const t=document.querySelector('.global-plot .js-plotly-plot')?.data?.find(t=>t.meta!=='map-highlight');return Array.isArray(t?.marker?.size)&&Array.isArray(t?.text)&&new Set(t.marker.size).size>1&&typeof t.marker.color==='string'}""")
    assert not bar.count(), "Finished agreement must return the header to the normal map summary"
    assert page.get_by_role("slider",name="Size contrast",exact=True).is_visible()
    selector.select_option("@imste/agreement")
    page.wait_for_function("""()=>{const gd=document.querySelector('.global-plot .js-plotly-plot');return gd?.data?.some(t=>Array.isArray(t.marker?.color)&&t.marker.cmin===0&&t.marker.cmax===1)}""")
    assert page.evaluate("""()=>{const t=document.querySelector('.global-plot .js-plotly-plot').data.find(t=>t.marker?.cmax===1);const pairs=t.marker.color.map((v,i)=>[v,t.marker.size[i]]).sort((a,b)=>a[0]-b[0]);return pairs.at(-1)[1]>pairs[0][1]&&pairs.every((v,i)=>i===0||v[1]>=pairs[i-1][1])}""")
    contrast=page.get_by_role("slider",name="Size contrast",exact=True)
    contrast.fill("0")
    page.wait_for_function("""()=>new Set(document.querySelector('.global-plot .js-plotly-plot').data.find(t=>t.marker?.cmax===1).marker.size).size===1""")
    contrast.fill("1")
    page.wait_for_function("""()=>new Set(document.querySelector('.global-plot .js-plotly-plot').data.find(t=>t.marker?.cmax===1).marker.size).size>1""")
    size_toggle.uncheck()
    page.wait_for_function("""()=>typeof document.querySelector('.global-plot .js-plotly-plot').data.find(t=>t.marker?.cmax===1).marker.size==='number'""")
    values=page.evaluate("""()=>document.querySelector('.global-plot .js-plotly-plot').data.find(t=>t.marker?.cmax===1).marker.color""")
    assert len(values)>0 and all(0<=value<=1 for value in values)
    assert len(set(values))>1, "Nontrivial map must have different agreement fractions"
    assert page.locator(".agreement-color-legend").inner_text()=="Agreement · k=15\n0%\n100%"
    palette=page.get_by_role("combobox",name="Color palette",exact=True)
    assert palette.locator("option").all_inner_texts()==["Plasma","Viridis","Blues","Yellow–Green"]
    for name, color in [("viridis","#440154"),("blues","#08306b"),("ylgn","#004529"),("plasma","#0d0887")]:
        palette.select_option(name)
        page.wait_for_function("""color=>document.querySelector('.global-plot .js-plotly-plot').data.find(t=>t.marker?.cmax===1).marker.colorscale[0][1]===color""",arg=color)
    assert palette.input_value()=="plasma"
    initial=page.evaluate("""()=>{const t=document.querySelector('.global-plot .js-plotly-plot').data.find(t=>t.marker?.cmax===1);return Object.fromEntries(t.customdata.map((id,i)=>[id,t.marker.color[i]]))}""")
    box=page.locator(".global-plot").bounding_box()
    page.mouse.move(box["x"]+box["width"]*.45,box["y"]+box["height"]*.5)
    page.mouse.down();page.mouse.move(box["x"]+box["width"]*.55,box["y"]+box["height"]*.55,steps=8);page.mouse.up()
    page.wait_for_timeout(500)
    actual=page.evaluate("""()=>{const t=document.querySelector('.global-plot .js-plotly-plot').data.find(t=>t.marker?.cmax===1);return Object.fromEntries(t.customdata.map((id,i)=>[id,t.marker.color[i]]))}""")
    assert all(initial[id]==value for id,value in actual.items() if id in initial)
    page.locator(".global-panel").screenshot(path="/tmp/imste-agreement-colormap.png")
    selector.select_option("")
    page.wait_for_function("!document.querySelector('.global-plot .js-plotly-plot').data.some(t=>t.marker?.cmax===1)")
    selector.select_option("@imste/agreement")
    page.wait_for_function("document.querySelector('.global-plot .js-plotly-plot').data.some(t=>t.marker?.cmax===1)")
    print("Agreement colors: continuous 0–100 Plasma, fixed k=15, stable per-row colors across pan and mode changes.")


def check_label_agreement_colors(page, base, session):
    """Exercise the real color selector, Plotly markers, legend and shared cache."""
    page.add_init_script("sessionStorage.setItem('imste-explorer-session-v1', " + json.dumps(session) + ")")
    page.goto(base)
    selector = page.get_by_role("combobox", name="Color by metadata")
    selector.select_option("label")
    page.wait_for_function("""()=>document.querySelector('.global-plot .js-plotly-plot')?.data?.some(t=>t.name==='A'&&typeof t.marker?.color==='string')""")
    legend_a = page.locator(".class-legend-item").filter(has_text="A").first
    legend_a.click()
    page.wait_for_function("""()=>document.querySelector('.global-plot .js-plotly-plot')?.data?.some(t=>t.name==='B'&&t.visible===false)""")
    requests = []
    # Use the real server cache after a short simulated in-progress response.
    def pending(route):
        requests.append(route.request.url)
        route.fulfill(json={"status":"running","progress":.25,"k":15,"metric":"euclidean"})
    page.route("**/agreement-colors*", pending)
    selector.select_option("@imste/label-agreement:label")
    page.wait_for_function("document.querySelector('.agreement-color-legend')?.textContent.includes('25%')")
    assert page.evaluate("""()=>document.querySelector('.global-plot .js-plotly-plot').data.find(t=>t.name==='A').marker.color==='#526fdd'""")
    page.unroute("**/agreement-colors*", pending)
    page.wait_for_function("""()=>document.querySelector('.global-plot .js-plotly-plot')?.data?.some(t=>t.name==='A'&&Array.isArray(t.marker?.color))""")
    assert requests
    assert legend_a.get_attribute("aria-pressed") == "true"
    assert page.locator(".class-legend-item").filter(has_text="B").first.get_attribute("aria-pressed") == "false"
    assert page.evaluate("""()=>{const root=document.querySelector('.global-plot .js-plotly-plot');return root.data.filter(t=>t.name==='A'||t.name==='B').every(t=>{const base=t.name==='A'?'#526fdd':'#e87967';return t.customdata.every((id,i)=>{const score=[0,.5,1][Number(id)%3];const rgb=[1,3,5].map(j=>parseInt(base.slice(j,j+2),16));const min=Math.min(...rgb),max=Math.max(...rgb),chroma=max-min,l=(max+min)/2,s=chroma?chroma/(255-Math.abs(2*l-255)):0;const targetL=255-(255-l)*score,targetC=(255-Math.abs(2*targetL-255))*s*score;const expected=score===1?base:'#'+rgb.map(c=>Math.round(targetL-targetC/2+(chroma?(c-min)/chroma*targetC:0)).toString(16).padStart(2,'0')).join('');return t.marker.color[i]===expected})})}""")
    assert page.evaluate("""()=>document.querySelector('.global-plot .js-plotly-plot').data.find(t=>t.name==='B').visible===false""")
    size_toggle = page.get_by_role("switch", name="Size by agreement", exact=True)
    size_toggle.check()
    page.wait_for_function("""()=>document.querySelector('.global-plot .js-plotly-plot').data.find(t=>t.name==='A').marker.size instanceof Array""")
    assert page.evaluate("""()=>Array.isArray(document.querySelector('.global-plot .js-plotly-plot').data.find(t=>t.name==='A').marker.color)""")
    size_toggle.uncheck()
    page.wait_for_function("""()=>typeof document.querySelector('.global-plot .js-plotly-plot').data.find(t=>t.name==='A').marker.size==='number'""")
    selector.select_option("label")
    page.wait_for_function("""()=>typeof document.querySelector('.global-plot .js-plotly-plot').data.find(t=>t.name==='A').marker.color==='string'""")
    assert page.locator(".class-legend-item").filter(has_text="B").first.get_attribute("aria-pressed") == "false"
    selector.select_option("@imste/label-agreement:label")
    page.wait_for_function("""()=>Array.isArray(document.querySelector('.global-plot .js-plotly-plot').data.find(t=>t.name==='A').marker.color)""")
    assert page.locator(".global-panel").evaluate("(el)=>el.scrollWidth<=el.clientWidth+2")
    print("Label & agreement: exact desaturation/lightening endpoints, pending base hues, persistent class filters, independent sizing and mobile fit.")



def main():
    with tempfile.TemporaryDirectory(prefix="imste-pan-regression-") as workspace:
        env = {**os.environ, "IMSTE_WEBAPP_WORKSPACE": workspace}
        session = subprocess.check_output([BACKEND, "-c", SEED], cwd=ROOT, env=env, text=True).strip()
        color_session = subprocess.check_output([BACKEND,"-c",SEED.replace("np.save(fp, xy)","np.save(fp, xy[np.random.default_rng(5).permutation(len(xy))])")],cwd=ROOT,env=env,text=True).strip()
        label_seed = SEED.replace("'vector': p.tolist()", "'vector': p.tolist(), 'metadata': {'label': 'A' if i%2==0 else 'B'}").replace(
            'np.save(fp, xy)', 'np.save(fp, xy)\nnp.save(cp.parent / "agreement-k15-v1.npy", np.resize([0., .5, 1.], len(xy)))')
        label_session = subprocess.check_output([BACKEND, "-c", label_seed], cwd=ROOT, env=env, text=True).strip()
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
                    for width in (1440, 390):
                        page = browser.new_page(viewport={"width": width, "height": 900})
                        page.add_init_script("sessionStorage.setItem('imste-explorer-session-v1', " + json.dumps(session) + ")")
                        page.goto(base)
                        page.wait_for_function("document.querySelector('.neighborhood-grid')")
                        check_neighborhood_controls(page)
                        page.close()
                    for mode in ("Neighbors", "Outliers", "Agreement"):
                        page = browser.new_page(viewport={"width": 1440, "height": 900})
                        check(page, base, session, mode)
                        page.close()
                    page = browser.new_page(viewport={"width": 1440, "height": 900})
                    check_path(page, base, session)
                    page.close()
                    check_path_touch(browser, base, session)
                    page=browser.new_page(viewport={"width":1440,"height":900})
                    check_agreement_colors(page, base, color_session)
                    page.close()
                    for width in (1440, 390):
                        page = browser.new_page(viewport={"width":width,"height":900})
                        check_label_agreement_colors(page, base, label_session)
                        page.close()
                    browser.close()
            finally:
                server.terminate()


if __name__ == "__main__":
    main()
