"""Optional actual-browser verification. pip install playwright; playwright install chromium.
Run from the package root: python tests/browser_smoke.py
"""
from pathlib import Path
import csv, io, math
from playwright.sync_api import sync_playwright, expect
ROOT=Path(__file__).resolve().parents[1]
with sync_playwright() as p:
    import os
    browser=p.chromium.launch(executable_path=os.environ.get("CHROMIUM_PATH"))
    page=browser.new_page(viewport={"width":1440,"height":1000},accept_downloads=True)
    errors=[]
    page.on("pageerror",lambda e: errors.append(str(e)))
    page.goto((ROOT/"dashboard"/"index.html").as_uri())
    expect(page.locator("#metricN")).to_have_text("15,153")
    expect(page.locator("#groupFilters input")).to_have_count(6)
    expect(page.locator("#metricActive")).to_have_text("3,884")
    for name in ["Free2Play","RageQuitters","Grinders","Battlepass Buyers","AFK Whales","Tryhards"]:
        assert name in page.locator("#groupFilters").inner_text()
    page.wait_for_timeout(200)
    canvas=page.locator("#plot")
    before=canvas.evaluate("(c)=>c.toDataURL()")
    b=canvas.bounding_box();page.mouse.move(b["x"]+b["width"]/2,b["y"]+b["height"]/2)
    page.mouse.down();page.mouse.move(b["x"]+b["width"]/2+80,b["y"]+b["height"]/2-45,steps=12);page.mouse.up()
    page.wait_for_timeout(150)
    assert before!=canvas.evaluate("(c)=>c.toDataURL()"),"Rotation did not change image"
    rotated=canvas.evaluate("(c)=>c.toDataURL()")
    page.locator("#zoomIn").click();page.wait_for_timeout(150)
    assert rotated!=canvas.evaluate("(c)=>c.toDataURL()"),"Zoom did not change image"
    page.locator("#resetCamera").click()
    for v,n in [("value",4),("behavior",4),("final",6)]:
        page.locator(f'[data-view="{v}"]').click()
        expect(page.locator("#groupFilters input")).to_have_count(n)
        expect(page.locator("#metricN")).to_have_text("15,153")
    page.locator("#noGroups").click();expect(page.locator("#metricN")).to_have_text("0")
    page.locator('[data-group="5"]').check()
    expect(page.locator("#metricN")).to_have_text("1,673")
    page.locator("#status").select_option("active")
    expect(page.locator("#metricN")).to_have_text("1,369")
    with page.expect_download() as dl: page.locator("#exportMembers").click()
    with dl.value.path().open(encoding="utf-8-sig",newline="") as f: members=list(csv.DictReader(f))
    assert len(members)==1369 and {r["final_cluster"] for r in members}=={"5"}
    assert {r["is_active"] for r in members}=={"true"}
    assert {r["final_segment"] for r in members}=={"AFK Whales"}
    assert "final_nickname" not in members[0]
    with page.expect_download() as dl: page.locator("#exportProfiles").click()
    with dl.value.path().open(encoding="utf-8-sig",newline="") as f: profiles=list(csv.DictReader(f))
    assert len(profiles)==6 and profiles[4]["visible_count"]=="1369" and profiles[4]["full_segment_count"]=="1673"
    assert profiles[4]["segment"]=="AFK Whales" and profiles[4]["leading_kpi"]=="Add-on uptake"
    assert profiles[4]["lagging_kpi"]=="Renewals and revenue kept after discounts"
    with page.expect_download() as dl: page.locator("#exportPNG").click()
    assert dl.value.path().read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    page.locator("#search").fill("CW000003")
    expect(page.locator("#metricN")).to_have_text("1")
    page.locator('#customerBody [data-member="CW000003"]').first.click()
    expect(page.locator("#detailDialog")).to_be_visible()
    expect(page.locator("#detailID")).to_have_text("CW000003")
    for s in ["AFK Whales","Paying but absent","Long tenure, low usage","Dormant: Yes","Leading KPI:","Lagging KPI:"]:
        assert s in page.locator("#detailContent").inner_text()
    page.locator("#closeDetail").click()
    page.locator("#resetCamera").click()
    page.wait_for_timeout(150)
    # Isolate a member, then use its exact plotted position to exercise point selection.
    row,fields,r=page.evaluate("()=>[ACDC_DATA.rows.find(r=>r[0]==='CW000003'),ACDC_DATA.fields,ACDC_DATA.views.final.range]")
    x,y,z=[row[fields.index("final_"+k)] for k in "xyz"]
    b=canvas.bounding_box();w,h=b["width"],b["height"];cy,sy=math.cos(-.58),math.sin(-.58);cp,sp=math.cos(.42),math.sin(.42)
    x1=cy*x+sy*z;z1=-sy*x+cy*z;y1=cp*y-sp*z1;scale=min(w,h)*.35/r
    canvas.click(position={"x":w*.50+x1*scale,"y":h*.49-y1*scale})
    expect(page.locator("#detailID")).to_have_text("CW000003")
    expect(page.locator("#detailDialog")).to_be_visible()
    page.locator("#closeDetail").click()
    page.locator("#resetAll").click()
    expect(page.locator("#metricN")).to_have_text("15,153")
    page.locator("#next").click();expect(page.locator("#pageLabel")).to_contain_text("Page 2")
    page.locator("#prev").click();expect(page.locator("#pageLabel")).to_contain_text("Page 1")
    page.evaluate("window.scrollTo(0,0)")
    page.screenshot(path=str(ROOT/"browser_preview.png"),full_page=True)
    page.set_viewport_size({"width":390,"height":844});page.wait_for_timeout(200)
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth+1"),"Mobile horizontal overflow"
    assert not errors,errors
    browser.close()
    print("PASS — real browser smoke test (all perspectives, filters, camera, point selection, CSV/PNG exports, pagination and mobile width)")
