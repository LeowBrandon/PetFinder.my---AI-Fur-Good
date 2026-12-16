"""Render selected executed notebook outputs and runtime results to screenshots."""
import json, html, base64
from pathlib import Path
from playwright.sync_api import sync_playwright

root=Path("relay")
book=json.loads((root/"sponsor-desk.ipynb").read_text())
runtime=json.loads((root/"evidence/runtime.json").read_text())
def outputs(cell,index=None):
    items=book["cells"][cell]["outputs"]
    if index is not None:
        items=[items[index]]
    blocks=[]
    for o in items:
        data=o.get("data",{})
        if "image/png" in data:
            blocks.append('<img width="100%" src="data:image/png;base64,'+"".join(data["image/png"])+'">')
        elif "text/html" in data:
            blocks.append("".join(data["text/html"]))
        else:
            blocks.append("<pre>"+html.escape("".join(o.get("text",[])))+"</pre>")
    return "".join(blocks)
style=(root/"site/style.css").read_text().replace("url(dm.woff2)","url("+"data:font/woff2;base64,"+base64.b64encode((root/"site/dm.woff2").read_bytes()).decode()+")")
style+="""
body{padding:40px;background:#f6f4ff}section{margin-top:20px}h1{font-size:42px}
pre{font-size:16px;line-height:1.6;white-space:pre-wrap}h2{color:#563bc4;margin-bottom:10px}
small{text-align:left}table{border:none;font-size:16px}th,td{border:none;border-bottom:1px solid #e8e3f6}
tr:last-child td,tr:last-child th{color:inherit;background:white}
div.box{padding:28px;margin-top:20px}img{display:block}style{display:none}
"""
with sync_playwright() as pw:
    b=pw.chromium.launch(executable_path="/usr/bin/chromium",args=["--no-sandbox"])
    p=b.new_page(viewport={"width":1480,"height":650})
    def screenshot(file,title,parts,tag="SPONSOR DESK   /   EXECUTED NOTEBOOK OUTPUTS"):
        page='<meta charset="utf-8"><style>'+style+'</style><b>CARE RELAY &nbsp; / &nbsp; '+tag+'</b><h1>'+title+'</h1>'
        for header,content in parts:
            page+='<div class="box"><h2>'+header+'</h2>'+content+'</div>'
        preview=root/"run/preview.html"
        preview.write_text(page)
        p.set_content(page)
        p.evaluate("document.fonts.ready")
        p.screenshot(path=root/"evidence"/(file+".png"),full_page=True)
    screenshot("confidence","Confidence and error analysis",[
        ("Primary split · 2,684 profiles",outputs(11,0)),
        ("Calibration, overlap and coverage",outputs(17))])
    screenshot("sponsor","Choosing 100 grants under a fixed budget",[
        ("Historical simulation · RM 2,000 · at most two grants per rescuer",outputs(19)),
        ("Offline alternative · primary test",outputs(25,0)+outputs(25,1)+outputs(25,2)),
        ("Mean over five folds · offline alternative",outputs(25,4))])
    screenshot("performance","From Python to local inference",[
        ("Final browser model · training and export",outputs(9)+outputs(21)),
        ("JavaScript parity, allocation checks and batch timing",
         "<pre>"+html.escape(json.dumps(runtime,indent=2))+"</pre><p>30 batches after five warm-ups. Times per profile use batch averages and exclude loading, feature preparation and rendering.</p>")],
        "NOTEBOOK OUTPUTS   /   NODE TEST RESULTS")
    b.close()
