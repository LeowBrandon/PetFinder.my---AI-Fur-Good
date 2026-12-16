"""Build a silent, captioned video from tested app screens and executed outputs."""
from pathlib import Path
import subprocess,base64
from playwright.sync_api import sync_playwright

root=Path("relay")
slides=[
("gift","Care Relay","One gift can cover care for several pets while they wait for a home.","AI FUR GOOD   /   MALAYSIA"),
("intake","Meet Milo","A rescuer enters Milo’s story, age and care goal. The browser keeps this information in the current tab.","01   /   ADD A RESCUE"),
("estimate","Plan for the wait","The model estimates the chance a listing waits over 30 days. A long wait can mean more daily costs. Medical needs still require human review.","02   /   LOCAL PREDICTION"),
("gift","Split RM 60","In this example, a donor selects three pets. A simulated sponsor adds RM 60. The green bars show where the combined gift will go.","03   /   CHOOSE A GIFT"),
("review","Check every share","Each pet starts with equal weight. The model adds up to one extra weight per pet. Donors can choose equal shares or change the selection.","04   /   REVIEW"),
("receipt","Follow the money","Confirming reduces each care gap and the sponsor balance. A real pilot would settle through a payment partner to verified rescues. No money moves here.","05   /   SIMULATED RECEIPT"),
("confidence","Test on unseen rescuers","We trained on recorded outcomes. The browser model scores 0.691 AUC versus 0.622 for PawPulse on 2,684 held-out profiles. Overlap makes individual outcomes uncertain.","06   /   MODEL QUALITY"),
("sponsor","Fund 100 slots","In the notebook, RM 2,000 buys 100 simulated slots. With a two-slot cap per rescuer, the browser model reaches 88 historical long stays versus 49 on average by lottery.","07   /   SPONSOR DESK"),
("performance","Keep costs low","The model travels as 20.2 KiB compressed. All 2,684 JavaScript predictions match Python within tolerance. No paid inference service is needed.","08   /   EFFICIENCY"),
("lab","Run a pilot","At 3% conversion and RM 50 per donor, 1,000 users could yield RM 1,435 after fees and hosting. Test actual receipts against equal splitting before scaling.","09   /   MONTHLY SCENARIO")]
def url(p,mime):
    return "data:"+mime+";base64,"+base64.b64encode(p.read_bytes()).decode()
with sync_playwright() as pw:
    b=pw.chromium.launch(executable_path="/usr/bin/chromium",args=["--no-sandbox"])
    page=b.new_page(viewport={"width":1920,"height":1080})
    for i,(img,title,text,label) in enumerate(slides):
        page.set_content(f"""<meta charset="utf-8"><style>
        @font-face{{font-family:DM;src:url({url(root/'site/dm.woff2','font/woff2')})}}
        body{{background:#301e64;color:white;display:flex;align-items:center;gap:54px;margin:0;padding:0 72px;height:100vh;font-family:DM}}
        main{{width:525px}}h1{{font-size:78px;line-height:1.03;letter-spacing:-4px;margin:30px 0}}
        p{{font-size:36px;color:#f0eaff;line-height:1.35}}b{{font-size:23px;letter-spacing:2px;color:#ffdc75}}
        img{{max-width:1190px;max-height:910px;border-radius:22px;margin:auto;box-shadow:0 20px 80px #15063366}}
        footer{{position:absolute;bottom:50px;font-weight:700;font-size:26px}}
        </style><main><b>{label}</b><h1>{title}</h1><p>{text}</p></main>
        <img src="{url(root/'evidence'/(img+'.png'),'image/png')}"><footer>Care Relay &nbsp; / &nbsp; PetFinder.my</footer>""")
        page.evaluate("document.fonts.ready")
        page.screenshot(path=root/"run"/f"slide{i}.png")
    b.close()
(root/"submission/cover.png").write_bytes((root/"run/slide0.png").read_bytes())
subprocess.run(["ffmpeg","-v","error","-y","-framerate","1/9","-i",str(root/"run/slide%d.png"),
                "-vf","fps=24,format=yuv420p","-c:v","libx264","-threads","3","-preset","veryfast",
                "-crf","17","-movflags","+faststart",str(root/"submission/walkthrough.mp4")],check=True)
