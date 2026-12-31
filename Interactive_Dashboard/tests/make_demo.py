from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
import json,csv,textwrap,subprocess
ROOT=Path(__file__).resolve().parents[1]
FR=Path("demo_frames"); OUT=Path("video_frames");OUT.mkdir(exist_ok=True)
data=json.loads((ROOT/"dashboard/data.js").read_text().removeprefix("window.ACDC_DATA = ").rstrip(";\n"))
member=dict(zip(data["fields"],next(r for r in data["rows"] if r[0]=="CW000003")))
from matplotlib import get_data_path
import imageio_ffmpeg
fonts=Path(get_data_path())/"fonts"/"ttf"
FONT=str(fonts/"DejaVuSans.ttf")
BOLD=str(fonts/"DejaVuSans-Bold.ttf")
def font(size,bold=False): return ImageFont.truetype(BOLD if bold else FONT,size)
def text(d,xy,s,size=24,color="#153b30",bold=False): d.text(xy,s,fill=color,font=font(size,bold))
def wrap(d,s,w,size=20,bold=False):
    lines=[];line=""
    for token in s.split():
        trial=(line+" "+token).strip()
        if d.textlength(trial,font=font(size,bold))>w and line:lines.append(line);line=token
        else:line=trial
    if line:lines.append(line)
    return lines
def paragraph(d,x,y,s,w,size=20,color="#425f54",bold=False,lineheight=None):
    for line in wrap(d,s,w,size,bold):
        text(d,(x,y),line,size,color,bold);y+=lineheight or size+8
    return y
def base(step,title,subtitle):
    im=Image.new("RGB",(1280,720),"#f3f7f4");d=ImageDraw.Draw(im)
    d.rectangle((0,0,1280,74),fill="#123d32")
    text(d,(32,20),"ACDC",29,"white",True);text(d,(136,25),"CUSTOMER SEGMENTATION EXPLORER",17,"#c4e3d4",True)
    text(d,(1010,25),"NOVA IMS · GROUP 34",16,"#c4e3d4",True)
    text(d,(32,95),step.upper(),15,"#007c5a",True);text(d,(32,121),title,32,"#143c31",True)
    text(d,(32,169),subtitle,17,"#536e62")
    d.line((32,673,1248,673),fill="#d5e4d9",width=1)
    text(d,(32,689),"Group 34 · Customer Segmentation Explorer",14,"#607a6d")
    text(d,(1032,689),"OPTION 4 · DEMO",14,"#607a6d",True)
    return im,d
def plot_slide(filename,step,title,subtitle,stat,caption,bullets,output):
    im,d=base(step,title,subtitle)
    d.rounded_rectangle((32,208,920,650),radius=15,fill="white",outline="#d5e4d9")
    chart=Image.open(FR/(filename+".png")).convert("RGB")
    chart.thumbnail((864,425))
    im.paste(chart,(44+(864-chart.width)//2,218+(425-chart.height)//2))
    d.rounded_rectangle((938,208,1248,650),radius=15,fill="white",outline="#d5e4d9")
    text(d,(960,234),stat,38,"#007451",True)
    y=paragraph(d,960,290,caption,263,18,bold=True); y+=23
    for b in bullets:
        d.ellipse((960,y+8,968,y+16),fill="#278868")
        y=paragraph(d,979,y,b,240,17)+17
    im.save(OUT/output)
def slide_details():
    im,d=base("04 / CUSTOMER DETAILS","Inspect an individual membership","Search CW000003, then click the projected point or row.")
    d.rounded_rectangle((32,208,1248,650),radius=15,fill="white",outline="#d5e4d9")
    text(d,(58,232),"CW000003",30,"#123d32",True)
    text(d,(248,242),"Active at extraction",17,"#007451",True)
    names=[("FINAL · S5","AFK Whales"),("VALUE · B3","Paying but absent"),("BEHAVIOR · H0","Long tenure, low usage")]
    for j,(k,v) in enumerate(names):
        x=58+j*389
        d.rounded_rectangle((x,283,x+370,377),radius=9,fill="#edf5ef",outline="#d5e4d9")
        text(d,(x+13,296),k,15,"#007451",True)
        paragraph(d,x+13,323,v,343,19,bold=True)
    stats=[("Monthly value",f"€{member['monthly_value']:,.2f}"),("Utilization",f"{member['usage_rate']:.1%}"),("Tenure",f"{member['tenure_months']:.1f} months"),("Add-ons",str(member['n_add_ons'])),("Dormant","Yes")]
    for j,(k,v) in enumerate(stats):
        x=58+j*232;text(d,(x,403),k,16,"#607a6d");text(d,(x,433),v,24,"#153b30",True)
    d.rounded_rectangle((58,484,1222,625),radius=10,fill="#f3f8f5",outline="#d5e4d9")
    text(d,(75,501),"Full segment benchmarks · AFK Whales",19,bold=True)
    text(d,(75,538),"1,673 members · 1,369 active · median utilization 5% · median tenure 27.2 months",19)
    text(d,(75,576),"Ask about business address needs before offering relevant add-on discounts.",17)
    im.save(OUT/"details.png")
def slide_export():
    im,d=base("05 / EXPORT","Share a filtered set with stakeholders","The actual CSV download was captured and checked in the interaction harness.")
    d.rounded_rectangle((32,210,1248,650),radius=15,fill="white",outline="#d5e4d9")
    text(d,(56,232),"ACDC_final_members.csv",23,bold=True)
    text(d,(56,274),"1,369 active memberships · S5 only · all three official cluster labels included",19,"#007451",True)
    with (FR/"exported_members.csv").open(encoding="utf-8-sig") as f: samples=list(csv.DictReader(f))
    fields=[("member_id","Member ID",165),("final_cluster","Final ID",135),("value_kmeans_addons","Value ID",135),("behavioral_cluster","Behavior ID",155),("is_active","Active",140),("monthly_value","Observed monthly value",350)]
    x=56
    d.rectangle((56,320,1219,356),fill="#e8f1eb")
    for k,label,w in fields:text(d,(x+7,328),label,16,bold=True);x+=w
    for j,r in enumerate(samples[:5]):
        x=56;y=365+j*36
        for k,label,w in fields:
            value=r[k]
            if k=="monthly_value" and value:value=f"€{float(value):,.2f}"
            text(d,(x+7,y),value or "Missing",16);x+=w
        d.line((56,y+30,1219,y+30),fill="#edf2ef")
    text(d,(56,575),"Also available: full segment benchmark CSV + labeled current 3D view PNG.",19,"#007451",True)
    im.save(OUT/"export.png")
plot_slide("01_final","01 / FINAL SEGMENTATION","Six integrated customer segments","All retained IDs plotted in 3D PCA space; labels remain the notebook's final K-means assignments.","15,153","unique memberships",["6 final segments","86.8% of variance retained by 3D PCA","No re-clustering or display sampling"],"intro.png")
for j in range(1,25):
    plot_slide(f"rotate_{j:02d}","02 / 3D INTERACTION","Rotate the 3D scatter","Actual output of the dashboard canvas renderer as camera rotation changes.","6","final clusters",["Drag to rotate around the 3D axes","Point colors stay linked to cluster assignments","Equal scale across axes"],f"rotation_{j:02d}.png")
plot_slide("02_zoom","02 / 3D INTERACTION","Zoom into the projected groups","Zoom changes the view, never the assigned customers.","3D","PCA projection",["Use + / − or scroll","Inspect local overlap","Reset camera to restore the initial view"],"zoom.png")
plot_slide("03_value","03 / PERSPECTIVE FILTER","Value-based segmentation","Switch to the notebook's selected version B.","4","value groups",["15,153 IDs","Add-ons, log monthly value and log value per visit","Three actual fitted standardized axes"],"value.png")
plot_slide("04_behavior","03 / PERSPECTIVE FILTER","Behavioral segmentation","Switch to the selected behavioral K-means model.","4","behavior groups",["15,153 IDs","Usage rate, tenure and relative recency","Three actual fitted standardized axes"],"behavior.png")
plot_slide("05_afks","03 / PERSPECTIVE FILTER","Isolate AFK Whales","Final segment 5: paying, low-attendance members.","1,673","members in group 5",["Select only segment 5","Filter updates chart and member list","Full benchmark stays visible"],"afks.png")
plot_slide("06_active","03 / PERSPECTIVE FILTER","Filter active memberships","Combine the segment filter with membership status.","1,369","active AFK Whales",["Status is at extraction (1 Jan 2024)","1,189 of 1,349 active IDs with valid gaps were dormant","CSV export respects this selection"],"active.png")
slide_details();slide_export()
im,d=base("06 / VALIDATION","Consistent with the final notebook","All three views use the assignments from the final Group 34 notebook.")
for j,(big,small) in enumerate([("22","Notebook reproduction checks"),("15","Interaction harness checks"),("6 / 4 / 4","Final / value / behavior groups")]):
    x=32+j*411;d.rounded_rectangle((x,228,x+393,370),radius=14,fill="white",outline="#d5e4d9");text(d,(x+20,247),big,42,"#007451",True);paragraph(d,x+20,309,small,352,21,bold=True)
d.rounded_rectangle((32,397,1248,650),radius=14,fill="white",outline="#d5e4d9")
text(d,(52,423),"Using the results",23,bold=True)
for j,s in enumerate(["Use the final segments to select an audience, then check value and behavior separately.","Review membership status and contact permissions before outreach.","Compare each offer with a control group and track retention after costs."]):
    text(d,(54,471+j*49),"•  "+s,19)
im.save(OUT/"end.png")
# 71-second silent captioned demonstration; hold actual rendered states and animate the 24 rotation frames.
seq=[("intro.png",9)]+[(f"rotation_{j:02d}.png",.20) for j in range(1,25)]+[("zoom.png",6),("value.png",7),("behavior.png",7),("afks.png",7),("active.png",8),("details.png",10),("export.png",9),("end.png",7)]
lines=[]
for name,secs in seq:lines.extend([f"file '{(OUT/name).resolve()}'",f"duration {secs}"])
lines.append(f"file '{(OUT/seq[-1][0]).resolve()}'")
(OUT/"concat.txt").write_text("\n".join(lines)+"\n")
subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-hide_banner","-loglevel","error","-y","-f","concat","-safe","0","-i",str(OUT/"concat.txt"),"-vf","fps=15,format=yuv420p","-c:v","libx264","-preset","fast","-crf","23","-movflags","+faststart",str(ROOT/"ACDC_Option4_Demo.mp4")],check=True)
