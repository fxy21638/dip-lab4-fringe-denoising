import os, numpy as np
from PIL import Image
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")
for folder, n in (("待处理图像","01"),("待处理图像","5"),("待处理图像","9"),
                  ("待处理图像","12"),("理想去噪效果","00")):
    a = np.asarray(Image.open(os.path.join(BASE, folder, n + ".bmp")).convert("L"), np.float64)
    size=1024; H,W=a.shape; p=a[(H-size)//2:(H-size)//2+size,(W-size)//2:(W-size)//2+size]
    p=p-p.mean(); P=np.abs(np.fft.fft2(p))**2/(size*size)
    fy=np.fft.fftfreq(size); FX,FY=np.meshgrid(fy,fy); R=np.hypot(FX,FY)
    line=[]
    for lo,hi in [(0.15,0.20),(0.20,0.25),(0.25,0.30),(0.30,0.35),(0.35,0.40),(0.40,0.50)]:
        sel=(R>=lo)&(R<hi)
        line.append(np.sqrt(np.median(P[sel])))
    print(f"{n:4s} 各高频环的 σ: " + " ".join(f"{v:6.2f}" for v in line) + "   (cyc/px: .15-.20 .20-.25 .25-.30 .30-.35 .35-.40 .40-.50)")
