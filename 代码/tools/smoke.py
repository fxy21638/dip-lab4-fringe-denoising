import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.io_preprocess import read_bmp, list_bmps

BASE = r"D:\05-个人数据\知识库\100-课程\数字图像处理\实验四\高噪声激光干涉条纹图像\高噪声激光干涉条纹图像"
for folder in ("待处理图像", "理想去噪效果"):
    for f in list_bmps(os.path.join(BASE, folder)):
        a = read_bmp(os.path.join(BASE, folder, f))
        print(f"{folder}/{f:10s} shape={a.shape} mean={a.mean():7.2f} std={a.std():6.2f} "
              f"min={a.min():.0f} max={a.max():.0f}")
