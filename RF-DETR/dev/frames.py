"""Extrai quadros do vídeo: python dev/frames.py video out_prefix t1 t2 ... [--sheet cols --w W]"""
import sys, av, numpy as np, cv2
from pathlib import Path
video, out = sys.argv[1], sys.argv[2]
args = sys.argv[3:]
sheet = None; W = 1920
if "--sheet" in args:
    k = args.index("--sheet"); sheet = int(args[k+1]); del args[k:k+2]
if "--w" in args:
    k = args.index("--w"); W = int(args[k+1]); del args[k:k+2]
ts = [float(a) for a in args]
imgs = []
with av.open(video) as c:
    v = c.streams.video[0]
    for t in ts:
        c.seek(int(t / v.time_base), stream=v, backward=True)
        for f in c.decode(v):
            if f.time >= t - 0.01:
                im = f.to_ndarray(format="bgr24"); break
        h = int(im.shape[0] * W / im.shape[1])
        im = cv2.resize(im, (W, h))
        cv2.putText(im, f"{t:.1f}", (10, 40 * W // 1920 + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.2 * W / 1920 + 0.4, (0, 255, 255), 2)
        imgs.append(im)
if sheet:
    rows = [np.hstack(imgs[i:i+sheet] + [np.zeros_like(imgs[0])] * (sheet - len(imgs[i:i+sheet]))) for i in range(0, len(imgs), sheet)]
    cv2.imwrite(out + ".jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])
else:
    for t, im in zip(ts, imgs):
        cv2.imwrite(f"{out}_{t:07.1f}.jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 85])
