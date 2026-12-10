"""Demo for rolling-scan pipeline: tracking + per-frame scanned tiles + blocks-per-frame strip.
usage: make_demo_roll.py <video> <run> <out.mp4> <title> <info1|info2|...>"""
import cv2, csv, sys, json, os, numpy as np
MAXF = int(os.environ.get('MAXF', '0')); OUTFPS = int(os.environ.get('OUTFPS', '10')); LEG = os.environ.get('LEGEND', '■ 扫描块（每帧约 12 块，10 帧扫完全图）')
from collections import deque
from PIL import Image, ImageDraw, ImageFont
vid, run, out, title, info = sys.argv[1:6]; info = [s for s in info.split('|') if s]
FT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'; FR_ = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
FB = ImageFont.truetype(FT, 32, index=2); F = ImageFont.truetype(FR_, 26, index=2); FS = ImageFont.truetype(FR_, 21, index=2)
R = {int(r['frame']): r for r in csv.DictReader(open(f'{run}/data/frames.csv', encoding='utf-8-sig'))}
S = {}
for l in open(f'{run}/data/scan.jsonl'):
    d = json.loads(l); S[d['f']] = d['t']
def box(r): return [float(r[k]) for k in ('x1', 'y1', 'x2', 'y2')] if r and r['detected'] == '1' else None
def st(r): return ('跟踪中', (120, 240, 120)) if r and r['detected'] == '1' else (('找回中', (255, 210, 120)) if r and r['state'] in ('YOLO_MISSING', 'YOLO_TENTATIVE') else ('搜索中', (255, 150, 150)))
cap = cv2.VideoCapture(vid); fps = cap.get(5); stride = max(1, round(fps/OUTFPS))
wr = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*'mp4v'), fps/stride, (1920, 1080)); i = -1; last_c = None; GRN = (0, 220, 0)
MW, MH = 1456, 819; s = MW / 3840
COL = {'s': (0, 140, 255), 'l': (0, 230, 255), 'r': (255, 220, 0)}
hist = deque(maxlen=15*OUTFPS); SX0, SY0, SW, SH = 8, 962, 1456, 104; TOP = 125
while True:
    if not cap.grab() or (MAXF and i > MAXF): break
    i += 1
    if i % stride: continue
    ok, fr = cap.retrieve(); r = R.get(i + 1); b = box(r); tiles = S.get(i + 1, [])
    can = np.full((1080, 1920, 3), 28, np.uint8); p = cv2.resize(fr, (MW, MH), interpolation=cv2.INTER_AREA)
    ov = p.copy()
    for x, y, sz, k in tiles:
        if k in ('s', 'l'): cv2.rectangle(ov, (int(x*s), int(y*s)), (int((x+sz)*s), int((y+sz)*s)), COL[k], -1)
    p = cv2.addWeighted(ov, 0.30, p, 0.70, 0)
    for x, y, sz, k in tiles: cv2.rectangle(p, (int(x*s), int(y*s)), (int((x+sz)*s), int((y+sz)*s)), COL[k], 2)
    if b:
        last_c = ((b[0]+b[2])/2, (b[1]+b[3])/2); c = (last_c[0]*s, last_c[1]*s); rr = max(14, (b[2]-b[0])*s/2+7, (b[3]-b[1])*s/2+7)
        cv2.rectangle(p, (int(c[0]-rr), int(c[1]-rr)), (int(c[0]+rr), int(c[1]+rr)), GRN, 2)
    can[70:70+MH, 8:8+MW] = p
    z = np.zeros((420, 420, 3), np.uint8)
    if last_c is not None:
        side = 210; pad = cv2.copyMakeBorder(fr, side, side, side, side, cv2.BORDER_CONSTANT); cx, cy = int(last_c[0])+side, int(last_c[1])+side
        z = cv2.resize(pad[cy-side//2:cy+side//2, cx-side//2:cx+side//2], (420, 420), interpolation=cv2.INTER_NEAREST); ox, oy = last_c[0]-side/2, last_c[1]-side/2
        if b: cv2.rectangle(z, (int((b[0]-ox)*2)-2, int((b[1]-oy)*2)-2), (int((b[2]-ox)*2)+2, int((b[3]-oy)*2)+2), GRN, 2)
    can[110:530, 1484:1904] = z; cv2.rectangle(can, (1483, 109), (1904, 530), (90, 90, 90), 1)
    # blocks-per-frame strip (last 15 s)
    n = len(tiles); ns = sum(1 for t in tiles if t[3] == 's'); nl = sum(1 for t in tiles if t[3] == 'l'); nr = n - ns - nl
    hist.append(n); cv2.rectangle(can, (SX0, SY0), (SX0+SW, SY0+SH), (45, 45, 45), -1)
    bw = SW / hist.maxlen
    for k, v in enumerate(hist):
        h = int(min(v, TOP) / TOP * SH); x0 = int(SX0 + k*bw)
        cv2.rectangle(can, (x0, SY0+SH-h), (int(x0+bw)-1, SY0+SH), (0, 170, 255) if v > 1 else (110, 110, 110), -1)
    y114 = SY0 + SH - int(114/TOP*SH)
    for x0 in range(SX0, SX0+SW, 16): cv2.line(can, (x0, y114), (x0+8, y114), (80, 80, 255), 1)
    im = Image.fromarray(cv2.cvtColor(can, cv2.COLOR_BGR2RGB)); d = ImageDraw.Draw(im)
    d.text((14, 14), title, font=FB, fill=(120, 240, 120)); t, col = st(r); d.text((1484, 548), '状态：' + t, font=F, fill=col)
    d.text((1484, 590), f'本帧推理：{n} 块', font=F, fill=(255, 190, 90))
    d.text((1484, 76), '目标附近放大（4K 原图）', font=FS, fill=(170, 170, 170))
    for k, line in enumerate(info): d.text((1484, 650 + k*38), line, font=F, fill=(200, 200, 200))
    d.text((14, 893), LEG, font=FS, fill=(255, 140, 0))
    d.text((470, 893), '■ 丢失后在预测位置附近查找', font=FS, fill=(255, 230, 0))
    d.text((790, 893), '□ 确认/跟踪检测块（1 块）', font=FS, fill=(0, 220, 255))
    d.text((1090, 893), '□ 跟踪结果', font=FS, fill=(0, 220, 0))
    d.text((SX0+4, 930), '下方柱状条：每帧推理块数（最近 15 s）', font=FS, fill=(255, 180, 90)); d.text((520, 930), '红虚线：原整图扫描时，扫描那一帧要推理 114 块', font=FS, fill=(255, 120, 120))
    d.text((1484, 1030), f'{i/fps:6.1f} s', font=FS, fill=(150, 150, 150))
    wr.write(cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR))
wr.release(); print('done', out)
