# -*- coding: utf-8 -*-
"""Vẽ hình minh hoạ thứ tự waypoint ra file JPG."""

import math
import os
from PIL import Image, ImageDraw, ImageFont

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)                      # .../SmartCity
SRC = os.path.join(_ROOT, 'data', 'lane_following')
OUT = _HERE

N = 224
LD = 0.45
WHEELBASE = 0.175
LIMIT = math.pi / 4

BG = (13, 18, 20)
PANEL = (22, 29, 32)
INK = (232, 238, 239)
MUTED = (140, 158, 163)
LINE = (46, 58, 62)
TAPE = (255, 128, 56)
LANE = (66, 214, 138)
BAD = (240, 96, 96)
PATH = (255, 214, 0)

F = r'C:\Windows\Fonts'


def font(name, size):
    return ImageFont.truetype(os.path.join(F, name), size)


BOLD = lambda s: font('segoeuib.ttf', s)
REG = lambda s: font('segoeui.ttf', s)
MONO = lambda s: font('consola.ttf', s)
MONOB = lambda s: font('consolab.ttf', s)


def body(p):
    return (2.0 * p[0] / N - 1.0, 1.0 - p[1] / float(N))


def radius(p):
    x, y = body(p)
    return math.hypot(x, y)


def target_index(points):
    return min(range(len(points)), key=lambda i: abs(radius(points[i]) - LD))


def steering_of(p):
    x, y = body(p)
    alpha = math.atan2(x, max(0.01, y))
    return max(-1.0, min(1.0, math.atan2(2 * WHEELBASE * math.sin(alpha), LD) / LIMIT))


# ---------------------------------------------------------------------------

def dashed_ellipse(d, cx, cy, rx, ry, colour, width=2, dash=9, gap=7):
    """Nửa trên của elip - tầm ngắm L_d trong hệ thân xe méo theo hai trục."""
    steps = 360
    on, run = True, 0.0
    prev = None
    for i in range(steps + 1):
        t = math.pi + math.pi * i / steps
        pt = (cx + rx * math.cos(t), cy + ry * math.sin(t))
        if prev is not None:
            seg = math.dist(prev, pt)
            if on:
                d.line([prev, pt], fill=colour, width=width)
            run += seg
            if on and run >= dash:
                on, run = False, 0.0
            elif not on and run >= gap:
                on, run = True, 0.0
        prev = pt


def arrow(d, a, b, colour, size=11):
    ang = math.atan2(b[1] - a[1], b[0] - a[0])
    mx = a[0] + (b[0] - a[0]) * 0.55
    my = a[1] + (b[1] - a[1]) * 0.55
    tip = (mx + size * math.cos(ang), my + size * math.sin(ang))
    left = (mx + size * 0.55 * math.cos(ang + 2.5), my + size * 0.55 * math.sin(ang + 2.5))
    right = (mx + size * 0.55 * math.cos(ang - 2.5), my + size * 0.55 * math.sin(ang - 2.5))
    d.polygon([tip, left, right], fill=colour)


def panel(rel, points, scale=3, ring=True, colour=LANE, order=None, bad_ring=False):
    """Trả về ảnh đã vẽ waypoint, kích thước N*scale."""
    im = Image.open(os.path.join(SRC, rel)).convert('RGB')
    im = im.resize((N * scale, N * scale), Image.LANCZOS)
    layer = Image.new('RGBA', im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)

    if ring:
        dashed_ellipse(d, 0.5 * N * scale, N * scale,
                       LD * (N / 2.0) * scale, LD * N * scale,
                       TAPE + (215,), width=max(2, scale))

    pts = [(p[0] * scale, p[1] * scale) for p in points]
    for i in range(len(pts) - 1):
        d.line([pts[i], pts[i + 1]], fill=PATH + (235,), width=max(3, scale))
    for i in range(len(pts) - 1):
        arrow(d, pts[i], pts[i + 1], PATH + (255,), size=4 * scale)

    ti = target_index(points) if len(points) == 5 else -1
    r = 5 * scale // 2 + 3
    fnum = MONOB(int(4.6 * scale))
    labels = order or [str(i + 1) for i in range(len(points))]

    for i, (cx, cy) in enumerate(pts):
        if bad_ring:
            fill = BAD
        elif i == ti:
            fill = TAPE
        else:
            fill = colour
        if i == ti and not bad_ring:
            d.ellipse([cx - r - 8, cy - r - 8, cx + r + 8, cy + r + 8],
                      outline=TAPE + (255,), width=3)
        d.ellipse([cx - r - 3, cy - r - 3, cx + r + 3, cy + r + 3],
                  fill=(0, 0, 0, 170))
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill + (255,))
        tw = d.textlength(labels[i], font=fnum)
        d.text((cx - tw / 2, cy - 2.6 * scale), labels[i],
               font=fnum, fill=(8, 12, 13, 255))

    im = Image.alpha_composite(im.convert('RGBA'), layer).convert('RGB')
    return im


def header(d, x, y, w, title, sub):
    d.text((x, y), title, font=BOLD(30), fill=INK)
    d.text((x, y + 40), sub, font=REG(16), fill=MUTED)


def rule(d, x, y, w, colour=LINE):
    d.line([(x, y), (x + w, y)], fill=colour, width=1)


# ---------------------------------------------------------------------------
# Hình 1 - một ảnh, một nhãn, thứ tự gần -> xa
# ---------------------------------------------------------------------------

def figure_one():
    pts = [(112, 213), (113, 184), (114, 156), (116, 130), (118, 107)]
    img = panel('free/024b7712.jpg', pts, scale=3)

    M, PW = 30, 372
    W = M + img.width + 26 + PW + M
    H = 112 + img.height + 84
    canvas = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(canvas)

    header(d, M, 28, W, 'Thứ tự bấm waypoint',
           'free/024b7712.jpg  ·  lệnh STRAIGHT  ·  bấm từ đáy ảnh đi lên')
    rule(d, M, 96, W - 2 * M)
    canvas.paste(img, (M, 112))

    px = M + img.width + 26
    py = 112
    d.rectangle([px, py, px + PW, py + img.height], fill=PANEL)
    tx, ty = px + 20, py + 20

    d.text((tx, ty), 'TOẠ ĐỘ', font=BOLD(14), fill=MUTED)
    ty += 28
    cols = [0, 62, 122, 196, 262, 322]
    heads = ['#', 'px', 'py', 'x', 'y', 'r']
    for c, h in zip(cols, heads):
        d.text((tx + c, ty), h, font=MONO(12), fill=MUTED)
    ty += 20
    rule(d, tx, ty, PW - 40)
    ty += 8

    ti = target_index(pts)
    for i, p in enumerate(pts):
        bx, by = body(p)
        col = TAPE if i == ti else INK
        vals = [str(i + 1), str(p[0]), str(p[1]),
                '%+.3f' % bx, '%.3f' % by, '%.3f' % radius(p)]
        for c, v in zip(cols, vals):
            d.text((tx + c, ty), v, font=MONOB(13) if i == ti else MONO(13), fill=col)
        ty += 25

    ty += 14
    rule(d, tx, ty, PW - 40)
    ty += 18
    d.text((tx, ty), 'ĐIỂM 1 Ở ĐÂU', font=BOLD(14), fill=MUTED)
    ty += 26
    for ln in ['Sát đáy ảnh, ngay trước mũi xe.',
               'Đây là chỗ xe đang đứng, nên ở ngã ba',
               'điểm 1 của LEFT và RIGHT gần trùng nhau.']:
        d.text((tx, ty), ln, font=REG(15), fill=INK)
        ty += 23

    ty += 16
    d.text((tx, ty), 'ĐIỂM 5 Ở ĐÂU', font=BOLD(14), fill=MUTED)
    ty += 26
    for ln in ['Xa nhất mà bạn còn chắc chắn đường',
               'đi qua đó. Phải vượt qua vòng ngắm',
               'r = 0.45, không thì pure pursuit',
               'không có gì để ngắm.']:
        d.text((tx, ty), ln, font=REG(15), fill=INK)
        ty += 23

    ty += 18
    rule(d, tx, ty, PW - 40)
    ty += 18
    st = steering_of(pts[ti])
    d.text((tx, ty), 'NHÃN NÀY BẮT XE LÁI', font=BOLD(14), fill=MUTED)
    ty += 28
    d.text((tx, ty), 'steering  %+.3f' % st, font=MONOB(19), fill=LANE)
    ty += 30
    d.text((tx, ty), 'ngắm waypoint %d  (khoanh cam)' % (ti + 1),
           font=MONO(13), fill=MUTED)

    fy = 112 + img.height + 24
    legend(d, M, fy, [
        (LANE, 'waypoint bạn bấm'),
        (TAPE, 'điểm pure pursuit ngắm  ·  vòng ngắm r = 0.45'),
        (PATH, 'mũi tên = chiều gần → xa'),
    ])
    d.text((M, fy + 34),
           'Vòng ngắm là elip chứ không phải tròn: trục x có 112 px cho mỗi đơn vị, trục y có 224 px.',
           font=REG(15), fill=MUTED)

    path = os.path.join(OUT, 'waypoint_1_thutu.jpg')
    canvas.save(path, quality=93, subsampling=0)
    return path


def legend(d, x, y, items):
    for colour, text in items:
        d.ellipse([x, y + 3, x + 12, y + 15], fill=colour)
        d.text((x + 20, y), text, font=REG(15), fill=INK)
        x += 22 + d.textlength(text, font=REG(15)) + 26


# ---------------------------------------------------------------------------
# Hình 2 - một ảnh, ba nhãn
# ---------------------------------------------------------------------------

def figure_two():
    src = 'blocked/10f6ec96.jpg'
    sets = [
        ('LEFT', [(112, 214), (93, 206), (70, 197), (45, 187), (22, 179)],
         'rẽ trái qua vạch sang đường bên trái'),
        ('STRAIGHT', [(112, 214), (112, 187), (112, 160), (113, 134), (114, 112)],
         'đi thẳng, cắt qua vạch phía trước'),
        ('RIGHT', [(112, 216), (140, 213), (172, 208), (198, 199), (214, 186)],
         'vòng dưới vỉa đỏ, thoát sang đường bên phải'),
    ]

    S = 2
    imgs = [panel(src, p, scale=S) for _, p, _ in sets]
    M, GAP = 30, 20
    W = M * 2 + imgs[0].width * 3 + GAP * 2
    H = 118 + imgs[0].height + 118

    canvas = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(canvas)
    header(d, M, 28, W, 'Một tấm ảnh, ba nhãn',
           'blocked/10f6ec96.jpg  ·  cùng pixel, khác lệnh, khác quỹ đạo — đây là toàn bộ cơ chế điều kiện hoá')
    rule(d, M, 102, W - 2 * M)

    for i, (cmd, pts, note) in enumerate(sets):
        x = M + i * (imgs[i].width + GAP)
        canvas.paste(imgs[i], (x, 118))
        y = 118 + imgs[i].height + 16
        d.rectangle([x, y, x + imgs[i].width, y + 4], fill=TAPE)
        d.text((x, y + 16), cmd, font=BOLD(24), fill=INK)
        d.text((x, y + 48), note, font=REG(15), fill=MUTED)
        d.text((x, y + 72), '10f6ec96_%s.json' % cmd, font=MONO(13), fill=TAPE)

    path = os.path.join(OUT, 'waypoint_2_nganga.jpg')
    canvas.save(path, quality=93, subsampling=0)
    return path


# ---------------------------------------------------------------------------
# Hình 3 - đúng và hai kiểu sai
# ---------------------------------------------------------------------------

def figure_three():
    src = 'free/024b7712.jpg'
    good = [(112, 213), (113, 184), (114, 156), (116, 130), (118, 107)]
    crammed = [(105, 218), (118, 214), (100, 210), (121, 206), (108, 202)]

    S = 2
    p_good = panel(src, good, scale=S)
    p_rev = panel(src, list(reversed(good)), scale=S,
                  colour=BAD, bad_ring=True, ring=True)
    p_cram = panel(src, crammed, scale=S, colour=BAD, bad_ring=True, ring=True)

    items = [
        (p_good, 'ĐÚNG', LANE,
         ['Điểm 1 sát mũi xe, điểm 5 xa nhất.',
          'Điểm 5 vượt qua vòng ngắm 0.45.']),
        (p_rev, 'SAI — bấm ngược', BAD,
         ['Điểm 1 lại là điểm xa nhất.',
          'Mô hình học một quỹ đạo lộn đầu.']),
        (p_cram, 'SAI — dồn sát mũi xe', BAD,
         ['Điểm xa nhất mới tới r = 0.10.',
          'Xe lượn zíc-zắc quanh tim làn.']),
    ]

    M, GAP = 30, 20
    W = M * 2 + p_good.width * 3 + GAP * 2
    H = 118 + p_good.height + 124

    canvas = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(canvas)
    header(d, M, 28, W, 'Cùng một tấm ảnh, ba cách bấm',
           'cả ba đều ghi ra file JSON hợp lệ và train trót lọt — chỉ có cái đầu tiên chạy được trên sa bàn')
    rule(d, M, 102, W - 2 * M)

    for i, (im, title, colour, lines) in enumerate(items):
        x = M + i * (im.width + GAP)
        canvas.paste(im, (x, 118))
        y = 118 + im.height + 16
        d.rectangle([x, y, x + im.width, y + 4], fill=colour)
        d.text((x, y + 16), title, font=BOLD(23), fill=colour)
        yy = y + 50
        for ln in lines:
            d.text((x, yy), ln, font=REG(15), fill=MUTED)
            yy += 23

    path = os.path.join(OUT, 'waypoint_3_dung_sai.jpg')
    canvas.save(path, quality=93, subsampling=0)
    return path


if __name__ == '__main__':
    if not os.path.isdir(OUT):
        os.makedirs(OUT)
    for fn in (figure_one, figure_two, figure_three):
        p = fn()
        print('%8d  %s' % (os.path.getsize(p), p))
