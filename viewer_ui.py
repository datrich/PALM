"""Giao dien chung cho hai viewer viser: 8080 (diem cham, viewer.py) va 8090 (GWS / TWS, tws/viewer.py).

Thiet ke theo skill ui-ux-pro-max (Minimalism / Swiss, nen toi, mat do cao) va quy tac dataviz:
  - khung giao dien trung tinh, mau chi danh cho du lieu; chu luon mau trung tinh, mau nam o o mau ben canh;
  - moi nhom mau dinh danh da chay validate_palette.js tren nen toi #1a1b1e (tay trai / phai: CVD dE 22, dat;
    do / lam / ngoc cua 8090: dat, canh bao CVD 6.5 -> them ma hoa phu = hinh dang + nhan truc tiep);
  - ngon tay = dai nong theo thu tu tren ban tay (cai dam nhat -> ut nhat), long ban tay = lam, vat - vat = tim,
    dung chung cho tam Gaussian, point cloud, anh ego va ca hai viewer.
Chu giai noi o goc duoi trai canh 3D va doi theo cac lop dang bat; anh ego noi o goc tren trai.
"""
from __future__ import annotations

import html

import matplotlib
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# ------------------------------------------------------------ token giao dien
BRAND = (99, 102, 241)                                   # mau nhan cua panel (thanh truot, tab, nut)
INK, INK2 = "#e4e4e7", "#a1a1aa"                         # chu chinh / phu tren nen toi (>= 7:1, >= 4.5:1)
CARD_BG, CARD_LINE = "rgba(24,24,27,.86)", "rgba(255,255,255,.12)"
FONT = "font-family:Inter,system-ui,-apple-system,Segoe UI,Roboto,sans-serif"   # khong dung nhay: style='...'
NUM = "font-variant-numeric:tabular-nums"

# ------------------------------------------------------------ ngu nghia du lieu
WARM = matplotlib.colormaps["YlOrRd"]                                                          # ngon tay
COOL = LinearSegmentedColormap.from_list("cool", ["#b8f0ff", "#36b3e8", "#1f5fc4", "#0b2a6f"])  # long ban tay
OBJ_RAMP = matplotlib.colormaps["Purples"]                                                     # vat - vat
HEAT = matplotlib.colormaps["inferno"]                                                         # ban do nhiet mesh
FINGER_STEP = (1.0, 0.85, 0.7, 0.55, 0.4)                # bac dai nong: ngon cai, tro, giua, ap ut, ut
PALM_RGB = (57, 135, 229)
OBJOBJ_RGB = tuple(int(x * 255) for x in OBJ_RAMP(0.75)[:3])
HAND = {"left": (22, 163, 74), "right": (192, 38, 211)}         # xuong tay, quy dao, chu giai (da kiem CVD)
HAND_MESH = {"left": (120, 205, 150), "right": (214, 140, 226)}  # mesh tay ban trong suot: sac nhat cua cung mau
SIDE_VI = {"left": "trái", "right": "phải"}
PART_VI = {"thumb": "ngón cái", "index": "ngón trỏ", "middle": "ngón giữa", "ring": "ngón áp út", "pinky": "ngón út",
           "palm": "lòng bàn tay"}
AXIS_RGB = ((214, 39, 40), (44, 160, 44), (31, 119, 180))      # x / y / z (giong truc khung cua viser)


def finger_palette() -> np.ndarray:
    """(7, 3) uint8: 5 ngon (bac dai nong), long ban tay, vat - vat; chi so = truong finger cua Gaussian."""
    c = [tuple(int(x * 255) for x in WARM(s)[:3]) for s in FINGER_STEP] + [PALM_RGB, OBJOBJ_RGB]
    return np.array(c, np.uint8)


def hexc(c) -> str:
    """(r, g, b) 0..255 hoac mau matplotlib (0..1, co alpha) -> #rrggbb."""
    if len(c) >= 3 and all(isinstance(x, (int, np.integer)) for x in c[:3]):
        return "#%02x%02x%02x" % tuple(int(x) for x in c[:3])
    return matplotlib.colors.to_hex(c)


def apply_theme(sv) -> None:
    sv.gui.configure_theme(dark_mode=True, control_layout="floating", control_width="large", show_logo=False,
                           show_share_button=False, brand_color=BRAND)


# ------------------------------------------------------------ manh HTML
def esc(s) -> str:
    return html.escape(str(s), quote=False)


def sw(c, shape: str = "sq") -> str:
    """O mau cho chu giai. shape: sq (vung), dot (diem), dia (kim cuong), ring (vong rong), line (duong), mesh."""
    h = hexc(c)
    base = "display:inline-block;flex:none;vertical-align:middle;"
    if shape == "dot":
        return f"<span style='{base}width:10px;height:10px;border-radius:50%;background:{h}'></span>"
    if shape == "dia":
        return (f"<span style='{base}width:8px;height:8px;margin:0 1px;transform:rotate(45deg);border:2px solid {h}'>"
                "</span>")
    if shape == "ring":
        return f"<span style='{base}width:8px;height:8px;border-radius:50%;border:2px solid {h}'></span>"
    if shape == "line":
        return f"<span style='{base}width:16px;height:3px;border-radius:2px;background:{h}'></span>"
    if shape == "mesh":
        return f"<span style='{base}width:12px;height:10px;border-radius:3px;background:{h};opacity:.6'></span>"
    return f"<span style='{base}width:10px;height:10px;border-radius:2px;background:{h}'></span>"


def ramp(cmap, lo: float = 0.3, hi: float = 1.0, w: int = 64) -> str:
    stops = ",".join(hexc(cmap(lo + (hi - lo) * i / 5)) for i in range(6))
    return (f"<span style='display:inline-block;flex:none;vertical-align:middle;width:{w}px;height:8px;"
            f"border-radius:2px;background:linear-gradient(90deg,{stops})'></span>")


def steps(colors, shape: str = "dot") -> str:
    return "<span style='display:inline-flex;gap:2px'>" + "".join(sw(c, shape) for c in colors) + "</span>"


def item(mark: str, text: str) -> str:
    return (f"<div style='display:flex;align-items:center;gap:8px;min-height:18px'>{mark}"
            f"<span>{text}</span></div>")


def legend(sections: list[tuple[str, list[str]]]) -> str:
    """Chu giai noi goc duoi trai canh 3D: [(tieu de nhom, [item(...)])]; nhom rong bi bo."""
    body = "".join(
        f"<div style='margin-top:{8 if i else 0}px'><div style='font-size:10.5px;letter-spacing:.06em;"
        f"text-transform:uppercase;color:{INK2};margin-bottom:3px'>{esc(t)}</div>{''.join(rows)}</div>"
        for i, (t, rows) in enumerate(s for s in sections if s[1]))
    if not body:
        return ""
    return (f"<div style='position:fixed;left:12px;bottom:12px;z-index:10;pointer-events:none;max-width:300px;"
            f"padding:10px 12px;border-radius:8px;background:{CARD_BG};border:1px solid {CARD_LINE};"
            f"box-shadow:0 4px 16px rgba(0,0,0,.35);color:{INK};font-size:12px;line-height:1.4;{FONT}'>{body}</div>")


def card(rows: list[tuple[str, str]], title: str | None = None, sub: str | None = None) -> str:
    """The thong tin trong panel: tieu de (dam), dong phu, bang nhan / gia tri (so dong deu)."""
    head = ""
    if title:
        head += f"<div style='font-weight:600;font-size:13px;color:{INK};word-break:break-all'>{title}</div>"
    if sub:
        head += f"<div style='font-size:11.5px;color:{INK2};margin-top:1px'>{sub}</div>"
    tr = "".join(f"<tr><td style='color:{INK2};padding:2px 10px 2px 0;vertical-align:top;width:46%'>{k}</td>"
                 f"<td style='color:{INK};padding:2px 0;{NUM}'>{v}</td></tr>" for k, v in rows)
    tbl = f"<table style='border-collapse:collapse;margin-top:{6 if head else 0}px;width:100%'>{tr}</table>" if rows else ""
    return f"<div style='font-size:12px;line-height:1.45;{FONT};padding:4px 12px 6px'>{head}{tbl}</div>"


def note(text: str, kind: str = "info") -> str:
    """Dong ghi chu nho trong panel; kind: info (xam) / warn (vang) / ok (lam ngoc)."""
    bar = {"info": "#71717a", "warn": "#eda100", "ok": "#199e70"}[kind]
    return (f"<div style='font-size:11.5px;line-height:1.45;color:{INK2};border-left:3px solid {bar};"
            f"padding:2px 0 2px 8px;margin:4px 12px;{FONT}'>{text}</div>")


def chip(text: str, c=None) -> str:
    dot = f"<span style='width:7px;height:7px;border-radius:50%;background:{hexc(c)}'></span>" if c is not None else ""
    return (f"<span style='display:inline-flex;align-items:center;gap:5px;padding:1px 8px;border-radius:999px;"
            f"border:1px solid {CARD_LINE};font-size:11.5px;color:{INK};{NUM}'>{dot}{text}</span>")


def chips(items: list[str]) -> str:
    return f"<div style='display:flex;flex-wrap:wrap;gap:4px;padding:0 12px 6px;{FONT}'>{''.join(items)}</div>"


def ego_pane(b64: str, w: int, title: str, sub: str = "") -> str:
    s = f"<span style='color:{INK2}'> &middot; {sub}</span>" if sub else ""
    return (f"<figure style='margin:0;border-radius:8px;overflow:hidden;background:#000;border:1px solid {CARD_LINE};"
            f"box-shadow:0 4px 16px rgba(0,0,0,.4)'><img alt='{esc(title)}' src='data:image/jpeg;base64,{b64}' "
            f"style='display:block;width:{w}px'><figcaption style='{FONT};font-size:11.5px;color:{INK};"
            f"padding:3px 8px;background:{CARD_BG};white-space:nowrap;overflow:hidden;text-overflow:ellipsis;"
            f"max-width:{w - 16}px'><b style='font-weight:600'>{title}</b>{s}</figcaption></figure>")


def ego_overlay(panes: list[str]) -> str:
    """Khung ego noi goc tren trai (position:fixed thoat khoi panel; pointer-events:none de khong chan chuot)."""
    return ("<div style='position:fixed;top:12px;left:12px;z-index:10;pointer-events:none;display:flex;gap:8px'>"
            + "".join(panes) + "</div>")
