#!/usr/bin/env python3
"""
AI-Powered Air-Canvas & Interactive Presentation Controller
===========================================================

Hand-gesture annotation, laser pointer and slide controller built on
OpenCV + MediaPipe Hands + NumPy (+ PyAutoGUI for desktop control).

Install
-------
    pip install opencv-python mediapipe numpy pyautogui

    Works with both MediaPipe generations: the legacy ``mp.solutions`` API (if your
    install still has it) and the current Tasks API (mediapipe >= 0.10.30 / 1.x). The
    Tasks API needs the ``hand_landmarker.task`` model; it is downloaded automatically
    on first run and cached next to this script (or pass --model /path/to/file).

Run
---
    python air_canvas.py                  # default webcam
    python air_canvas.py --mouse --slides # also drive the OS cursor + slide keys
    python air_canvas.py                  # pops up a file picker (cancel = camera only)
    python air_canvas.py --doc slides.pdf # annotate a PDF: pen / highlight / underline, export PDF
    python air_canvas.py --help

Gestures (primary hand = Right by default, see --primary)
---------------------------------------------------------
    Index finger UP                  Laser pointer (glowing dot + trail). With mouse
                                     control on, the OS cursor follows your fingertip.
    Index + Middle UP                Air-draw on a persistent canvas.
      ...hold the fingertip still    Smart Shape Snapping: rough line / rectangle /
         for ~0.7 s                  triangle / circle / ellipse becomes a clean shape.
    Index + Middle + Ring UP         Eraser.
    Thumb + Index PINCH              Click: activates the HUD button under the fingertip
                                     (or left-click / drag the OS mouse if enabled).
    Both hands, index only           Dynamic zoom: spread / close your index fingertips.
    Open palm (4 fingers) held 2 s   Save a timestamped PNG of the annotated frame.
    Open palm swipe left / right     Previous / next slide (needs slides mode, key 'p').
                                     Page swipes, zoom and pinch-pan never draw: ink is blocked the
                                     instant the hand becomes an open palm / pinch, while it moves fast,
                                     and for ~0.7 s after any page turn or zoom.
    Hover a HUD button for 0.5 s     Pick colour / undo / clear / save from the top bar.

Keyboard
--------
    s save frame     t save transparent canvas   c clear      z undo     y redo
    + / -  brush     1-4 colour                  r reset zoom m mouse    p slides
    k skeleton       f fullscreen                h help       q / Esc quit
    n next camera (skips an iPhone Continuity Camera that grabbed index 0)
    d pen  l highlight  u underline  [ ] size  + - zoom  , . / arrows pages  o open  e export PDF  v preview
    / search the PDF  a add a typed note  w text-snap on/off  (Enter = save / next match, Esc = cancel)
"""

from __future__ import annotations

import argparse
import difflib
import math
import os
import re
import sys
import threading
import time
import urllib.parse
import urllib.request
import webbrowser
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, auto
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

try:  # PyMuPDF is only needed to open / export PDFs (pip install pymupdf)
    import pymupdf as fitz
except Exception:  # noqa: BLE001
    try:
        import fitz
    except Exception:  # noqa: BLE001
        fitz = None
if fitz is not None and not hasattr(fitz, "open"):   # the unrelated PyPI package called "fitz"
    fitz = None

try:  # PyAutoGUI needs a display; stay importable on headless boxes.
    import pyautogui

    pyautogui.FAILSAFE = True   # slam the real mouse into a screen corner to abort
    pyautogui.PAUSE = 0         # no built-in sleep between calls (we rate-limit ourselves)
except Exception:  # noqa: BLE001
    pyautogui = None

Point = Tuple[float, float]

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
FONT = cv2.FONT_HERSHEY_SIMPLEX
WINDOW = "AI Air-Canvas"
RED, GREEN, BLUE, YELLOW = (40, 40, 255), (60, 210, 60), (255, 110, 30), (0, 220, 255)  # BGR
ORANGE, PURPLE, WHITE, BLACK = (0, 140, 255), (200, 60, 170), (255, 255, 255), (25, 25, 25)
LASER_COLOR = (40, 40, 255)
PALETTE = [RED, ORANGE, YELLOW, GREEN, BLUE, PURPLE, WHITE, BLACK]      # keys 1-8 / top-bar swatches
HUD_COLORS = [RED, ORANGE, YELLOW, GREEN, BLUE, PURPLE, BLACK]           # toolbar swatches (keys 1-7)
ACCENT, PANEL, BTN, BTN_HOVER, TEXT = (235, 140, 30), (30, 30, 34), (62, 62, 68), (92, 92, 100), (236, 236, 236)
COLOR_NAMES = ["red", "orange", "yellow", "green", "blue", "purple", "white", "black"]
HL_ALPHA = 0.45              # highlighter strength (multiply blend, so text under it stays readable)
SHIFT = 4                    # fixed-point bits for sub-pixel drawing in OpenCV
SCALE = 1 << SHIFT

# MediaPipe hand skeleton (21 landmarks), hard-coded so it works with any MediaPipe version.
HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
                    (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
                    (18, 19), (19, 20), (0, 17)]
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")
DEFAULT_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")


def ensure_model(path: str) -> str:
    """Return a local path to the Tasks-API hand model, downloading it once if missing."""
    if os.path.isfile(path) and os.path.getsize(path) > 1_000_000:
        return path
    print(f"[air_canvas] Downloading hand model to {path} ...")
    tmp = path + ".part"
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, tmp)
        os.replace(tmp, path)
    except Exception as exc:  # noqa: BLE001
        if os.path.exists(tmp):
            os.remove(tmp)
        raise RuntimeError(
            "Could not download the MediaPipe hand model automatically.\n"
            f"  Download it manually from:\n    {MODEL_URL}\n"
            f"  and save it as:\n    {path}\n  (or pass --model /path/to/hand_landmarker.task)"
        ) from exc
    return path


def pick_file() -> str:
    """Native 'open file' dialog (tkinter ships with Python on Windows/macOS). '' if cancelled."""
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        path = filedialog.askopenfilename(
            title="Choose a PDF or image to annotate",
            filetypes=[("PDF or image", "*.pdf *.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff"),
                       ("PDF", "*.pdf"), ("All files", "*.*")])
        root.destroy()
        return path or ""
    except Exception as exc:  # noqa: BLE001
        print(f"[air_canvas] File dialog unavailable ({exc}); use --doc path/to/file.pdf")
        return ""


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    # camera / tracking
    camera_index: int = 0
    width: int = 1280
    height: int = 720
    max_hands: int = 2
    model_complexity: int = 1            # legacy solutions API only
    model_path: str = DEFAULT_MODEL      # Tasks API only (auto-downloaded if missing)
    detect_conf: float = 0.55            # lower = keeps a partly-visible hand (hand near the frame edge)
    track_conf: float = 0.50
    reach: float = 0.68                  # fraction of the camera view that maps to the WHOLE screen (keys 9 / 0)
    reach_top: float = 0.04              # where that window starts, from the top of the camera view
    draw_grace_s: float = 0.40           # a drawing stroke survives this long through gesture flicker / lost frames
    bridge_px: float = 120.0             # ...unless the finger has jumped further than this (a deliberate move)
    merge_window_s: float = 1.5          # a highlight / underline restarted on the same line this soon joins the old one
    primary_hand: str = "Right"          # hand that draws / points when two are visible
    # EMA smoothing (alpha adapts to hand speed: slow = heavy smoothing, fast = responsive)
    ema_min_alpha: float = 0.30
    ema_max_alpha: float = 0.85
    ema_speed_ref: float = 45.0          # px/frame at which alpha reaches its maximum
    # gesture classification
    finger_ratio: float = 1.10           # tip-to-wrist / pip-to-wrist ratio for "finger up"
    pinch_on: float = 0.30               # pinch distance (relative to hand size) to engage
    pinch_off: float = 0.42              # ...and to release (hysteresis)
    pinch_min_reach: float = 1.10        # index tip reach, so a closed fist is not a pinch
    gesture_stable_frames: int = 3       # frames a gesture must persist before it is accepted
    # HUD
    hud_height: int = 98
    dwell_s: float = 0.5
    # drawing
    brush_px: int = 3
    eraser_px: int = 40                  # eraser size on screen (constant while zooming)
    edge_frac: float = 0.07              # page-turn zones at the left / right screen edge
    edge_hold_s: float = 0.8
    min_brush: int = 1
    max_brush: int = 24
    min_point_dist: float = 2.0
    max_jump_frac: float = 0.30          # larger jumps (fraction of width) = tracking glitch
    # smart shape snapping
    snap_hold_s: float = 0.7
    still_radius: float = 7.0
    snap_min_points: int = 12
    snap_min_size: float = 60.0
    # zoom
    zoom_min: float = 1.0
    zoom_max: float = 8.0
    zoom_step: float = 1.25              # key / button zoom factor
    zoom_smooth: float = 0.35
    zoom_grace_s: float = 0.30
    # palm hold -> save
    palm_hold_s: float = 4.0             # open palm held this long saves a PNG
    palm_still_frac: float = 0.60        # allowed drift, relative to hand size
    save_cooldown_s: float = 3.0
    fist_hold_s: float = 3.0             # closed fist held this long clears the page
    dwell_long_s: float = 1.5            # hover time for the SAVE / CLEAR / PDF toolbar buttons
    highlight_px: int = 26               # highlighter thickness
    underline_px: int = 3                # underline thickness
    # swipe -> slides
    swipe_window_s: float = 0.45
    swipe_min_frac: float = 0.22
    swipe_cooldown_s: float = 1.0
    swipe_palm_frac: float = 0.5         # share of the swipe window the hand must really be an open palm
    # control separation (so navigating never draws, and drawing never navigates)
    draw_arm_s: float = 0.12             # DRAW / ERASE pose must be held this long before ink goes down
    ink_max_speed: float = 0.9           # no NEW stroke while the hand moves faster than this (screen widths / s)
    nav_lock_s: float = 0.7              # after a page turn / swipe / zoom: no new ink for this long
    zoom_arm_s: float = 0.25             # both index fingers must be up this long before zoom engages
    line_leave_mult: float = 2.2         # finger this many line-heights off a highlight = start a new bar
    # desktop control
    mouse_enabled: bool = False
    mouse_margin: float = 0.15           # unused border of the camera view
    slides_enabled: bool = False
    # misc
    show_skeleton: bool = True
    out_dir: str = "air_canvas_captures"
    list_cameras: bool = False           # diagnostic: probe cameras, save a snapshot of each, exit
    doc_path: str = ""                   # PDF / image / folder of images to annotate instead of the camera
    pip: bool = False                    # small camera preview while a document is shown (key v)
    camera_only: bool = False            # skip the startup file picker


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def dist(a: Sequence[float], b: Sequence[float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _sp(p: Sequence[float]) -> Tuple[int, int]:
    """Float point -> fixed-point int tuple for OpenCV's sub-pixel ``shift`` drawing."""
    return int(round(p[0] * SCALE)), int(round(p[1] * SCALE))


try:                                   # Pillow gives smooth, proper fonts (it ships with matplotlib/mediapipe)
    from PIL import Image, ImageDraw, ImageFont
except Exception:  # noqa: BLE001
    Image = ImageDraw = ImageFont = None

_FONTS: Dict[tuple, object] = {}
_SPRITES: Dict[tuple, tuple] = {}
_FONT_NAMES = {
    False: ["segoeui.ttf", "SegoeUI.ttf", "Helvetica.ttc", "Arial.ttf", "arial.ttf", "DejaVuSans.ttf",
            "LiberationSans-Regular.ttf"],
    True: ["segoeuib.ttf", "Helvetica.ttc", "Arial Bold.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf",
           "LiberationSans-Bold.ttf"],
}


def _get_font(px: int, bold: bool):
    key = (px, bold)
    f = _FONTS.get(key)
    if f is not None:
        return f
    cands = list(_FONT_NAMES[bold])
    try:
        import matplotlib
        cands.append(os.path.join(matplotlib.get_data_path(), "fonts", "ttf",
                                  "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"))
    except Exception:  # noqa: BLE001
        pass
    for name in cands:
        try:
            f = ImageFont.truetype(name, px)
            break
        except Exception:  # noqa: BLE001
            f = None
    if f is None:
        try:
            f = ImageFont.load_default(px)
        except Exception:  # noqa: BLE001
            f = ImageFont.load_default()
    _FONTS[key] = f
    return f


def _px(scale: float) -> int:
    """Map the old Hershey ``scale`` to a TrueType pixel size."""
    return int(np.clip(round(scale * 31), 8, 160))


def text_w(text: str, px: int, bold: bool = False) -> float:
    if Image is None:
        return float(cv2.getTextSize(text, FONT, px / 31.0, 2 if bold else 1)[0][0])
    return float(_get_font(px, bold).getlength(text))


def _sprite(text: str, px: int, bold: bool, outline: bool):
    key = (text, px, bold, outline)
    sp = _SPRITES.get(key)
    if sp is not None:
        return sp
    font = _get_font(px, bold)
    asc, desc = font.getmetrics()
    pad = 3 if outline else 1
    w, h = int(font.getlength(text)) + 2 * pad + 2, asc + desc + 2 * pad
    fm = Image.new("L", (w, h), 0)
    ImageDraw.Draw(fm).text((pad, pad + asc), text, font=font, fill=255, anchor="ls")
    om = None
    if outline:
        o = Image.new("L", (w, h), 0)
        ImageDraw.Draw(o).text((pad, pad + asc), text, font=font, fill=255, anchor="ls", stroke_width=2)
        om = np.asarray(o, dtype=np.float32) / 255.0 * 0.8
    try:
        cap = font.getbbox("H", anchor="ls")[1]
    except Exception:  # noqa: BLE001
        cap = -int(px * 0.72)
    sp = (np.asarray(fm, dtype=np.float32) / 255.0, om, asc, pad, cap)
    if len(_SPRITES) > 700:
        _SPRITES.clear()
    _SPRITES[key] = sp
    return sp


def _blit(img: np.ndarray, sp: tuple, x: int, y: int, color) -> None:
    fm, om, _asc, _pad, _cap = sp
    h, w = fm.shape
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(img.shape[1], x + w), min(img.shape[0], y + h)
    if x1 <= x0 or y1 <= y0:
        return
    sub = (slice(y0 - y, y1 - y), slice(x0 - x, x1 - x))
    roi = img[y0:y1, x0:x1].astype(np.float32)
    if om is not None:
        roi *= (1.0 - om[sub])[..., None]
    al = fm[sub][..., None]
    roi = roi * (1.0 - al) + np.array(color, np.float32) * al
    img[y0:y1, x0:x1] = roi.astype(np.uint8)


def put_text_px(img, text, org, px, color=(255, 255, 255), bold=False, outline=False):
    """Text with its baseline-left corner at ``org``; ``px`` is the font size in pixels."""
    if not text:
        return
    px = int(np.clip(px, 6, 160))
    if Image is None:
        cv2.putText(img, text, (int(org[0]), int(org[1])), FONT, px / 31.0, color, 2 if bold else 1, cv2.LINE_AA)
        return
    sp = _sprite(text, px, bold, outline)
    _blit(img, sp, int(org[0]) - sp[3], int(org[1]) - sp[3] - sp[2], color)


def put_text(img, text, org, scale=0.6, color=(255, 255, 255), thick=1, outline=True):
    """Text (smooth font, dark outline by default so it stays readable on any background)."""
    if Image is None:
        cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
        cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)
        return
    put_text_px(img, text, org, _px(scale), color, thick >= 2, outline)


def put_text_centered(img, text, center, scale=0.6, color=(255, 255, 255), thick=1, outline=True):
    if not text:
        return
    if Image is None:
        (tw, th), _ = cv2.getTextSize(text, FONT, scale, thick)
        put_text(img, text, (int(center[0] - tw / 2), int(center[1] + th / 2)), scale, color, thick)
        return
    px, bold = _px(scale), thick >= 2
    sp = _sprite(text, px, bold, outline)
    w = sp[0].shape[1]
    base = center[1] - sp[4] / 2.0                       # centre the capital letters on ``center``
    _blit(img, sp, int(center[0] - w / 2), int(base - sp[3] - sp[2]), color)


# --------------------------------------------------------------------------- #
# Sticky notes, text lines and search matches
# --------------------------------------------------------------------------- #
NOTE_PX, NOTE_W, NOTE_PAD = 15, 230, 9
_NOTE_LAYOUT: Dict[tuple, tuple] = {}


@dataclass
class Note:
    x: float                          # top-left, canvas (page) coordinates
    y: float
    text: str


@dataclass
class TextLine:
    x0: float
    y0: float
    x1: float
    y1: float
    words: List[Tuple[float, float, str]]      # (x0, x1, text) of each word, canvas coordinates

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def h(self) -> float:
        return self.y1 - self.y0


@dataclass
class Match:
    page: int
    rects: List[Tuple[float, float, float, float]]     # PDF points, one per line the match spans
    text: str


def note_layout(text: str, min_w: float = 0.0) -> Tuple[List[str], float, float]:
    """Word-wrap a note into (lines, width, height) in canvas units."""
    key = (text, min_w)
    hit = _NOTE_LAYOUT.get(key)
    if hit is not None:
        return hit
    max_w = NOTE_W - 2 * NOTE_PAD
    lines: List[str] = []
    cur = ""
    for word in text.split(" "):
        while text_w(word, NOTE_PX) > max_w and len(word) > 1:      # break a monster word
            k = len(word)
            while k > 1 and text_w(word[:k], NOTE_PX) > max_w:
                k -= 1
            if cur:
                lines.append(cur)
                cur = ""
            lines.append(word[:k])
            word = word[k:]
        t = f"{cur} {word}" if cur else word
        if cur and text_w(t, NOTE_PX) > max_w:
            lines.append(cur)
            cur = word
        else:
            cur = t
    lines.append(cur)
    w = max(max(text_w(l, NOTE_PX) for l in lines) + 2 * NOTE_PAD, min_w, 90.0)
    h = len(lines) * int(NOTE_PX * 1.4) + 2 * NOTE_PAD
    if len(_NOTE_LAYOUT) > 300:
        _NOTE_LAYOUT.clear()
    out = (lines, float(w), float(h))
    _NOTE_LAYOUT[key] = out
    return out


def note_rect(n: Note) -> Tuple[float, float, float, float]:
    _l, w, h = note_layout(n.text)
    return n.x, n.y, w, h


def draw_note(img: np.ndarray, n: Note, z: float, tx: float, ty: float,
              editing: bool = False, caret: bool = False) -> None:
    """A sticky-note card at canvas position (n.x, n.y) seen through zoom ``z`` / offset (tx, ty)."""
    lines, w, h = note_layout(n.text + ("_" if editing else ""), 170.0 if editing else 0.0)
    x0, y0 = int(round(n.x * z + tx)), int(round(n.y * z + ty))
    W, H = int(w * z), int(h * z)
    if x0 > img.shape[1] or y0 > img.shape[0] or x0 + W < 0 or y0 + H < 0:
        return
    r = max(4, int(8 * z))
    xa, ya = max(0, x0 - 2), max(0, y0 - 2)
    xb, yb = min(img.shape[1], x0 + W + 12), min(img.shape[0], y0 + H + 12)
    if xb > xa and yb > ya:                                           # soft drop shadow
        roi = img[ya:yb, xa:xb]
        ov = roi.copy()
        rrect(ov, x0 + 4 - xa, y0 + 6 - ya, x0 + W + 4 - xa, y0 + H + 6 - ya, r, (0, 0, 0))
        img[ya:yb, xa:xb] = cv2.addWeighted(ov, 0.28, roi, 0.72, 0)
    rrect(img, x0, y0, x0 + W, y0 + H, r, (150, 232, 255))
    rrect(img, x0, y0, x0 + W, y0 + H, r, ACCENT if editing else (60, 165, 225), 2 if editing else 1)
    px = NOTE_PX * z
    lh = int(NOTE_PX * 1.4) * z
    for i, line in enumerate(lines):
        if editing and caret and i == len(lines) - 1:
            line = line[:-1] + "|" if line.endswith("_") else line + "|"
        elif editing and line.endswith("_") and i == len(lines) - 1:
            line = line[:-1]
        base = y0 + (NOTE_PAD * z) + i * lh + px * 0.92
        put_text_px(img, line, (x0 + NOTE_PAD * z, base), px, (38, 38, 52), False, False)
    if editing:
        put_text_px(img, "Enter = save     Esc = cancel", (x0 + 2, y0 + H + 22 * min(z, 3)), 12 * min(z, 3),
                    (240, 240, 240), False, True)


def draw_glow(img: np.ndarray, center: Point, color, radius: float = 14.0) -> None:
    """Additive glowing dot with a hot white core (cheap: only touches a small ROI)."""
    h, w = img.shape[:2]
    cx, cy = int(center[0]), int(center[1])
    r = int(radius * 3.2)
    x1, y1, x2, y2 = max(cx - r, 0), max(cy - r, 0), min(cx + r + 1, w), min(cy + r + 1, h)
    if x2 <= x1 or y2 <= y1:
        return
    ys, xs = np.mgrid[y1:y2, x1:x2]
    d2 = (xs - cx) ** 2 + (ys - cy) ** 2
    glow = np.exp(-d2 / (2.0 * (radius * 0.8) ** 2)).astype(np.float32)
    roi = img[y1:y2, x1:x2].astype(np.float32)
    roi += glow[..., None] * np.array(color, np.float32) * 1.2
    roi[d2 <= (radius * 0.35) ** 2] = 255
    img[y1:y2, x1:x2] = np.clip(roi, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
# Camera (threaded to always deliver the freshest frame)
# --------------------------------------------------------------------------- #
def open_capture(index: int) -> "cv2.VideoCapture":
    """Open a camera. On macOS prefer the native AVFoundation backend (most reliable device list)."""
    if sys.platform == "darwin":
        cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture(index)


def list_cameras(cfg: Config, max_index: int = 6) -> None:
    """Diagnostic: try camera indices 0..N, save a snapshot of each so you can see which is which."""
    print("Probing cameras (a snapshot of each working one is saved so you can tell them apart)...")
    os.makedirs(cfg.out_dir, exist_ok=True)
    found = 0
    for i in range(max_index):
        cap = open_capture(i)
        frame = None
        if cap.isOpened():
            t0 = time.time()
            while frame is None and time.time() - t0 < 3.0:
                ok, f = cap.read()
                if ok and f is not None and f.size:
                    frame = f
                else:
                    time.sleep(0.05)
            for _ in range(10):                       # let auto-exposure settle before the snapshot
                ok, f = cap.read()
                if ok and f is not None and f.size:
                    frame = f
        cap.release()
        if frame is None:
            continue
        found += 1
        path = os.path.abspath(os.path.join(cfg.out_dir, f"camera_{i}.jpg"))
        cv2.imwrite(path, frame)
        print(f"  camera {i}: {frame.shape[1]}x{frame.shape[0]}  ->  {path}")
    if found:
        print("Open the snapshot(s), then run:  python air_canvas.py --camera N")
    else:
        print("No working camera found. Check camera permission for your terminal app and that "
              "no other app is using the camera.")


class ThreadedCamera:
    def __init__(self, cfg: Config, index: Optional[int] = None):
        self.cap = open_capture(cfg.camera_index if index is None else index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._frame: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        self._new = threading.Event()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self._lock:
                self._frame = frame
            self._new.set()

    def read(self, timeout: float = 1.0) -> Optional[np.ndarray]:
        if not self._new.wait(timeout):
            return None
        self._new.clear()
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def release(self) -> None:
        self._running = False
        self._thread.join(timeout=1.0)
        self.cap.release()


# --------------------------------------------------------------------------- #
# Hand tracking, EMA smoothing and gesture classification
# --------------------------------------------------------------------------- #
class Gesture(Enum):
    NONE = auto()
    POINTER = auto()   # index up
    DRAW = auto()      # index + middle up
    ERASE = auto()     # index + middle + ring up
    PINCH = auto()     # thumb + index touching
    PALM = auto()      # open palm
    FIST = auto()      # closed fist (hold = clear)


def reach_window(cfg: "Config") -> Tuple[float, float, float, float]:
    """The part of the camera view (x0, x1, y0, y1 as fractions) that is stretched over the whole screen.
    Your whole hand has to stay inside the camera frame to be tracked, so reaching the bottom of the
    screen must NOT need your fingertip at the bottom of the camera picture (the wrist would be out of view)."""
    f = float(np.clip(cfg.reach, 0.4, 1.0))
    x0 = (1.0 - f) / 2.0
    y0 = float(cfg.reach_top)
    y1 = y0 + f
    if y1 > 1.0:
        y0 = max(0.0, y0 - (y1 - 1.0))
        y1 = min(1.0, y0 + f)
    return x0, x0 + f, y0, y1


def map_to_screen(pts: np.ndarray, w: int, h: int, cfg: "Config") -> np.ndarray:
    x0, x1, y0, y1 = reach_window(cfg)
    out = pts.astype(np.float32).copy()
    out[:, 0] = (pts[:, 0] / w - x0) / (x1 - x0) * w
    out[:, 1] = (pts[:, 1] / h - y0) / (y1 - y0) * h
    return out


@dataclass
class Hand:
    key: str                       # "Left" / "Right"
    pts: np.ndarray                # (21, 2) smoothed pixel coordinates (float, sub-pixel)
    fingers: Tuple[bool, ...]      # thumb, index, middle, ring, pinky
    scale: float                   # wrist -> middle-MCP distance (hand size in px)
    pinch_ratio: float
    gesture: Gesture
    raw: Optional[np.ndarray] = None   # the same landmarks in camera-frame pixels (before the reach mapping)
    raw_gesture: Gesture = Gesture.NONE   # this frame's pose, NOT debounced (used to stop ink the instant a palm / pinch appears)

    @property
    def tip(self) -> Point:
        return float(self.pts[8, 0]), float(self.pts[8, 1])


class LandmarkSmoother:
    """Speed-adaptive exponential moving average over all 21 landmarks of each hand."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._state: Dict[str, Tuple[np.ndarray, float]] = {}

    def update(self, key: str, pts: np.ndarray, now: float) -> np.ndarray:
        prev = self._state.get(key)
        if prev is None or now - prev[1] > 0.5:
            smooth = pts.copy()                       # (re)acquired: no history to blend with
        else:
            last = prev[0]
            speed = float(np.linalg.norm(pts - last, axis=1).mean())
            t = min(1.0, speed / self.cfg.ema_speed_ref)
            alpha = self.cfg.ema_min_alpha + (self.cfg.ema_max_alpha - self.cfg.ema_min_alpha) * t
            smooth = last + alpha * (pts - last)      # float math = sub-pixel precision
        self._state[key] = (smooth, now)
        return smooth


class HandTracker:
    """MediaPipe wrapper (legacy Hands *or* Tasks HandLandmarker) returning smoothed ``Hand`` objects."""

    def __init__(self, cfg: Config):
        import mediapipe as mp  # lazy import keeps the rest of the module testable

        self.cfg = cfg
        self.connections = HAND_CONNECTIONS
        self._mp = mp
        self._legacy = None
        self._landmarker = None
        self._last_ts = 0
        if hasattr(mp, "solutions"):                      # older MediaPipe
            self._legacy = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=cfg.max_hands,
                model_complexity=cfg.model_complexity,
                min_detection_confidence=cfg.detect_conf,
                min_tracking_confidence=cfg.track_conf,
            )
        else:                                             # MediaPipe >= 0.10.30 / 1.x (Tasks API)
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            options = vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=ensure_model(cfg.model_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=cfg.max_hands,
                min_hand_detection_confidence=cfg.detect_conf,
                min_hand_presence_confidence=cfg.track_conf,
                min_tracking_confidence=cfg.track_conf,
            )
            self._landmarker = vision.HandLandmarker.create_from_options(options)
        self.smoother = LandmarkSmoother(cfg)
        self._pinching: Dict[str, bool] = {}
        self._cand: Dict[str, Tuple[Gesture, int]] = {}
        self._stable: Dict[str, Gesture] = {}

    # -- finger / gesture logic ------------------------------------------------
    def _fingers_up(self, p: np.ndarray) -> Tuple[bool, ...]:
        wrist, r = p[0], self.cfg.finger_ratio
        # Thumb: tip farther from the pinky base than the IP joint (works for either hand).
        thumb = dist(p[4], p[17]) > dist(p[3], p[17]) * 1.05
        # Other fingers: tip farther from the wrist than the PIP joint (rotation invariant).
        others = [dist(p[t], wrist) > dist(p[j], wrist) * r
                  for t, j in ((8, 6), (12, 10), (16, 14), (20, 18))]
        return (thumb, *others)

    @staticmethod
    def _classify(f: Tuple[bool, ...], pinching: bool) -> Gesture:
        _, idx, mid, ring, pinky = f
        if pinching:
            return Gesture.PINCH
        if idx and mid and ring and pinky:
            return Gesture.PALM
        if idx and mid and ring:
            return Gesture.ERASE
        if idx and mid and not ring and not pinky:
            return Gesture.DRAW
        if idx and not mid and not ring and not pinky:
            return Gesture.POINTER
        if not idx and not mid and not ring and not pinky:
            return Gesture.FIST
        return Gesture.NONE

    def _debounce(self, key: str, g: Gesture) -> Gesture:
        """A gesture is accepted only after N identical consecutive frames (kills flicker)."""
        cand, n = self._cand.get(key, (g, 0))
        n = n + 1 if g == cand else 1
        cand = g
        self._cand[key] = (cand, n)
        stable = self._stable.get(key, Gesture.NONE)
        if cand != stable and n >= self.cfg.gesture_stable_frames:
            stable = cand
            self._stable[key] = stable
        return stable

    # -- backend-specific detection ----------------------------------------------
    def _detect(self, bgr: np.ndarray, now: float) -> List[list]:
        """Returns [[label, (21,2) float32 pixel landmarks], ...] from whichever backend is active."""
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        raw: List[list] = []
        if self._legacy is not None:
            rgb.flags.writeable = False
            res = self._legacy.process(rgb)
            for lm, handed in zip(res.multi_hand_landmarks or [], res.multi_handedness or []):
                pts = np.array([(p.x * w, p.y * h) for p in lm.landmark], np.float32)
                raw.append([handed.classification[0].label, pts])
        else:
            mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            self._last_ts = max(int(now * 1000), self._last_ts + 1)   # timestamps must increase
            res = self._landmarker.detect_for_video(mp_img, self._last_ts)
            for lms, cats in zip(res.hand_landmarks, res.handedness):
                pts = np.array([(p.x * w, p.y * h) for p in lms], np.float32)
                raw.append([cats[0].category_name, pts])
        return raw                                            # frame is mirrored: labels are true

    def close(self) -> None:
        if self._legacy is not None:
            self._legacy.close()
        if self._landmarker is not None:
            self._landmarker.close()

    # -- main entry ------------------------------------------------------------
    def process(self, bgr: np.ndarray, now: float) -> List[Hand]:
        raw = self._detect(bgr, now)
        if not raw:
            self._pinching.clear()
            self._cand.clear()
            self._stable.clear()
            return []

        if len(raw) == 2 and raw[0][0] == raw[1][0]:            # MediaPipe gave both the same label
            raw.sort(key=lambda r: r[1][0, 0])
            raw[0][0], raw[1][0] = "Left", "Right"

        hands: List[Hand] = []
        fh, fw = bgr.shape[:2]
        for label, pts in raw:
            sm = self.smoother.update(label, pts, now)
            scale = max(1.0, dist(sm[0], sm[9]))
            fingers = self._fingers_up(sm)
            pinch_ratio = dist(sm[4], sm[8]) / scale
            reach_ok = dist(sm[8], sm[0]) / scale > self.cfg.pinch_min_reach
            was = self._pinching.get(label, False)
            pinching = reach_ok and pinch_ratio < (self.cfg.pinch_off if was else self.cfg.pinch_on)
            self._pinching[label] = pinching
            raw_g = self._classify(fingers, pinching)
            gesture = self._debounce(label, raw_g)
            scr = map_to_screen(sm, fw, fh, self.cfg)                       # fingertips live in screen space
            hands.append(Hand(label, scr, fingers, max(1.0, dist(scr[0], scr[9])), pinch_ratio, gesture, sm, raw_g))
        return hands


# --------------------------------------------------------------------------- #
# Vector canvas with undo / redo
# --------------------------------------------------------------------------- #
@dataclass
class Stroke:
    kind: str                                   # free | line | rect | triangle | circle | ellipse
    color: Tuple[int, int, int]
    thickness: int
    points: List[Point] = field(default_factory=list)
    erase: bool = False
    radius: float = 0.0                         # circle
    axes: Tuple[float, float] = (0.0, 0.0)      # ellipse semi-axes
    angle: float = 0.0                          # ellipse rotation (deg)
    hl: bool = False                            # highlighter stroke (translucent, drawn under pens)


class Canvas:
    """
    Strokes are stored as vectors so shapes can be snapped and undone. Pixels live in two
    premultiplied-alpha layers blended over the background: pens (``img`` + ``mask``) and,
    underneath them, highlighter (``himg`` + ``hmask``, multiply-blended so text stays readable).
    """

    def __init__(self, w: int, h: int):
        self.w, self.h = w, h
        self.img = np.zeros((h, w, 3), np.uint8)
        self.mask = np.zeros((h, w), np.uint8)
        self.himg = np.zeros((h, w, 3), np.uint8)
        self.hmask = np.zeros((h, w), np.uint8)
        self.strokes: List[Stroke] = []
        self._redo: List[Stroke] = []
        self._cleared_backup: Optional[List[Stroke]] = None
        self.version = 0                         # bumped on every change (cache key for zoomed renders)

    # -- rendering -------------------------------------------------------------
    def _layers(self, st: Stroke):
        """(array, colour) pairs a stroke paints into: pen layer, highlighter layer, or both (eraser)."""
        if st.erase:
            return [(self.img, (0, 0, 0)), (self.mask, 0), (self.himg, (0, 0, 0)), (self.hmask, 0)]
        if st.hl:
            return [(self.himg, st.color), (self.hmask, 255)]
        return [(self.img, st.color), (self.mask, 255)]

    def _paint(self, st: Stroke) -> None:
        for img, col in self._layers(st):
            th, k = st.thickness, st.kind
            if k == "free" and len(st.points) == 1:
                cv2.circle(img, _sp(st.points[0]), int(th * SCALE / 2), col, -1, cv2.LINE_AA, SHIFT)
            elif k in ("free", "line", "rect", "triangle"):
                arr = np.array([_sp(p) for p in st.points], np.int32).reshape(-1, 1, 2)
                cv2.polylines(img, [arr], k in ("rect", "triangle"), col, th, cv2.LINE_AA, SHIFT)
            elif k == "circle":
                cv2.circle(img, _sp(st.points[0]), int(st.radius * SCALE), col, th, cv2.LINE_AA, SHIFT)
            elif k == "ellipse":
                cv2.ellipse(img, _sp(st.points[0]), (int(st.axes[0] * SCALE), int(st.axes[1] * SCALE)),
                            st.angle, 0, 360, col, th, cv2.LINE_AA, SHIFT)

    def rebuild(self) -> None:
        self.version += 1
        for arr in (self.img, self.mask, self.himg, self.hmask):
            arr[:] = 0
        for st in self.strokes:
            self._paint(st)

    # -- stroke lifecycle ------------------------------------------------------
    def begin(self, color, thickness: int, erase: bool, pt: Point, hl: bool = False) -> Stroke:
        st = Stroke("free", color, thickness, [pt], erase, hl=hl)
        self.version += 1
        self.strokes.append(st)
        self._redo.clear()
        self._paint(st)
        return st

    def extend(self, st: Stroke, pt: Point) -> None:
        """Incrementally draw one new segment (no full redraw)."""
        prev = st.points[-1]
        self.version += 1
        st.points.append(pt)
        for img, col in self._layers(st):
            cv2.line(img, _sp(prev), _sp(pt), col, st.thickness, cv2.LINE_AA, SHIFT)

    def end(self, st: Stroke) -> None:
        if st.kind == "free" and len(st.points) < 2 and st in self.strokes:   # stray speck
            self.strokes.remove(st)
            self.rebuild()

    # -- history ---------------------------------------------------------------
    def undo(self) -> bool:
        if self.strokes:
            self._redo.append(self.strokes.pop())
        elif self._cleared_backup:
            self.strokes, self._cleared_backup = self._cleared_backup, None
        else:
            return False
        self.rebuild()
        return True

    def redo(self) -> bool:
        if not self._redo:
            return False
        self.strokes.append(self._redo.pop())
        self.rebuild()
        return True

    def clear(self) -> None:
        if self.strokes:
            self._cleared_backup = self.strokes
        self.strokes = []
        self._redo = []
        self.rebuild()

    # -- output ----------------------------------------------------------------
    def composite(self, frame: np.ndarray) -> np.ndarray:
        """Returns a NEW image: ``frame`` with the highlighter and pen layers blended on top."""
        if not self.strokes:
            return frame.copy()
        out = frame
        if self.hmask.any():                                    # highlighter: multiply blend
            a = (self.hmask.astype(np.float32) * (HL_ALPHA / 255.0))[..., None]
            col = self.himg.astype(np.float32) / np.maximum(self.hmask.astype(np.float32), 1.0)[..., None]
            out = np.clip(frame.astype(np.float32) * ((1.0 - a) + a * col), 0, 255).astype(np.uint8)
        inv = cv2.cvtColor(255 - self.mask, cv2.COLOR_GRAY2BGR)
        bg = cv2.multiply(out, inv, scale=1.0 / 255.0)          # premultiplied "over" blend
        return cv2.add(bg, self.img)

    def export_transparent(self) -> np.ndarray:
        """BGRA image of the drawing alone (highlighter under pens, normal alpha blending)."""
        a_p = self.mask.astype(np.float32) / 255.0
        a_h = self.hmask.astype(np.float32) * (HL_ALPHA / 255.0)
        prem = self.img.astype(np.float32) / 255.0 + (self.himg.astype(np.float32) / 255.0 * HL_ALPHA) * (1 - a_p)[..., None]
        a = a_p + a_h * (1 - a_p)
        col = np.clip(prem / np.maximum(a, 1e-3)[..., None] * 255.0, 0, 255).astype(np.uint8)
        return np.dstack([col, np.clip(a * 255.0, 0, 255).astype(np.uint8)])

    def transformed(self, w: int, h: int, z: float, tx: float, ty: float) -> "Canvas":
        """The same vector strokes re-rendered through a view transform (zoom ``z``, offset tx/ty), so
        zoomed annotations stay razor sharp instead of being a stretched bitmap."""
        big = Canvas(w, h)
        for st in self.strokes:
            big.strokes.append(Stroke(
                st.kind, st.color, max(1, int(round(st.thickness * z))),
                [(x * z + tx, y * z + ty) for x, y in st.points], st.erase,
                st.radius * z, (st.axes[0] * z, st.axes[1] * z), st.angle, st.hl))
        big.rebuild()
        return big

    @staticmethod
    def export_region(strokes: Sequence[Stroke], x0: float, y0: float, w: float, h: float,
                      scale: float) -> np.ndarray:
        """Re-render vector strokes into a transparent BGRA image covering the view rectangle
        (x0, y0, w, h) at ``scale``x resolution - used to export crisp annotations on a document page."""
        big = Canvas(max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        for st in strokes:
            big.strokes.append(Stroke(
                st.kind, st.color, max(1, int(round(st.thickness * scale))),
                [((x - x0) * scale, (y - y0) * scale) for x, y in st.points], st.erase,
                st.radius * scale, (st.axes[0] * scale, st.axes[1] * scale), st.angle, st.hl))
        big.rebuild()
        return big.export_transparent()


# --------------------------------------------------------------------------- #
# Smart shape snapping
# --------------------------------------------------------------------------- #
class ShapeSnapper:
    """Turns a rough freehand path into a clean line / rectangle / triangle / circle / ellipse."""

    def __init__(self, cfg: Config):
        self.cfg = cfg

    def snap(self, points: Sequence[Point]) -> Optional[Tuple[str, dict]]:
        pts = np.asarray(points, np.float32)
        if len(pts) < self.cfg.snap_min_points:
            return None
        path_len = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
        if path_len < self.cfg.snap_min_size:
            return None
        gap = float(np.linalg.norm(pts[0] - pts[-1]))
        if gap > 0.25 * path_len:                       # open path -> only a straight line fits
            return self._line(pts, gap)
        return self._closed(pts, path_len)

    # -- open paths ------------------------------------------------------------
    def _line(self, pts: np.ndarray, chord: float) -> Optional[Tuple[str, dict]]:
        if chord < self.cfg.snap_min_size:
            return None
        p0, p1 = pts[0].copy(), pts[-1].copy()
        d = p1 - p0
        normal = np.array([-d[1], d[0]], np.float32) / chord
        if float(np.abs((pts - p0) @ normal).max()) > 0.08 * chord:   # too wobbly to be a line
            return None
        tol = chord * math.sin(math.radians(7))         # snap to exact horizontal / vertical
        if abs(d[1]) < tol:
            p0[1] = p1[1] = (p0[1] + p1[1]) / 2
        elif abs(d[0]) < tol:
            p0[0] = p1[0] = (p0[0] + p1[0]) / 2
        return "line", {"points": [(float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1]))]}

    # -- closed paths ----------------------------------------------------------
    @staticmethod
    def _ellipse_fit(pts: np.ndarray):
        """Returns (center, (w, h), angle, mean normalised radial error) or None."""
        if len(pts) < 5:
            return None
        (cx, cy), (w, h), ang = cv2.fitEllipse(pts.reshape(-1, 1, 2))
        if w < 1 or h < 1:
            return None
        t = math.radians(ang)
        dx, dy = pts[:, 0] - cx, pts[:, 1] - cy
        xr = dx * math.cos(t) + dy * math.sin(t)
        yr = -dx * math.sin(t) + dy * math.cos(t)
        err = float(np.abs(np.sqrt((xr / (w / 2)) ** 2 + (yr / (h / 2)) ** 2) - 1).mean())
        return (cx, cy), (w, h), ang, err

    @staticmethod
    def _ellipse_result(ell) -> Tuple[str, dict]:
        (cx, cy), (w, h), ang, _ = ell
        if min(w, h) / max(w, h) > 0.88:                 # nearly round -> perfect circle
            return "circle", {"points": [(cx, cy)], "radius": (w + h) / 4}
        return "ellipse", {"points": [(cx, cy)], "axes": (w / 2, h / 2), "angle": ang}

    def _closed(self, pts: np.ndarray, path_len: float) -> Optional[Tuple[str, dict]]:
        cnt = pts.reshape(-1, 1, 2)
        peri = cv2.arcLength(cnt, True)
        area = cv2.contourArea(cnt)
        if area < 0.03 * peri * peri:                    # degenerate sliver / scribble
            return None
        ell = self._ellipse_fit(pts)
        if ell and ell[3] < 0.06:                        # very round: circle / ellipse first
            return self._ellipse_result(ell)

        approx = cv2.approxPolyDP(cnt, 0.045 * peri, True)
        nv = len(approx)
        rect = cv2.minAreaRect(cnt)
        rectangularity = area / max(rect[1][0] * rect[1][1], 1.0)
        if (nv == 4 and rectangularity > 0.75) or (nv in (5, 6) and rectangularity > 0.88):
            return self._rect(pts, rect)
        if nv == 3:
            return "triangle", {"points": [(float(x), float(y)) for x, y in approx.reshape(-1, 2)]}
        if ell and ell[3] < 0.14:                        # looser round-ish fit
            return self._ellipse_result(ell)
        return None

    @staticmethod
    def _rect(pts: np.ndarray, rect) -> Tuple[str, dict]:
        box = cv2.boxPoints(rect)
        e = box[1] - box[0]
        deg = math.degrees(math.atan2(e[1], e[0]))
        if abs(((deg + 45) % 90) - 45) < 8:              # close to axis-aligned -> straighten
            x0, y0 = pts.min(axis=0)
            x1, y1 = pts.max(axis=0)
            w, h = x1 - x0, y1 - y0
            if abs(w - h) / max(w, h) < 0.08:            # nearly square -> exact square
                s, cx, cy = (w + h) / 2, (x0 + x1) / 2, (y0 + y1) / 2
                x0, x1, y0, y1 = cx - s / 2, cx + s / 2, cy - s / 2, cy + s / 2
            corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        else:
            corners = [tuple(c) for c in box]
        return "rect", {"points": [(float(x), float(y)) for x, y in corners]}


# --------------------------------------------------------------------------- #
# Zoom (two-hand distance scaling)
# --------------------------------------------------------------------------- #
class ZoomController:
    """View transform  display = z * canvas + t.  Supports two-hand pinch zoom-and-pan, zoom about
    any point (wheel / keys / buttons) and dragging the view. The content never leaves the screen."""

    def __init__(self, cfg: Config, w: int, h: int):
        self.cfg, self.w, self.h = cfg, w, h
        self.level = 1.0
        self.target = 1.0
        self.tx = 0.0
        self.ty = 0.0
        self.anchor: Point = (w / 2, h / 2)
        self.active = False
        self._base_dist = 1.0
        self._base_level = 1.0
        self._c0: Point = (0.0, 0.0)
        self._lost_since: Optional[float] = None

    @property
    def identity(self) -> bool:
        return abs(self.level - 1.0) < 0.005 and abs(self.tx) < 0.5 and abs(self.ty) < 0.5

    @property
    def settling(self) -> bool:
        """True while the zoom is still animating (a cheap stretched render is fine then)."""
        return self.active or abs(self.target - self.level) > 0.01

    def _clamp(self) -> None:
        z = self.level
        self.tx = float(np.clip(self.tx, self.w * (1 - z), 0.0))
        self.ty = float(np.clip(self.ty, self.h * (1 - z), 0.0))

    def update(self, tips: Optional[Tuple[Point, Point]], now: float) -> None:
        if tips is not None:
            self._lost_since = None
            d = max(dist(*tips), 1.0)
            mid = ((tips[0][0] + tips[1][0]) / 2, (tips[0][1] + tips[1][1]) / 2)
            if not self.active:
                self.active = True
                self._base_dist, self._base_level = d, self.target
                self._c0 = self.to_canvas(mid)            # the content point we keep between the fingers
            self.target = float(np.clip(self._base_level * d / self._base_dist,
                                        self.cfg.zoom_min, self.cfg.zoom_max))
            self.anchor = mid
        elif self.active:
            if self._lost_since is None:
                self._lost_since = now
            elif now - self._lost_since > self.cfg.zoom_grace_s:
                self.active = False
        old = self.level
        self.level += self.cfg.zoom_smooth * (self.target - self.level)
        if abs(self.target - self.level) < 0.002:
            self.level = self.target
        if self.active and tips is not None:                # pinch: content follows the fingers (pan too)
            self.tx = self.anchor[0] - self.level * self._c0[0]
            self.ty = self.anchor[1] - self.level * self._c0[1]
        elif self.level != old:                             # wheel / keys: zoom about the anchor
            cx, cy = (self.anchor[0] - self.tx) / old, (self.anchor[1] - self.ty) / old
            self.tx = self.anchor[0] - self.level * cx
            self.ty = self.anchor[1] - self.level * cy
        self._clamp()

    def zoom_by(self, factor: float, anchor: Optional[Point] = None) -> None:
        if anchor is not None:
            self.anchor = anchor
        self.target = float(np.clip(self.target * factor, self.cfg.zoom_min, self.cfg.zoom_max))

    def focus(self, cx: float, cy: float) -> None:
        """Centre the view on a canvas point."""
        self.tx = self.w / 2 - self.level * cx
        self.ty = self.h / 2 - self.level * cy
        self._clamp()

    def pan(self, dx: float, dy: float) -> None:
        self.tx += dx
        self.ty += dy
        self._clamp()

    def reset(self) -> None:
        self.level = self.target = 1.0
        self.tx = self.ty = 0.0
        self.active = False
        self.anchor = (self.w / 2, self.h / 2)

    def matrix(self) -> np.ndarray:
        return np.array([[self.level, 0, self.tx], [0, self.level, self.ty]], np.float32)

    def apply(self, img: np.ndarray) -> np.ndarray:
        if self.identity:
            return img
        return cv2.warpAffine(img, self.matrix(), (img.shape[1], img.shape[0]),
                              flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def to_canvas(self, p: Point) -> Point:
        """Screen point -> canvas (page) coordinates."""
        return (p[0] - self.tx) / self.level, (p[1] - self.ty) / self.level

    def to_display(self, p: Point) -> Point:
        return p[0] * self.level + self.tx, p[1] * self.level + self.ty


# --------------------------------------------------------------------------- #
# Document viewer (PDF / images) used as the annotation background
# --------------------------------------------------------------------------- #
class DocView:
    """A multi-page document shown behind the annotations: a PDF (needs PyMuPDF), a single image,
    or a folder of images (one page each). The original file is never modified."""

    IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")
    OFFICE_EXT = (".ppt", ".pptx", ".doc", ".docx", ".key", ".pages", ".odp", ".odt")

    def __init__(self, path: str):
        self.path = os.path.abspath(os.path.expanduser(path))
        self.name = os.path.splitext(os.path.basename(self.path.rstrip(os.sep)))[0] or "document"
        self.pdf = None
        self.images: List[str] = []
        low = self.path.lower()
        if not os.path.exists(self.path):
            raise RuntimeError(f"File not found: {self.path}")
        if os.path.isdir(self.path):
            self.images = sorted(os.path.join(self.path, f) for f in os.listdir(self.path)
                                 if f.lower().endswith(self.IMG_EXT))
            if not self.images:
                raise RuntimeError(f"No images found in folder: {self.path}")
        elif low.endswith(".pdf"):
            if fitz is None:
                raise RuntimeError("Opening PDFs needs PyMuPDF:  pip install pymupdf")
            self.pdf = fitz.open(self.path)
            if self.pdf.page_count == 0:
                raise RuntimeError("That PDF has no pages.")
        elif low.endswith(self.IMG_EXT):
            self.images = [self.path]
        elif low.endswith(self.OFFICE_EXT):
            raise RuntimeError("Word / PowerPoint / Keynote files must be exported to PDF first "
                               "(File > Export as PDF), then open that PDF with --doc.")
        else:
            raise RuntimeError(f"Unsupported file type: {self.path}")
        self.rects: Dict[int, Tuple[int, int, int, int]] = {}   # page -> where it sits in the view
        self._cache: Dict[tuple, np.ndarray] = {}
        self._hi: Dict[tuple, np.ndarray] = {}                  # sharp zoomed renders
        self._imgs: Dict[str, np.ndarray] = {}                  # full-resolution source images
        self._words: Dict[int, list] = {}                       # PDF text layer, per page (PDF points)
        self._lines: Dict[tuple, List[TextLine]] = {}           # detected text lines (canvas coordinates)
        self._page_img: Dict[int, np.ndarray] = {}              # 1x page rasters (for line detection)
        self.view_area: Optional[Tuple[int, int, Tuple[int, int, int, int]]] = None

    @property
    def page_count(self) -> int:
        return self.pdf.page_count if self.pdf is not None else len(self.images)

    def _page_bgr(self, i: int, fit_w: int, fit_h: int) -> np.ndarray:
        """Render page ``i`` so it fits inside (fit_w x fit_h), keeping its aspect ratio."""
        if self.pdf is not None:
            page = self.pdf[i]
            r = page.rect
            s = min(fit_w / r.width, fit_h / r.height)
            pix = page.get_pixmap(matrix=fitz.Matrix(s, s), alpha=False)
            raw = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
            arr = cv2.cvtColor(np.ascontiguousarray(raw[:, :, :3]), cv2.COLOR_RGB2BGR)
        else:
            img = cv2.imread(self.images[i])
            if img is None:
                img = np.full((fit_h, fit_w, 3), 255, np.uint8)
            s = min(fit_w / img.shape[1], fit_h / img.shape[0])
            arr = cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))),
                             interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        h, w = arr.shape[:2]
        if w > fit_w or h > fit_h:                               # rounding safety
            arr = cv2.resize(arr, (min(w, fit_w), min(h, fit_h)), interpolation=cv2.INTER_AREA)
        return arr

    def render(self, i: int, vw: int, vh: int, area: Tuple[int, int, int, int]) -> np.ndarray:
        """Full-view background (vh x vw) with page ``i`` centred in ``area`` = (x, y, w, h).
        Remembers where the page sits (``self.rects``) so annotations can be exported later.
        The returned array is cached - treat it as read-only."""
        ax, ay, aw, ah = area
        self.view_area = (vw, vh, area)
        key = (i, vw, vh, ax, ay, aw, ah)
        if key not in self._cache:
            page = self._page_bgr(i, aw, ah)
            if len(self._page_img) >= 6:
                self._page_img.pop(next(iter(self._page_img)))
            self._page_img[i] = page
            ph, pw = page.shape[:2]
            x, y = ax + (aw - pw) // 2, ay + (ah - ph) // 2
            bg = np.full((vh, vw, 3), 38, np.uint8)
            bg[y:y + ph, x:x + pw] = page
            cv2.rectangle(bg, (x - 1, y - 1), (x + pw, y + ph), (110, 110, 110), 1)
            self.rects[i] = (x, y, pw, ph)
            if len(self._cache) >= 6:
                self._cache.pop(next(iter(self._cache)))
            self._cache[key] = bg
        return self._cache[key]

    BG = (38, 38, 38)

    # ------------------------------------------------------------ page geometry
    def rect_for(self, i: int) -> Tuple[int, int, int, int]:
        """Where page ``i`` sits in the view (exact once rendered, otherwise computed the same way)."""
        if i in self.rects:
            return self.rects[i]
        if self.view_area is None:
            return (0, 0, 1, 1)
        _vw, _vh, (ax, ay, aw, ah) = self.view_area
        if self.pdf is not None:
            r = self.pdf[i].rect
            pw0, ph0 = r.width, r.height
        else:
            img = cv2.imread(self.images[i])
            ph0, pw0 = (img.shape[:2] if img is not None else (ah, aw))
        sc = min(aw / pw0, ah / ph0)
        pw, ph = int(pw0 * sc), int(ph0 * sc)
        return (ax + (aw - pw) // 2, ay + (ah - ph) // 2, pw, ph)

    def pt_to_canvas(self, i: int, rc: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
        """A rectangle in PDF points -> canvas coordinates."""
        x, y, pw, ph = self.rect_for(i)
        r = self.pdf[i].rect
        sx, sy = pw / r.width, ph / r.height
        return (x + (rc[0] - r.x0) * sx, y + (rc[1] - r.y0) * sy, x + (rc[2] - r.x0) * sx, y + (rc[3] - r.y0) * sy)

    @property
    def searchable(self) -> bool:
        return self.pdf is not None

    # ------------------------------------------------------------ text lines (for snapping)
    def words_pts(self, i: int) -> list:
        w = self._words.get(i)
        if w is None:
            try:
                raw = self.pdf[i].get_text("words") if self.pdf is not None else []
            except Exception:  # noqa: BLE001
                raw = []
            w = [t for t in raw if str(t[4]).strip()]
            self._words[i] = w
        return w

    def lines(self, i: int) -> List[TextLine]:
        """Text lines of page ``i`` with word boundaries, in canvas coordinates. Uses the PDF's text
        layer when there is one, otherwise finds the lines from the page's pixels (scans, images)."""
        rect = self.rect_for(i)
        key = (i, rect)
        hit = self._lines.get(key)
        if hit is not None:
            return hit
        out: List[TextLine] = []
        ws = self.words_pts(i) if self.pdf is not None else []
        if ws:
            groups: Dict[tuple, list] = {}
            for w in ws:
                groups.setdefault((w[5], w[6]), []).append(w)
            for g in groups.values():
                g.sort(key=lambda t: t[0])
                x0, y0, x1, y1 = self.pt_to_canvas(i, (min(t[0] for t in g), min(t[1] for t in g),
                                                       max(t[2] for t in g), max(t[3] for t in g)))
                words = []
                for t in g:
                    a, _b, c, _d = self.pt_to_canvas(i, (t[0], t[1], t[2], t[3]))
                    words.append((a, c, str(t[4])))
                out.append(TextLine(x0, y0, x1, y1, words))
        else:
            out = self._raster_lines(i)
        if len(self._lines) >= 12:
            self._lines.pop(next(iter(self._lines)))
        self._lines[key] = out
        return out

    def _raster_lines(self, i: int) -> List[TextLine]:
        """Find text lines from pixels: ink blobs ~ words, grouped into lines by vertical overlap."""
        page = self._page_img.get(i)
        if page is None:
            return []
        x, y, _pw, _ph = self.rect_for(i)
        bw = cv2.threshold(cv2.cvtColor(page, cv2.COLOR_BGR2GRAY), 0, 255,
                           cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
        if bw.mean() > 127:                                    # ink must be the minority colour
            bw = 255 - bw
        ph_, pw_ = bw.shape
        words = cv2.dilate(bw, cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, pw_ // 170), 1)))
        n, _lab, stats, _c = cv2.connectedComponentsWithStats(words, connectivity=8)
        boxes = []
        for c in range(1, n):
            bx, by, bwid, bh = (int(v) for v in stats[c][:4])
            if bh < 6 or bh > ph_ * 0.18 or bwid < 3 or bwid > pw_ * 0.9:
                continue
            boxes.append([bx, by, bx + bwid, by + bh])
        if not boxes:
            return []
        med_h = float(np.percentile([b[3] - b[1] for b in boxes], 75))   # typical text height (ignores i-dots)
        boxes.sort(key=lambda b: (b[1], b[0]))
        bands: List[list] = []                                   # 1) cluster by vertical overlap -> row bands
        for b in boxes:
            for g in bands:
                ov = min(g[3], b[3]) - max(g[1], b[1])
                if ov >= 0.5 * min(g[3] - g[1], b[3] - b[1]):
                    g[0], g[1], g[2], g[3] = min(g[0], b[0]), min(g[1], b[1]), max(g[2], b[2]), max(g[3], b[3])
                    g[4].append(b)
                    break
            else:
                bands.append([b[0], b[1], b[2], b[3], [b]])
        lines = []
        for g in bands:                                          # 2) split a band at big horizontal gaps (columns)
            ws = sorted(g[4], key=lambda t: t[0])
            chunks: List[list] = [[ws[0]]]
            for t in ws[1:]:
                if t[0] - chunks[-1][-1][2] > 3 * med_h:
                    chunks.append([t])
                else:
                    chunks[-1].append(t)
            for ch in chunks:
                spans: List[List[float]] = []                    # 3) blobs -> words by gap size
                for t in ch:
                    if spans and t[0] - spans[-1][1] < 0.3 * med_h:
                        spans[-1][1] = max(spans[-1][1], t[2])
                    else:
                        spans.append([t[0], t[2]])
                y0, y1 = min(t[1] for t in ch), max(t[3] for t in ch)
                lines.append(TextLine(x + ch[0][0], y + y0, x + max(t[2] for t in ch), y + y1,
                                      [(x + a, x + b, "") for a, b in spans]))
        lines.sort(key=lambda l: (round(l.cy / 6), l.x0))
        return lines

    # ------------------------------------------------------------ search
    @staticmethod
    def _norm(t: str) -> str:
        return re.sub(r"[\W_]+", "", t.lower())

    @staticmethod
    def _score_exact(q: str, w: str) -> bool:
        return bool(w) and (q == w or (len(q) >= 3 and (w.startswith(q) or q in w)))

    @classmethod
    def _score_fuzzy(cls, q: str, w: str) -> bool:
        if cls._score_exact(q, w):
            return True
        if len(q) < 4 or not w or abs(len(q) - len(w)) > 3:
            return False
        return difflib.SequenceMatcher(None, q, w).ratio() >= 0.8

    @staticmethod
    def _merge_rects(ws: list) -> List[Tuple[float, float, float, float]]:
        groups: Dict[tuple, list] = {}
        for w in ws:
            groups.setdefault((w[5], w[6]), []).append(w)
        return [(min(t[0] for t in g), min(t[1] for t in g), max(t[2] for t in g), max(t[3] for t in g))
                for g in groups.values()]

    def search(self, query: str) -> Tuple[List[Match], str]:
        """Find ``query`` in the PDF text. Tries an exact phrase (prefix / partial words allowed), then a
        typo-tolerant phrase, then 'all the words on the same line in any order'.
        Returns (matches, mode) with mode in exact | similar | words | none."""
        toks = [self._norm(t) for t in re.findall(r"\w+", query)]
        toks = [t for t in toks if t]
        if not toks or self.pdf is None:
            return [], "none"
        n = len(toks)
        for mode, score in (("exact", self._score_exact), ("similar", self._score_fuzzy)):
            out: List[Match] = []
            for i in range(self.page_count):
                ws = self.words_pts(i)
                norm = [self._norm(w[4]) for w in ws]
                k = 0
                while k <= len(ws) - n:
                    if all(score(toks[j], norm[k + j]) for j in range(n)):
                        out.append(Match(i, self._merge_rects(ws[k:k + n]), " ".join(str(w[4]) for w in ws[k:k + n])))
                        k += n
                    else:
                        k += 1
            if out:
                return out, mode
        if n > 1:
            out = []
            for i in range(self.page_count):
                groups: Dict[tuple, list] = {}
                for w in self.words_pts(i):
                    groups.setdefault((w[5], w[6]), []).append(w)
                for g in groups.values():
                    norm = [self._norm(w[4]) for w in g]
                    if all(any(self._score_fuzzy(t, nw) for nw in norm) for t in toks):
                        hit = [w for w in g if any(self._score_fuzzy(t, self._norm(w[4])) for t in toks)]
                        out.append(Match(i, self._merge_rects(hit), " ".join(str(w[4]) for w in hit)))
            if out:
                return out, "words"
        return [], "none"

    def _pdf_notes(self, page, i: int, notes: List[Note]) -> None:
        """Draw sticky notes onto a PDF page as real (vector) text boxes."""
        if not notes:
            return
        x, y, w, h = self.rects[i]
        r = page.rect
        sx, sy = r.width / w, r.height / h
        for n in notes:
            _l, nw, nh = note_layout(n.text)
            box = fitz.Rect((n.x - x) * sx, (n.y - y) * sy, (n.x - x + nw) * sx, (n.y - y + nh) * sy)
            try:
                page.draw_rect(box, color=(0.88, 0.62, 0.1), fill=(1.0, 0.92, 0.6), width=0.8)
                inner = fitz.Rect(box.x0 + NOTE_PAD * sx, box.y0 + (NOTE_PAD - 3) * sy,
                                  box.x1 - (NOTE_PAD - 3) * sx, box.y1 - 2 * sy)
                fs = NOTE_PX * sy
                for _ in range(6):
                    if page.insert_textbox(inner, n.text, fontsize=fs, fontname="helv", color=(0.12, 0.12, 0.2)) >= 0:
                        break
                    fs *= 0.9
            except Exception:  # noqa: BLE001
                pass

    def render_view(self, i: int, vw: int, vh: int, area: Tuple[int, int, int, int],
                    z: float, tx: float, ty: float, sharp: bool = True) -> np.ndarray:
        """The page as seen through the view transform (zoom ``z``, offset tx/ty). When ``sharp`` the
        visible part is re-rasterised from the PDF vectors / full-resolution image at the zoomed size,
        so text stays crisp at any zoom; otherwise the cached 1x render is just stretched (fast, used
        while the zoom is animating)."""
        base = self.render(i, vw, vh, area)
        if abs(z - 1.0) < 0.005 and abs(tx) < 0.5 and abs(ty) < 0.5:
            return base
        if not sharp:
            return cv2.warpAffine(base, np.array([[z, 0, tx], [0, z, ty]], np.float32), (vw, vh),
                                  flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=self.BG)
        x, y, pw, ph = self.rects[i]
        X0, Y0, W, H = x * z + tx, y * z + ty, pw * z, ph * z      # page rectangle on screen
        out = np.full((vh, vw, 3), self.BG, np.uint8)
        ix0, iy0 = max(0, int(math.ceil(X0))), max(0, int(math.ceil(Y0)))
        ix1, iy1 = min(vw, int(math.floor(X0 + W))), min(vh, int(math.floor(Y0 + H)))
        if ix1 - ix0 < 2 or iy1 - iy0 < 2:
            return out                                              # page scrolled out of view
        if self.pdf is not None:
            page = self.pdf[i]
            r = page.rect
            S = W / r.width                                         # screen px per PDF point
            key = (i, ix0, iy0, ix1, iy1, round(S, 3))
            arr = self._hi.get(key)
            if arr is None:
                clip = fitz.Rect((ix0 - X0) / S, (iy0 - Y0) / S, (ix1 - X0) / S, (iy1 - Y0) / S)
                pix = page.get_pixmap(matrix=fitz.Matrix(S, S), clip=clip, alpha=False)
                raw = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
                arr = cv2.cvtColor(np.ascontiguousarray(raw[:, :, :3]), cv2.COLOR_RGB2BGR)
                if arr.shape[:2] != (iy1 - iy0, ix1 - ix0):         # off-by-a-pixel rounding
                    arr = cv2.resize(arr, (ix1 - ix0, iy1 - iy0), interpolation=cv2.INTER_LINEAR)
                if len(self._hi) >= 4:
                    self._hi.pop(next(iter(self._hi)))
                self._hi[key] = arr
            out[iy0:iy1, ix0:ix1] = arr
            return out
        src = self._imgs.get(self.images[i])
        if src is None:
            src = cv2.imread(self.images[i])
            if src is None:
                src = np.full((ph, pw, 3), 255, np.uint8)
            if len(self._imgs) >= 3:
                self._imgs.pop(next(iter(self._imgs)))
            self._imgs[self.images[i]] = src
        sx, sy = W / src.shape[1], H / src.shape[0]
        M = np.array([[sx, 0, X0], [0, sy, Y0]], np.float32)
        return cv2.warpAffine(src, M, (vw, vh), flags=cv2.INTER_CUBIC if sx >= 1 else cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=self.BG)

    def export_annotated(self, canvases: Dict[int, "Canvas"], out_dir: str,
                         notes: Optional[Dict[int, List[Note]]] = None) -> List[str]:
        """Write the annotated result (PDF in -> annotated PDF out, images in -> annotated PNGs out).
        Returns the written paths, or [] if nothing has been drawn yet."""
        notes = notes or {}
        pages = [i for i in range(self.page_count) if i in self.rects and
                 ((canvases.get(i) is not None and canvases[i].strokes) or notes.get(i))]
        if not pages:
            return []
        os.makedirs(out_dir, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if self.pdf is not None:
            doc = fitz.open(self.path)                           # fresh copy: the original stays untouched
            try:
                for i in pages:
                    x, y, w, h = self.rects[i]
                    page = doc[i]
                    strokes = canvases[i].strokes if canvases.get(i) is not None else []
                    if strokes:
                        rgba = Canvas.export_region(strokes, x, y, w, h, 3.0)
                        ok, png = cv2.imencode(".png", rgba)
                        if ok:
                            page.insert_image(page.rect, stream=png.tobytes(), overlay=True)
                    self._pdf_notes(page, i, notes.get(i, []))
                path = os.path.join(out_dir, f"{self.name}_annotated_{stamp}.pdf")
                doc.save(path)
            finally:
                doc.close()
            return [path]
        outs: List[str] = []
        for i in pages:
            img = cv2.imread(self.images[i])
            if img is None:
                continue
            x, y, w, h = self.rects[i]
            ih, iw = img.shape[:2]
            res = img
            strokes = canvases[i].strokes if canvases.get(i) is not None else []
            if strokes:
                rgba = Canvas.export_region(strokes, x, y, w, h, iw / w)
                if rgba.shape[:2] != (ih, iw):
                    rgba = cv2.resize(rgba, (iw, ih), interpolation=cv2.INTER_LINEAR)
                a = rgba[:, :, 3:4].astype(np.float32) / 255.0
                res = (img.astype(np.float32) * (1 - a) + rgba[:, :, :3].astype(np.float32) * a).astype(np.uint8)
            for nt in notes.get(i, []):
                draw_note(res, nt, iw / w, -x * iw / w, -y * ih / h)
            path = os.path.join(out_dir, f"{self.name}_p{i + 1}_annotated_{stamp}.png")
            cv2.imwrite(path, res)
            outs.append(path)
        return outs


# --------------------------------------------------------------------------- #
# HUD (floating colour / action buttons with dwell activation)
# --------------------------------------------------------------------------- #
def rrect(img, x1, y1, x2, y2, r, color, thick=-1):
    """Anti-aliased rounded rectangle (filled when thick < 0)."""
    r = int(max(1, min(r, (x2 - x1) // 2, (y2 - y1) // 2)))
    if thick < 0:
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
        for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)):
            cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)
        return
    for a, b in (((x1 + r, y1), (x2 - r, y1)), ((x1 + r, y2), (x2 - r, y2)),
                 ((x1, y1 + r), (x1, y2 - r)), ((x2, y1 + r), (x2, y2 - r))):
        cv2.line(img, a, b, color, thick, cv2.LINE_AA)
    for (cx, cy), a0 in (((x1 + r, y1 + r), 180), ((x2 - r, y1 + r), 270),
                         ((x2 - r, y2 - r), 0), ((x1 + r, y2 - r), 90)):
        cv2.ellipse(img, (cx, cy), (r, r), 0, a0, a0 + 90, color, thick, cv2.LINE_AA)


@dataclass
class Button:
    name: str
    label: str
    rect: Tuple[int, int, int, int]
    color: Optional[Tuple[int, int, int]] = None
    kind: str = "button"            # button | color | slider | label
    repeat: bool = False            # keeps firing while you hover (size / zoom steps)


class HUD:
    """Two-row toolbar. Row 1: tools | colours | size | zoom | page. Row 2: search, note, snap, file
    actions. Select with a dwell (hover 0.5 s) or a pinch; the size slider follows a pinch."""

    def __init__(self, cfg: Config, width: int):
        self.cfg, self.width = cfg, width
        self.slider: Optional[Button] = None
        self.bar_visible = False
        self.bar_mode = "search"
        self.bar_rect = (0, 0, 0, 0)
        self.bar_buttons: List[Button] = []
        self.buttons = self._layout(width)
        self.hover: Optional[str] = None
        self._hover_since = 0.0
        self._last_fire = 0.0
        self._fired = False
        self._anim: Dict[str, float] = {}

    # ------------------------------------------------------------------ layout
    def _row(self, groups, y1: int, y2: int, width: int, out: List[Button]) -> None:
        margin, inner, outer = 10, 4, 14
        fixed = 2 * margin + outer * (len(groups) - 1) + sum(inner * (len(g) - 1) for g in groups)
        total = sum(it[2] for g in groups for it in g)
        f = min(1.0, (width - fixed) / total)
        x = margin
        for group in groups:
            for name, label, w, kind, rep, col in group:
                bw = int(w * f)
                btn = Button(name, label, (x, y1, x + bw, y2), col, kind, rep)
                out.append(btn)
                if kind == "slider":
                    self.slider = btn
                x += bw + inner
            x += outer - inner

    def _layout(self, width: int) -> List[Button]:
        row1 = [
            [("pen", "PEN", 58, "button", False, None), ("highlight", "HILITE", 58, "button", False, None),
             ("underline", "LINE", 58, "button", False, None)],
            [(f"color:{i}", "", 30, "color", False, c) for i, c in enumerate(HUD_COLORS)],
            [("size-", "", 34, "button", True, None), ("slider", "", 100, "slider", False, None),
             ("size+", "", 34, "button", True, None)],
            [("zoom-", "", 34, "button", True, None), ("zoom0", "", 52, "button", False, None),
             ("zoom+", "", 34, "button", True, None)],
            [("prev", "", 34, "button", False, None), ("pagelbl", "", 56, "label", False, None),
             ("next", "", 34, "button", False, None)],
        ]
        row2 = [
            [("search", "SEARCH", 78, "button", False, None), ("google", "GOOGLE", 72, "button", False, None),
             ("note", "NOTE", 60, "button", False, None), ("snap", "SNAP", 60, "button", False, None)],
            [("open", "OPEN", 62, "button", False, None), ("undo", "UNDO", 62, "button", False, None),
             ("redo", "REDO", 62, "button", False, None), ("clear", "CLEAR", 62, "button", False, None)],
            [("save", "SAVE", 62, "button", False, None), ("export", "PDF", 62, "button", False, None),
             ("help", "?", 40, "button", False, None)],
        ]
        out: List[Button] = []
        self._row(row1, 6, 50, width, out)
        self._row(row2, 56, 92, width, out)
        return out

    def set_bar(self, visible: bool, mode: str = "search") -> None:
        """Show / hide the typing bar (document search, or a Google query). It lives in the free
        space at the right of toolbar row 2."""
        self.bar_visible = visible
        self.bar_mode = mode
        if not visible:
            self.bar_buttons = []
            return
        row2_end = max(b.rect[2] for b in self.buttons if b.rect[1] >= 56)
        bx = row2_end + 16
        bw = self.width - 10 - bx
        if bw >= 360:
            by, bh = 56, 36
        else:                                                   # narrow window: float under the toolbar
            bw = min(780, self.width - 40)
            bx, by, bh = (self.width - bw) // 2, self.cfg.hud_height + 10, 40
        self.bar_rect = (bx, by, bx + bw, by + bh)
        x2, y1, y2 = bx + bw - 6, by + 4, by + bh - 4
        specs = ((("s_close", "", 30), ("s_go", "GO", 42)) if mode == "google" else
                 (("s_close", "", 30), ("s_web", "WEB", 44), ("s_all", "ALL", 42), ("s_next", "", 30), ("s_prev", "", 30)))
        btns = []
        for name, label, w in specs:
            btns.append(Button(name, label, (x2 - w, y1, x2, y2)))
            x2 -= w + 4
        self.bar_buttons = btns[::-1]

    def over(self, pt: Point) -> bool:
        """True when the point is on the toolbar or the search bar (so it never draws through them)."""
        if pt[1] < self.cfg.hud_height:
            return True
        if self.bar_visible:
            x1, y1, x2, y2 = self.bar_rect
            return x1 <= pt[0] <= x2 and y1 <= pt[1] <= y2
        return False

    def hit(self, pt: Point) -> Optional[Button]:
        for b in (self.buttons + self.bar_buttons if self.bar_visible else self.buttons):
            if b.kind == "label":
                continue
            x1, y1, x2, y2 = b.rect
            if x1 <= pt[0] <= x2 and y1 <= pt[1] <= y2:
                return b
        return None

    def slider_value(self, x: float, lo: int, hi: int) -> int:
        x1, _, x2, _ = self.slider.rect
        t = float(np.clip((x - (x1 + 10)) / max(1, (x2 - x1) - 20), 0, 1))
        return int(round(lo + t * (hi - lo)))

    def update(self, pt: Optional[Point], now: float) -> Optional[Button]:
        """Feed the fingertip. Returns a button once its dwell completes (and again every 0.35 s
        for repeat buttons while the finger stays on it)."""
        b = self.hit(pt) if pt is not None else None
        if b is None:
            self.hover = None
            return None
        if self.hover != b.name:
            self.hover, self._hover_since, self._fired = b.name, now, False
            return None
        if now - self._hover_since < self._need(b.name):
            return None
        if not self._fired or (b.repeat and now - self._last_fire >= 0.35):
            self._fired = True
            self._last_fire = now
            return b
        return None

    LONG_HOVER = {"clear", "save", "export"}

    def _need(self, name: str) -> float:
        """Hover time a button needs: destructive / file actions take longer than ordinary buttons."""
        return self.cfg.dwell_long_s if name in self.LONG_HOVER else self.cfg.dwell_s

    def mark_fired(self, name: str) -> None:
        if self.hover == name:
            self._fired = True
            self._last_fire = time.perf_counter()

    # ------------------------------------------------------------------ drawing
    def _icon(self, img, b: Button, active: bool) -> None:
        x1, y1, x2, y2 = b.rect
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        fg = (255, 255, 255) if active else TEXT
        n = b.name
        if n in ("pen", "highlight", "underline"):
            cy -= 6
        if n == "pen":
            cv2.line(img, (cx - 8, cy + 3), (cx + 8, cy - 9), fg, 3, cv2.LINE_AA)
            cv2.line(img, (cx - 8, cy + 3), (cx - 11, cy + 7), fg, 2, cv2.LINE_AA)
        elif n == "highlight":
            rrect(img, cx - 12, cy - 9, cx + 12, cy + 1, 3, (0, 215, 255))
            cv2.line(img, (cx - 12, cy + 4), (cx + 12, cy + 4), fg, 1, cv2.LINE_AA)
        elif n == "underline":
            put_text_centered(img, "A", (cx, cy - 2), 0.6, fg, 2, outline=False)
            cv2.line(img, (cx - 10, cy + 6), (cx + 10, cy + 6), fg, 2, cv2.LINE_AA)
        elif n in ("size-", "zoom-"):
            cv2.line(img, (cx - 8, cy), (cx + 8, cy), fg, 3, cv2.LINE_AA)
        elif n in ("size+", "zoom+"):
            cv2.line(img, (cx - 8, cy), (cx + 8, cy), fg, 3, cv2.LINE_AA)
            cv2.line(img, (cx, cy - 8), (cx, cy + 8), fg, 3, cv2.LINE_AA)
        elif n in ("prev", "s_prev"):
            cv2.fillPoly(img, [np.array([(cx + 5, cy - 9), (cx + 5, cy + 9), (cx - 8, cy)], np.int32)], fg, cv2.LINE_AA)
        elif n in ("next", "s_next"):
            cv2.fillPoly(img, [np.array([(cx - 5, cy - 9), (cx - 5, cy + 9), (cx + 8, cy)], np.int32)], fg, cv2.LINE_AA)
        elif n == "s_close":
            cv2.line(img, (cx - 7, cy - 7), (cx + 7, cy + 7), fg, 2, cv2.LINE_AA)
            cv2.line(img, (cx - 7, cy + 7), (cx + 7, cy - 7), fg, 2, cv2.LINE_AA)
        if n in ("pen", "highlight", "underline"):
            put_text_centered(img, b.label, (cx, y2 - 8), 0.33, fg, 1, outline=False)

    def _draw_button(self, img, b: Button, now: float, st: dict) -> None:
        x1, y1, x2, y2 = b.rect
        hover = self.hover == b.name
        a = self._anim.get(b.name, 0.0)
        a += ((1.0 if hover else 0.0) - a) * 0.3                         # eased hover highlight
        self._anim[b.name] = a
        if b.kind == "color":
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            sel = b.color == st["color"]
            cv2.circle(img, (cx, cy), int(12 + 2 * a) if not sel else 14, b.color, -1, cv2.LINE_AA)
            cv2.circle(img, (cx, cy), 15 if sel else 13, (255, 255, 255) if sel else (110, 110, 118),
                       2 if sel else 1, cv2.LINE_AA)
        elif b.kind == "slider":
            lo, hi, val = st["size_lo"], st["size_hi"], st["size"]
            tx1, tx2, cy = x1 + 10, x2 - 10, (y1 + y2) // 2 - 5
            cv2.line(img, (tx1, cy), (tx2, cy), (95, 95, 104), 4, cv2.LINE_AA)
            kx = int(tx1 + (tx2 - tx1) * (val - lo) / max(1, hi - lo))
            cv2.line(img, (tx1, cy), (kx, cy), ACCENT, 4, cv2.LINE_AA)
            cv2.circle(img, (kx, cy), 8, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, (kx, cy), 8, ACCENT, 2, cv2.LINE_AA)
            put_text_centered(img, f"{val}px", ((x1 + x2) / 2, y2 - 7), 0.34, TEXT, 1, outline=False)
        elif b.kind == "label":
            txt = f"{st['page'] + 1}/{st['pages']}" if st["pages"] else "-"
            put_text_centered(img, txt, ((x1 + x2) / 2, (y1 + y2) / 2), 0.5, TEXT, 1, outline=False)
        else:
            active = (b.name == st["tool"] or (b.name == "snap" and st["snap"]) or
                      (b.name == "search" and st["search"]) or (b.name == "note" and st["note"]) or
                      (b.name == "google" and st["google"]))
            if active:
                fill = ACCENT
            else:
                fill = tuple(int(BTN[i] + (BTN_HOVER[i] - BTN[i]) * a) for i in range(3))
            rrect(img, x1, y1, x2, y2, 10, fill)
            if b.name == "zoom0":
                put_text_centered(img, f"{int(round(st['zoom'] * 100))}%", ((x1 + x2) / 2, (y1 + y2) / 2),
                                  0.46, TEXT, 1, outline=False)
            elif b.label and b.name not in ("pen", "highlight", "underline"):
                put_text_centered(img, b.label, ((x1 + x2) / 2, (y1 + y2) / 2), 0.4, (255, 255, 255) if active else TEXT,
                                  1, outline=False)
            else:
                self._icon(img, b, active)
        if hover and not self._fired and b.kind != "label":                # dwell progress bar
            frac = float(np.clip((now - self._hover_since) / self._need(b.name), 0, 1))
            cv2.line(img, (x1 + 8, y2 - 3), (x1 + 8 + int((x2 - x1 - 16) * frac), y2 - 3), (255, 255, 255), 3,
                     cv2.LINE_AA)

    def _draw_bar(self, img, now: float, st: dict) -> None:
        x1, y1, x2, y2 = self.bar_rect
        xa, ya, xb, yb = max(0, x1 - 2), max(0, y1 - 2), min(img.shape[1], x2 + 12), min(img.shape[0], y2 + 12)
        roi = img[ya:yb, xa:xb]
        ov = roi.copy()
        rrect(ov, x1 + 3 - xa, y1 + 5 - ya, x2 + 3 - xa, y2 + 5 - ya, 16, (0, 0, 0))
        img[ya:yb, xa:xb] = cv2.addWeighted(ov, 0.35, roi, 0.65, 0)
        rrect(img, x1, y1, x2, y2, 16, (50, 50, 58))
        rrect(img, x1, y1, x2, y2, 16, ACCENT, 2)
        cx, cy = x1 + 22, (y1 + y2) // 2
        cv2.circle(img, (cx - 2, cy - 2), 8, (205, 205, 215), 2, cv2.LINE_AA)
        cv2.line(img, (cx + 4, cy + 4), (cx + 11, cy + 11), (205, 205, 215), 2, cv2.LINE_AA)
        bar = st["bar"] or {"text": "", "info": "", "caret": False}
        txt = bar["text"] + ("|" if bar["caret"] else "")
        if bar["text"] or bar["caret"]:
            put_text(img, txt[-34:] if len(txt) > 34 else txt, (x1 + 42, cy + 5), 0.5, (255, 255, 255), 1, outline=False)
        else:
            hint = "Search Google..." if self.bar_mode == "google" else "Search the document..."
            put_text(img, hint, (x1 + 42, cy + 5), 0.46, (140, 140, 152), 1, outline=False)
        if bar["info"] and self.bar_buttons:
            tw = text_w(bar["info"], _px(0.42))
            put_text(img, bar["info"], (self.bar_buttons[0].rect[0] - 10 - tw, cy + 5), 0.42, (190, 190, 205), 1,
                     outline=False)
        for b in self.bar_buttons:
            self._draw_button(img, b, now, st)

    def draw(self, img: np.ndarray, now: float, st: dict) -> None:
        hh = self.cfg.hud_height
        img[:hh] = cv2.addWeighted(img[:hh], 0.16, np.full((hh, img.shape[1], 3), PANEL, np.uint8), 0.84, 0)
        cv2.line(img, (0, hh), (img.shape[1], hh), (78, 78, 86), 1)
        for k in range(7):                                                 # soft shadow under the toolbar
            y = hh + 1 + k
            if y >= img.shape[0]:
                break
            img[y] = (img[y].astype(np.float32) * (1.0 - 0.32 * (1.0 - k / 7.0))).astype(np.uint8)
        for b in self.buttons:
            self._draw_button(img, b, now, st)
        if self.bar_visible:
            self._draw_bar(img, now, st)


# --------------------------------------------------------------------------- #
# Application / state machine
# --------------------------------------------------------------------------- #
HELP_LINES = [
    "GESTURES",
    "Index up ........... laser pointer",
    "Index+Middle ....... draw / highlight / underline",
    "Index+Mid+Ring ..... eraser (also deletes a note)",
    "Thumb+Index pinch .. click / set size / drag to pan",
    "Both index tips .... pinch-zoom + pan (up to 8x)",
    "Palm swipe L / R ... previous / next page",
    "Point at screen edge, hold = turn page",
    "Palm 4 s = save PNG   |   Fist 3 s = clear page",
    "KEYS",
    "d pen   l highlight   u underline   [ ] size   w text-snap",
    "/ search PDF   g Google   a add note   o open   e export PDF",
    "+ -  zoom    r reset    arrows or , .  pages",
    "z undo   y redo   c clear   v camera   m mouse   f fullscreen",
    "9 / 0  hand reach (9 = move your hand less to cover the screen)",
    "While typing:  Enter = save / next match / go,  Esc = cancel",
]


class App:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.cam_index = cfg.camera_index
        self.cam = ThreadedCamera(cfg)
        frame = None
        t0 = time.time()
        while frame is None and time.time() - t0 < 5:
            frame = self.cam.read(timeout=0.5)
        if frame is None:
            self.cam.release()
            raise RuntimeError(
                f"Cannot read from camera {cfg.camera_index}.\n"
                "  - macOS: System Settings > Privacy & Security > Camera, enable your terminal app, "
                "then quit and reopen it.\n"
                "  - Try another device with --camera 1 (or 2, 3...).")
        self.h, self.w = frame.shape[:2]

        self.tracker = HandTracker(cfg)
        # document (PDF / images) shown behind the annotations; one canvas per page
        self.doc: Optional[DocView] = DocView(cfg.doc_path) if cfg.doc_path else None
        self.page = 0
        self.canvases: Dict[int, Canvas] = {}
        self.tool = "pen"                                  # pen | highlight | underline
        self.tool_color = {"pen": RED, "highlight": YELLOW, "underline": RED}
        self.tool_size = {"pen": cfg.brush_px, "highlight": 26, "underline": 3}
        self.size_range = {"pen": (1, 24), "highlight": (8, 64), "underline": (1, 12)}
        self._pan_prev: Optional[Point] = None
        self._edge_zone, self._edge_since, self._edge_cd = 0, 0.0, 0.0
        self.edge_fx: Optional[Tuple[int, float]] = None
        self._tc: Optional[Canvas] = None
        self._tc_key: Optional[tuple] = None
        self._drag: Optional[Point] = None
        self._slider_drag = False
        self._now = 0.0
        self._last_seen = 0.0                                # last time a hand was tracked
        self._last_draw_t = -99.0                            # last frame the DRAW gesture was seen
        self._last_bar: Optional[tuple] = None               # (stroke, line key, time) of the last snapped bar
        self._raw_tip: Optional[Point] = None
        self._reach_fx_until = 0.0
        self._hint_cd = 0.0
        self.snap_on = True                                  # snap highlight / underline to real text lines
        self._snap_line: Optional[TextLine] = None
        self.notes: Dict[int, List[Note]] = {}
        self.input_mode: Optional[str] = None                # None | "note" | "search"  (keyboard typing)
        self.input_text = ""
        self.note_anchor: Point = (self.w / 2, self.h / 2)
        self._last_canvas_tip: Optional[Point] = None
        self.search_q = ""
        self.matches: List[Match] = []
        self.match_i = 0
        self.search_info = ""
        self.search_mode = "none"
        self._lock_y = 0.0
        self.hold_label = "HOLD TO SAVE"
        self._fist_since = 0.0
        self._fist_cd = 0.0
        self.zoom = ZoomController(cfg, self.w, self.h)
        self.hud = HUD(cfg, self.w)
        self.snapper = ShapeSnapper(cfg)

        # drawing state
        self.cur: Optional[Stroke] = None
        self.draw_lock = False                 # after a snap: lift the pose before drawing again
        self._still_anchor: Point = (0.0, 0.0)
        self._still_since = 0.0
        self._snap_tried = False
        # per-frame UI state
        self.hands: List[Hand] = []
        self.mode = "IDLE"
        self.cursor: Optional[Tuple[str, Point]] = None
        self.zoom_fx: Optional[Tuple[Point, Point]] = None
        self.palm_fx: Optional[Tuple[Point, float]] = None
        self.trail: Deque[Point] = deque(maxlen=18)
        self.ripples: List[Tuple[Point, float]] = []
        self.toasts: Deque[Tuple[str, float]] = deque(maxlen=4)
        self.prev_gesture = Gesture.NONE
        # palm / swipe state
        self._palm_anchor: Optional[Point] = None
        self._palm_since = 0.0
        self._swipe_cd = 0.0
        self._save_cd = 0.0
        self._sweep: Deque[Tuple[float, float, float, bool]] = deque()   # (t, x, y, is_palm) of the primary hand
        self._draw_since: Optional[float] = None             # when the current DRAW / ERASE pose began
        self._nav_lock = 0.0                                 # no new ink before this time
        self._pair_since: Optional[float] = None             # when both index fingers first came up
        self._line_h = 0.0                                   # height of the text line the current bar is locked to
        # toggles
        self.mouse_on = cfg.mouse_enabled and pyautogui is not None
        self.slides_on = cfg.slides_enabled or self.doc is not None
        self.show_help = False
        self.fullscreen = False
        self.save_request: Optional[str] = None
        self.flash_until = 0.0
        self.fps = 0.0
        self._mouse_down = False
        self.screen_w, self.screen_h = (pyautogui.size() if pyautogui else (self.w, self.h))
        if cfg.mouse_enabled and pyautogui is None:
            self.toast("PyAutoGUI unavailable - mouse control disabled")
        if self.doc is not None:
            self.toast(f"Opened {self.doc.name} ({self.doc.page_count} pages) - swipe palm / [ ] to turn pages", 4)

    # ------------------------------------------------------- tool / page state
    @property
    def canvas(self) -> "Canvas":
        c = self.canvases.get(self.page)
        if c is None:
            c = self.canvases[self.page] = Canvas(self.w, self.h)
        return c

    @property
    def color(self):
        return self.tool_color[self.tool]

    @color.setter
    def color(self, value) -> None:
        self.tool_color[self.tool] = value

    @property
    def brush(self) -> int:
        return self.tool_size[self.tool]

    @brush.setter
    def brush(self, value: int) -> None:
        lo, hi = self.size_range[self.tool]
        self.tool_size[self.tool] = int(np.clip(value, lo, hi))

    def set_size(self, value: int) -> None:
        self.brush = value

    def change_size(self, steps: int) -> None:
        lo, hi = self.size_range[self.tool]
        self.brush = self.brush + steps * (1 if hi <= 24 else 4)

    def adjust_reach(self, delta: float) -> None:
        """9 / 0: how much of the camera view your hand sweeps to cover the whole screen."""
        self.cfg.reach = float(np.clip(self.cfg.reach + delta, 0.45, 1.0))
        self._reach_fx_until = self._now + 3.0
        self.toast(f"Hand reach {int(round(self.cfg.reach * 100))}%  (9 = less movement, 0 = more)", 3)

    def _draw_reach_map(self, out: np.ndarray, now: float) -> None:
        """A small map of the camera view: the orange box is the area that covers the whole screen."""
        mw = 176
        mh = int(mw * self.h / self.w)
        x1, y1 = self.w - mw - 18, self.h - mh - 70
        xa, ya, xb, yb = x1 - 8, y1 - 26, x1 + mw + 8, y1 + mh + 8
        roi = out[ya:yb, xa:xb]
        ov = roi.copy()
        rrect(ov, 0, 0, xb - xa - 1, yb - ya - 1, 12, (24, 24, 30))
        out[ya:yb, xa:xb] = cv2.addWeighted(ov, 0.88, roi, 0.12, 0)
        put_text(out, f"camera view  -  reach {int(round(self.cfg.reach * 100))}%", (x1, y1 - 8), 0.4, (225, 225, 230), 1,
                 outline=False)
        cv2.rectangle(out, (x1, y1), (x1 + mw, y1 + mh), (90, 90, 100), 1)
        fx0, fx1, fy0, fy1 = reach_window(self.cfg)
        bx0, bx1 = x1 + int(fx0 * mw), x1 + int(fx1 * mw)
        by0, by1 = y1 + int(fy0 * mh), y1 + int(fy1 * mh)
        sub = out[by0:by1, bx0:bx1]
        out[by0:by1, bx0:bx1] = cv2.addWeighted(sub, 0.55, np.full_like(sub, ACCENT), 0.45, 0)
        cv2.rectangle(out, (bx0, by0), (bx1, by1), ACCENT, 2, cv2.LINE_AA)
        if self._raw_tip is not None and now - self._last_seen < 0.5:
            tx, ty = x1 + int(self._raw_tip[0] / self.w * mw), y1 + int(self._raw_tip[1] / self.h * mh)
            cv2.circle(out, (tx, ty), 4, (255, 255, 255), -1, cv2.LINE_AA)

    def zoom_view(self, factor: float, anchor: Optional[Point] = None) -> None:
        self.zoom.zoom_by(factor, anchor or (self.w / 2, self.h / 2))

    @property
    def cur_notes(self) -> List[Note]:
        return self.notes.setdefault(self.page, [])

    def canvas_for(self, page: int) -> "Canvas":
        c = self.canvases.get(page)
        if c is None:
            c = self.canvases[page] = Canvas(self.w, self.h)
        return c

    # ---------------------------------------------------- snap to text lines
    def _find_line(self, cpt: Point, kind: str) -> Optional[TextLine]:
        """The text line a highlight / underline starting at ``cpt`` is meant for."""
        if not self.snap_on or self.doc is None:
            return None
        try:
            lines = self.doc.lines(self.page)
        except Exception:  # noqa: BLE001
            return None
        best, best_d = None, 1e9
        for ln in lines:
            if not ln.x0 - 80 <= cpt[0] <= ln.x1 + 80:
                continue
            ref = ln.y1 + 1.0 if kind == "underline" else ln.cy       # you point just under a line to underline it
            d = abs(cpt[1] - ref)
            if d < best_d:
                best, best_d = ln, d
        return best if best is not None and best_d <= 1.1 * best.h + 4 else None

    def _snap_x(self, st: Stroke) -> None:
        """When the stroke ends, trim it to whole words (start of first word -> end of last word)."""
        ln = self._snap_line
        xs = [q[0] for q in st.points]
        xa, xb = min(xs), max(xs)
        words = [(a, b) for a, b, _t in ln.words]
        if words:
            sel = [w for w in words if w[1] > xa and w[0] < xb]
            if not sel:                                              # a tap: take the nearest word
                c = (xa + xb) / 2
                sel = [min(words, key=lambda w: abs((w[0] + w[1]) / 2 - c))]
            xa, xb = sel[0][0], sel[-1][1]
        else:
            xa, xb = max(xa, ln.x0), min(xb, ln.x1)
        inset = max(0.0, st.thickness / 2 - 2) if st.hl else 0.0     # round caps reach just past the word edges
        y = st.points[0][1]
        left, right = xa + inset, max(xa + inset + 0.5, xb - inset)
        st.points = [(left, y), (right, y)]
        self.canvas.rebuild()

    # ---------------------------------------------------- notes
    def start_note(self) -> None:
        self._end_stroke()
        if self.input_mode in ("search", "google"):
            self.close_search()
        anchor = self._last_canvas_tip or self.zoom.to_canvas((self.w / 2, self.h / 2))
        self.note_anchor = (float(anchor[0]), float(anchor[1]))
        self.input_mode, self.input_text = "note", ""
        self.toast("Type your note  -  pinch on the page to move it", 3.5)

    def delete_note_at(self, cpt: Point) -> bool:
        for n in reversed(self.cur_notes):
            x, y, w, h = note_rect(n)
            if x - 6 <= cpt[0] <= x + w + 6 and y - 6 <= cpt[1] <= y + h + 6:
                self.cur_notes.remove(n)
                self.toast("Note deleted")
                return True
        return False

    # ---------------------------------------------------- search
    def open_search(self) -> None:
        if self.doc is None:
            self.toast("Open a PDF first (OPEN)", 2.5)
            return
        if not self.doc.searchable:
            self.toast("Search needs a PDF with selectable text", 3)
            return
        self._end_stroke()
        self.input_mode, self.input_text = "search", self.search_q
        self.hud.set_bar(True)
        if self.search_q:
            self.run_search()

    def close_search(self) -> None:
        if self.input_mode in ("search", "google"):
            self.input_mode, self.input_text = None, ""
        self.hud.set_bar(False)
        self.matches, self.search_info = [], ""

    def run_search(self) -> None:
        q = self.input_text.strip()
        self.search_q = q
        self.matches, self.match_i, self.search_info = [], 0, ""
        if len(q) < 2 or self.doc is None:
            return
        try:
            self.matches, self.search_mode = self.doc.search(q)
        except Exception as exc:  # noqa: BLE001
            self.search_info = f"error: {exc}"[:30]
            return
        if not self.matches:
            self.search_info = "No matches"
            return
        self.match_i = next((k for k, m in enumerate(self.matches) if m.page >= self.page), 0)
        self._show_match()

    def _show_match(self) -> None:
        m = self.matches[self.match_i]
        if m.page != self.page:
            self.goto_page(m.page - self.page)
        elif self.zoom.level > 1.05:
            x0, y0, x1, y1 = self.doc.pt_to_canvas(m.page, m.rects[0])
            self.zoom.focus((x0 + x1) / 2, (y0 + y1) / 2)
        tag = {"exact": "", "similar": "  (similar)", "words": "  (same line)"}.get(self.search_mode, "")
        self.search_info = f"{self.match_i + 1} / {len(self.matches)}{tag}"

    def next_match(self, d: int) -> None:
        if not self.matches:
            self.toast("No matches")
            return
        self.match_i = (self.match_i + d) % len(self.matches)
        self._show_match()

    def highlight_all(self) -> None:
        """Turn every search match into a real highlight (undoable, exported with the PDF)."""
        if not self.matches or self.doc is None:
            self.toast("Nothing to highlight")
            return
        touched, n = {}, 0
        for m in self.matches:
            cv = self.canvas_for(m.page)
            for rc in m.rects:
                x0, y0, x1, y1 = self.doc.pt_to_canvas(m.page, rc)
                th = max(4, int(round((y1 - y0) * 1.15)))
                inset = max(0.0, th / 2 - 2)
                cy = (y0 + y1) / 2
                cv.strokes.append(Stroke("free", self.tool_color["highlight"], th,
                                         [(x0 + inset, cy), (max(x0 + inset + 0.5, x1 - inset), cy)], False, hl=True))
                touched[m.page] = cv
                n += 1
        for cv in touched.values():
            cv._redo.clear()
            cv.rebuild()
        self.toast(f"Highlighted {n} match{'es' if n != 1 else ''} on {len(touched)} page{'s' if len(touched) != 1 else ''}", 3)

    # ---------------------------------------------------- google
    def _word_under_tip(self) -> str:
        """The PDF word nearest the last fingertip position (to prefill a Google query)."""
        if self.doc is None or self._last_canvas_tip is None:
            return ""
        try:
            lines = self.doc.lines(self.page)
        except Exception:  # noqa: BLE001
            return ""
        cx, cy = self._last_canvas_tip
        best, best_d = "", 1e9
        for ln in lines:
            if not ln.y0 - 6 <= cy <= ln.y1 + 6:
                continue
            for a, b, t in ln.words:
                d = 0.0 if a <= cx <= b else min(abs(cx - a), abs(cx - b))
                if t and d < best_d and d < 40:
                    best, best_d = t, d
        return re.sub(r"^\W+|\W+$", "", best)

    def start_google(self) -> None:
        """Type a query and search it on Google in the browser (prefilled with the word under your finger)."""
        self._end_stroke()
        if self.input_mode == "search":                       # already typing a document search: google that
            self.google(self.input_text or self.search_q)
            return
        if self.input_mode == "google":
            self.google(self.input_text)
            return
        self.close_search()
        self.input_mode, self.input_text = "google", self._word_under_tip()
        self.hud.set_bar(True, "google")
        self.toast("Type what to search on Google  -  Enter = go, Esc = cancel", 3.5)

    def google(self, query: str) -> None:
        q = (query or "").strip()
        if not q:
            self.toast("Type something to search first")
            return
        url = "https://www.google.com/search?q=" + urllib.parse.quote_plus(q)
        try:
            ok = webbrowser.open(url)
        except Exception:  # noqa: BLE001
            ok = False
        if self.input_mode == "google":
            self.input_mode, self.input_text = None, ""
            self.hud.set_bar(False)
        self.toast(f"Searching Google for \"{q[:40]}\"" if ok else "Couldn't open a browser: " + url[:50], 3)

    # ---------------------------------------------------- typing
    def commit_input(self) -> None:
        if self.input_mode == "note":
            text = self.input_text.strip()
            if text:
                self.cur_notes.append(Note(self.note_anchor[0], self.note_anchor[1], text))
                self.toast("Note added  (eraser gesture or Del removes it)", 3)
            self.input_mode, self.input_text = None, ""
        elif self.input_mode == "google":
            self.google(self.input_text)
        elif self.input_mode == "search":
            if self.input_text.strip() != self.search_q:
                self.run_search()
            else:
                self.next_match(+1)

    def cancel_input(self) -> None:
        if self.input_mode in ("search", "google"):
            self.close_search()
        else:
            self.input_mode, self.input_text = None, ""
            self.toast("Note cancelled")

    def edit_key(self, k: int) -> bool:
        """While typing a note / search query every key is routed here (so 's' types an 's')."""
        if k == -1:
            return True
        if k == 27:
            self.cancel_input()
        elif self.input_mode == "search" and (k in self.KEYS_LEFT or k in self.KEYS_UP):
            self.next_match(-1)
        elif self.input_mode == "search" and (k in self.KEYS_RIGHT or k in self.KEYS_DOWN):
            self.next_match(+1)
        elif k in (13, 10, 65293):
            self.commit_input()
        elif k in (8, 127, 65288):
            self.input_text = self.input_text[:-1]
            if self.input_mode == "search":
                self.run_search()
        elif 32 <= k < 127:
            if len(self.input_text) < (300 if self.input_mode == "note" else 100):
                self.input_text += chr(k)
                if self.input_mode == "search":
                    self.run_search()
        return True

    def _layers(self) -> "Canvas":
        """The annotation layers to composite: the live canvas at 1x, or its vector strokes
        re-rendered through the zoom (so they stay sharp)."""
        c, z = self.canvas, self.zoom
        if z.identity:
            return c
        key = (id(c), c.version, round(z.level, 4), round(z.tx, 1), round(z.ty, 1))
        if self._tc_key != key:
            self._tc, self._tc_key = c.transformed(self.w, self.h, z.level, z.tx, z.ty), key
        return self._tc

    def set_tool(self, tool: str) -> None:
        self._end_stroke()
        self.tool = tool
        self.toast({"pen": "Pen", "highlight": "Highlighter", "underline": "Underline"}[tool])

    def goto_page(self, delta: int) -> None:
        if self.doc is None:
            self.toast("No document open (run with --doc file.pdf)")
            return
        new = self.page + delta
        if not 0 <= new < self.doc.page_count:
            self.toast("Last page" if delta > 0 else "First page")
            return
        self._end_stroke()
        self.page = new
        self.zoom.reset()
        self._nav_lock = self._now + self.cfg.nav_lock_s
        self._sweep.clear()
        self._last_bar = None
        self.toast(f"Page {self.page + 1} / {self.doc.page_count}")

    def open_doc(self, path: str = "") -> None:
        """Open a PDF / image (file dialog if no path given) and start annotating it."""
        self._end_stroke()
        self._release_mouse()
        path = path or pick_file()
        if not path:
            self.toast("No file chosen")
            return
        try:
            new = DocView(path)
        except Exception as exc:  # noqa: BLE001
            self.toast(str(exc)[:70], 4)
            return
        self.doc, self.page, self.canvases = new, 0, {}
        self.notes = {}
        self.close_search()
        self._tc_key = None
        self.zoom.reset()
        self.slides_on = True
        self.toast(f"Opened {new.name} ({new.page_count} pages)", 3)

    def export_doc(self) -> None:
        if self.doc is None:
            self.toast("No document open (run with --doc file.pdf)")
            return
        self._end_stroke()
        try:
            outs = self.doc.export_annotated(self.canvases, self.cfg.out_dir, self.notes)
        except Exception as exc:  # noqa: BLE001
            self.toast(f"Export failed: {exc}", 4)
            return
        self.toast(f"Exported {os.path.basename(outs[0])}" if outs else "Nothing annotated yet", 3.5)

    # ------------------------------------------------------------------ utils
    def toast(self, text: str, secs: float = 2.0) -> None:
        self.toasts = deque(((t, e) for t, e in self.toasts if t != text), maxlen=4)   # no duplicate pills
        self.toasts.append((text, time.perf_counter() + secs))

    def switch_camera(self) -> None:
        """Cycle to the next working camera (e.g. when an iPhone's Continuity Camera grabs index 0)."""
        for step in range(1, 6):
            idx = (self.cam_index + step) % 6
            cam = ThreadedCamera(self.cfg, idx)
            if cam.read(timeout=2.0) is not None:
                self.cam.release()
                self.cam, self.cam_index = cam, idx
                self.toast(f"Camera {idx}", 2.5)
                return
            cam.release()
        self.toast("No other camera found", 2.5)

    def _mouse(self, fn, *args, **kw) -> None:
        """Run a PyAutoGUI call; on any failure (e.g. fail-safe corner) turn mouse control off."""
        try:
            fn(*args, **kw)
        except Exception as exc:  # noqa: BLE001
            self.mouse_on = False
            self._mouse_down = False
            self.toast(f"Mouse control disabled ({type(exc).__name__})", 3)

    def _move_mouse(self, tip: Point) -> None:
        if not (self.mouse_on and pyautogui):
            return
        m = self.cfg.mouse_margin
        nx = float(np.clip((tip[0] / self.w - m) / (1 - 2 * m), 0, 1))
        ny = float(np.clip((tip[1] / self.h - m) / (1 - 2 * m), 0, 1))
        sx = 5 + nx * (self.screen_w - 11)            # stay clear of the fail-safe corners
        sy = 5 + ny * (self.screen_h - 11)
        self._mouse(pyautogui.moveTo, sx, sy, _pause=False)

    def _release_mouse(self) -> None:
        if self._mouse_down and pyautogui:
            self._mouse(pyautogui.mouseUp)
        self._mouse_down = False

    # --------------------------------------------------------------- actions
    def on_button(self, name: str) -> None:
        colors = {"red": RED, "green": GREEN, "blue": BLUE, "yellow": YELLOW}
        if name in ("pen", "highlight", "underline"):
            self.set_tool(name)
        elif name.startswith("color:"):
            self.color = HUD_COLORS[int(name.split(":")[1])]
        elif name == "size+":
            self.change_size(+1)
        elif name == "size-":
            self.change_size(-1)
        elif name == "zoom+":
            self.zoom_view(self.cfg.zoom_step)
        elif name == "zoom-":
            self.zoom_view(1 / self.cfg.zoom_step)
        elif name == "zoom0":
            self.zoom.reset()
        elif name == "prev":
            self.goto_page(-1)
        elif name == "next":
            self.goto_page(+1)
        elif name == "export":
            self.export_doc()
        elif name == "open":
            self.open_doc()
        elif name == "search":
            if self.input_mode == "search":
                self.close_search()
            else:
                self.open_search()
        elif name == "google":
            self.start_google()
        elif name == "s_web":
            self.google(self.input_text or self.search_q)
        elif name == "s_go":
            self.google(self.input_text)
        elif name == "note":
            if self.input_mode != "note":
                self.start_note()
        elif name == "snap":
            self.snap_on = not self.snap_on
            self.toast("Text snap ON - bars lock to words" if self.snap_on else "Text snap off - free bars")
        elif name == "redo":
            self.toast("Redo" if self.canvas.redo() else "Nothing to redo")
        elif name == "help":
            self.show_help = not self.show_help
        elif name == "s_prev":
            self.next_match(-1)
        elif name == "s_next":
            self.next_match(+1)
        elif name == "s_all":
            self.highlight_all()
        elif name == "s_close":
            self.close_search()
        elif name in colors:
            self.color = colors[name]
            self.toast(f"Colour: {name}")
        elif name == "undo":
            self.toast("Undo" if self.canvas.undo() else "Nothing to undo")
        elif name == "clear":
            self._end_stroke()
            self.canvas.clear()
            self.toast("Canvas cleared (undo restores)")
        elif name == "save":
            self.save_request = "frame"

    def _save_image(self, img: np.ndarray, tag: str) -> None:
        os.makedirs(self.cfg.out_dir, exist_ok=True)
        base = f"air_canvas_{tag}_{datetime.now():%Y%m%d_%H%M%S}"
        path, n = os.path.join(self.cfg.out_dir, base + ".png"), 1
        while os.path.exists(path):
            path = os.path.join(self.cfg.out_dir, f"{base}_{n}.png")
            n += 1
        if cv2.imwrite(path, img):
            self.toast(f"Saved {os.path.basename(path)}", 3)
            self.flash_until = time.perf_counter() + 0.18
        else:
            self.toast("Save failed", 3)

    # ------------------------------------------------------------- stroke ops
    def _end_stroke(self) -> None:
        if self.cur is not None:
            st = self.cur
            if self._snap_line is not None and not st.erase and (st.hl or self.tool == "underline"):
                self._snap_x(st)
                ln = self._snap_line
                self._last_bar = (st, (round(ln.y0), round(ln.y1)), self._now)
            self.canvas.end(st)
            self.cur = None
        self._snap_line = None

    def _handle_draw(self, tip: Point, now: float, erase: bool) -> None:
        if self.draw_lock:
            return
        z = self.zoom.level
        if erase and self.delete_note_at(tip):               # the eraser removes a note it touches
            return
        hl = (not erase) and self.tool == "highlight"
        bar = (not erase) and self.tool in ("highlight", "underline")
        if erase:
            thickness = max(1, int(round(self.cfg.eraser_px / z)))     # constant size on screen
        else:
            thickness = self.brush                                      # in page units (scales with zoom)
        if self.cur is not None and (self.cur.erase != erase or self.cur.hl != hl):
            self._end_stroke()
        if self.cur is not None and not erase and now - self._last_draw_t > 0.15:
            last = self.cur.points[-1]                       # we bridged a gap: was it a flicker or a deliberate move?
            jump = abs(tip[0] - last[0]) if bar else dist(tip, last)
            if jump > self.cfg.bridge_px / z:
                self._end_stroke()
        if bar and self.cur is not None and abs(tip[1] - self._lock_y) > max(self.cfg.line_leave_mult * self._line_h,
                                                                           48.0 / z):
            self._end_stroke()                              # the finger moved to another line: do not drag the old bar along
        if bar and self.cur is None:
            self._snap_line = self._find_line(tip, self.tool)
            self._line_h = self._snap_line.h if self._snap_line is not None else 0.0
            ln = self._snap_line
            lb = self._last_bar
            if (ln is not None and lb is not None and (round(ln.y0), round(ln.y1)) == lb[1]
                    and now - lb[2] < self.cfg.merge_window_s and self.canvas.strokes
                    and self.canvas.strokes[-1] is lb[0] and lb[0].hl == hl and lb[0].color == self.color):
                xs = [q[0] for q in lb[0].points]
                gap = max(2.5 * ln.h, 24.0)
                if min(xs) - gap <= tip[0] <= max(xs) + gap:     # same line, right beside it: carry on the old bar
                    self.cur = lb[0]
                    self._lock_y = lb[0].points[0][1]
                    self.canvas.extend(self.cur, (tip[0], self._lock_y))
                    self._still_anchor, self._still_since, self._snap_tried = (tip[0], self._lock_y), now, True
                    return
            if ln is not None:                             # lock onto the real text line under the finger
                self._lock_y = ln.cy if hl else ln.y1 + 1.5 + self.brush / 2
                thickness = max(4, int(round(ln.h * 1.15))) if hl else self.brush
            else:
                self._lock_y = tip[1]                      # no text found: straight bar at the finger
        if bar:
            tip = (tip[0], self._lock_y)                   # dead-straight horizontal bar
        if self.cur is None:
            self.cur = self.canvas.begin(self.color, thickness, erase, tip, hl=hl)
            self._still_anchor, self._still_since, self._snap_tried = tip, now, False
            return
        d = dist(tip, self.cur.points[-1])
        if d > self.cfg.max_jump_frac * self.w / z:          # tracking glitch: cut the stroke
            self._end_stroke()
            return
        if d >= self.cfg.min_point_dist / z:
            self.canvas.extend(self.cur, tip)
        if erase or self.tool != "pen":
            return
        # ---- smart shape snapping: hold still after drawing ----
        if dist(tip, self._still_anchor) > self.cfg.still_radius / z:
            self._still_anchor, self._still_since, self._snap_tried = tip, now, False
        elif not self._snap_tried and now - self._still_since >= self.cfg.snap_hold_s:
            self._snap_tried = True
            result = self.snapper.snap(self.cur.points)
            if result is None:
                self.toast("No clean shape detected", 1.2)
            else:
                kind, params = result
                st = self.cur
                st.kind = kind
                st.points = params["points"]
                st.radius = params.get("radius", 0.0)
                st.axes = params.get("axes", (0.0, 0.0))
                st.angle = params.get("angle", 0.0)
                self.canvas.rebuild()
                self.toast(f"Snapped to {kind}")
                self.cur = None
                self.draw_lock = True                    # lift the pose to start a new stroke

    # ---------------------------------------------------------- palm / swipe
    def _reset_palm(self) -> None:
        self._palm_anchor = None
        self.palm_fx = None

    def _track_sweep(self, hand: Hand, now: float) -> None:
        """Remember where the palm centre has been for the last fraction of a second (every frame, any pose)."""
        self._sweep.append((now, float(hand.pts[9, 0]), float(hand.pts[9, 1]), hand.raw_gesture == Gesture.PALM))
        while self._sweep and now - self._sweep[0][0] > self.cfg.swipe_window_s:
            self._sweep.popleft()

    def _hand_speed(self) -> float:
        """Palm-centre speed in screen widths per second over the last ~0.2 s."""
        if len(self._sweep) < 2:
            return 0.0
        t1, x1, y1, _ = self._sweep[-1]
        for t0, x0, y0, _p in self._sweep:
            if t1 - t0 <= 0.2:
                return math.hypot(x1 - x0, y1 - y0) / max(t1 - t0, 1e-3) / self.w
        return 0.0

    def _check_swipe(self, hand: Hand, now: float) -> bool:
        """Open-palm sweep left / right = previous / next page. Judged on the RAW pose of the last
        ~0.45 s (not the debounced one), so it works however the fingers flicker mid-swipe."""
        if not self.slides_on or now < self._swipe_cd or now < self._nav_lock or len(self._sweep) < 3:
            return False
        palm_share = sum(1 for _t, _x, _y, pm in self._sweep if pm) / len(self._sweep)
        if palm_share < self.cfg.swipe_palm_frac or hand.raw_gesture != Gesture.PALM:
            return False
        dx = self._sweep[-1][1] - self._sweep[0][1]
        dy = self._sweep[-1][2] - self._sweep[0][2]
        if abs(dx) < self.cfg.swipe_min_frac * self.w or abs(dy) >= 0.6 * abs(dx):
            return False
        key = "right" if dx > 0 else "left"                  # frame is mirrored: screen == user's view
        self._end_stroke()
        if self.doc is not None:
            self.goto_page(+1 if key == "right" else -1)
        else:
            if pyautogui:
                self._mouse(pyautogui.press, key)
            self.toast("Next slide >>" if key == "right" else "<< Previous slide")
        self._swipe_cd = now + self.cfg.swipe_cooldown_s
        self._nav_lock = now + self.cfg.nav_lock_s
        self._sweep.clear()
        self._reset_palm()
        return True

    def _handle_palm(self, hand: Hand, now: float) -> None:
        c = (float(hand.pts[9, 0]), float(hand.pts[9, 1]))

        # --- hold still for 2 s -> save ---
        if self._palm_anchor is None or dist(c, self._palm_anchor) > self.cfg.palm_still_frac * hand.scale:
            self._palm_anchor, self._palm_since = c, now
        progress = (now - self._palm_since) / self.cfg.palm_hold_s
        if now < self._save_cd:
            progress = 0.0
        self.hold_label = "HOLD TO SAVE"
        self.palm_fx = (c, float(np.clip(progress, 0, 1)))
        if progress >= 1.0:
            self.save_request = "frame"
            self._save_cd = now + self.cfg.save_cooldown_s
            self._palm_since = now

    def _edge_check(self, dpt: Point, now: float) -> None:
        """Pointing at the far left / right of the screen for a moment turns the page."""
        if self.doc is None or self.zoom.level > 1.05 or dpt[1] < self.cfg.hud_height:
            self._edge_zone = 0
            return
        ew = self.cfg.edge_frac * self.w
        zone = -1 if dpt[0] < ew else (1 if dpt[0] > self.w - ew else 0)
        if zone == 0:
            self._edge_zone = 0
            return
        if now < self._edge_cd or not 0 <= self.page + zone < self.doc.page_count:
            return
        if zone != self._edge_zone:
            self._edge_zone, self._edge_since = zone, now
        prog = (now - self._edge_since) / self.cfg.edge_hold_s
        self.edge_fx = (zone, float(min(1.0, prog)))
        if prog >= 1.0:
            self.goto_page(zone)
            self._edge_cd, self._edge_zone = now + 1.0, 0

    def _handle_fist(self, hand: Hand, now: float) -> None:
        c = (float(hand.pts[9, 0]), float(hand.pts[9, 1]))
        if self._fist_since == 0.0:
            self._fist_since = now
        progress = (now - self._fist_since) / self.cfg.fist_hold_s
        if now < self._fist_cd:
            progress = 0.0
        self.hold_label = "HOLD TO CLEAR"
        self.palm_fx = (c, float(np.clip(progress, 0, 1)))
        if progress >= 1.0:
            self.on_button("clear")
            self._fist_cd = now + 2.0
            self._fist_since = 0.0

    # ------------------------------------------------------------ main update
    def _pick_primary(self, hands: List[Hand]) -> Optional[Hand]:
        for h in hands:
            if h.key == self.cfg.primary_hand:
                return h
        return hands[0] if hands else None

    def _bridging(self, now: float) -> bool:
        """A drawing stroke is open and the DRAW gesture was seen a moment ago (flicker / lost frame)."""
        return (self.cur is not None and not self.cur.erase and now - self._last_draw_t < self.cfg.draw_grace_s)

    def update(self, hands: List[Hand], now: float) -> None:
        self._now = now
        self.mode, self.cursor, self.zoom_fx, self.palm_fx, self.edge_fx = "IDLE", None, None, None, None
        primary = self._pick_primary(hands)
        if primary is not None:
            self._last_seen = now
            if primary.raw is not None:
                self._raw_tip = (float(primary.raw[8, 0]), float(primary.raw[8, 1]))

        # ---- two-hand zoom (both hands: index only) ----
        pointers = [h for h in hands if h.gesture == Gesture.POINTER]
        tips = (pointers[0].tip, pointers[1].tip) if len(pointers) == 2 else None
        if tips is None:
            self._pair_since = None
        elif self._pair_since is None:
            self._pair_since = now
        if tips is not None and not self.zoom.active and now - self._pair_since < self.cfg.zoom_arm_s:
            tips = None                                     # a brief second pointer must not trigger a zoom
        if tips is not None and not self.zoom.active:
            self._nav_lock = now + self.cfg.nav_lock_s      # zooming never leaves a mark behind
        self.zoom.update(tips, now)
        if self.zoom.active:
            self._end_stroke()
            self._release_mouse()
            self._reset_palm()
            self.mode = f"ZOOM {self.zoom.level:.1f}x"
            if tips:
                self.zoom_fx = tips
            self.prev_gesture = Gesture.NONE
            return

        if primary is None:
            if (self.prev_gesture in (Gesture.DRAW, Gesture.POINTER, Gesture.ERASE, Gesture.PINCH)
                    and self._raw_tip is not None and self._raw_tip[1] > 0.58 * self.h and now > self._hint_cd):
                self._hint_cd = now + 25.0
                self.toast("Hand left the camera view  -  press 9 to need less movement, or tilt the camera down", 4.5)
                self._reach_fx_until = now + 4.0
            if not self._bridging(now):
                self._end_stroke()
            else:
                self.mode = "DRAW"
            self._release_mouse()
            self._reset_palm()
            self.hud.update(None, now)
            self._pan_prev, self._edge_zone = None, 0
            self.draw_lock = False
            self._draw_since = None
            self._sweep.clear()
            if self.trail:
                self.trail.popleft()
            self.prev_gesture = Gesture.NONE
            return

        g, tip = primary.gesture, primary.tip
        self._track_sweep(primary, now)
        if self._check_swipe(primary, now):             # page swipe wins over everything else, and never inks
            self.mode, self.prev_gesture = "SWIPE", Gesture.NONE
            self._draw_since = None
            return
        # Leaving a pose is instant, entering one is debounced: the moment the hand really is an open palm
        # or a pinch, no ink is laid down (this is what used to smear highlights while turning pages).
        no_ink = (primary.raw_gesture in (Gesture.PALM, Gesture.PINCH) or now < self._nav_lock)
        if g in (Gesture.DRAW, Gesture.ERASE):
            if self._draw_since is None:
                self._draw_since = now
        else:
            self._draw_since = None
        armed = self._draw_since is not None and now - self._draw_since >= self.cfg.draw_arm_s
        dpt = tip                                       # the finger is already in screen space
        cpt = self.zoom.to_canvas(tip)                  # ...and this is where it touches the page
        in_hud = self.hud.over(dpt)
        if not in_hud:
            self._last_canvas_tip = cpt
        pointing = g in (Gesture.POINTER, Gesture.DRAW, Gesture.ERASE, Gesture.PINCH)
        pinch_edge = g == Gesture.PINCH and self.prev_gesture != Gesture.PINCH

        # ---- HUD: dwell-to-select, or pinch-to-select ----
        btn = self.hud.update(dpt if pointing else None, now)
        if btn:
            if btn.name == "slider":
                self.set_size(self.hud.slider_value(dpt[0], *self.size_range[self.tool]))
            else:
                self.on_button(btn.name)
        if pinch_edge and in_hud:
            hit = self.hud.hit(dpt)
            if hit:
                self.on_button(hit.name)
                self.hud.mark_fired(hit.name)
        if g != Gesture.DRAW:
            self.draw_lock = False
        if g != Gesture.PALM:
            self._reset_palm()
        if g != Gesture.FIST:
            self._fist_since = 0.0
        if g != Gesture.PINCH:
            self._release_mouse()
            self._pan_prev = None
        if g != Gesture.POINTER:
            self._edge_zone = 0
        if g != Gesture.POINTER and self.trail:
            self.trail.popleft()

        if self._bridging(now) and g in (Gesture.POINTER, Gesture.NONE) and not in_hud:
            self.mode, self.cursor = "DRAW", ("draw", dpt)        # a one-off flicker: keep the stroke going
            self.prev_gesture = Gesture.DRAW
            return
        if in_hud and pointing:                           # over the HUD: never draw / click through
            self._end_stroke()
            self.mode, self.cursor = "HUD", ("hud", dpt)
            if g == Gesture.PINCH and self.hud.slider is not None and self.hud.hit(dpt) is self.hud.slider:
                self.set_size(self.hud.slider_value(dpt[0], *self.size_range[self.tool]))
        elif g == Gesture.POINTER:
            self._end_stroke()
            self.mode, self.cursor = "LASER", ("laser", dpt)
            self.trail.append(dpt)
            self._move_mouse(tip)
            self._edge_check(dpt, now)
        elif g in (Gesture.DRAW, Gesture.ERASE):
            erase = g == Gesture.ERASE
            fast = self._hand_speed() > self.cfg.ink_max_speed
            may_ink = armed and not no_ink and (self.cur is not None or not fast)
            if may_ink:
                self._handle_draw(cpt, now, erase=erase)
                if not erase:
                    self._last_draw_t = now
            elif self.cur is not None and not erase:
                self._last_draw_t = now                     # hold the open stroke through a one-frame flicker
            self.mode = "ERASE" if erase else "DRAW"
            self.cursor = ("erase" if erase else "draw", dpt)
        elif g == Gesture.PINCH:
            self._end_stroke()
            self.mode, self.cursor = "PINCH", ("pinch", dpt)
            self._move_mouse(tip)
            if not self.mouse_on and self.zoom.level > 1.02:          # pinch-and-drag pans the zoomed page
                self.mode = "PAN"
                if self._pan_prev is not None:
                    self.zoom.pan(tip[0] - self._pan_prev[0], tip[1] - self._pan_prev[1])
                self._pan_prev = tip
            if self.input_mode == "note" and pinch_edge and not in_hud:
                self.note_anchor = cpt                                  # pinch on the page = move the note there
            if pinch_edge:
                self.ripples.append((dpt, now))
                if self.mouse_on and pyautogui:
                    self._mouse(pyautogui.mouseDown)
                    self._mouse_down = True
        elif g == Gesture.PALM:
            self._end_stroke()
            self.mode = "PALM"
            self._handle_palm(primary, now)
        elif g == Gesture.FIST:
            self._end_stroke()
            self.mode = "FIST"
            self._handle_fist(primary, now)
        else:
            self._end_stroke()
        self.prev_gesture = g

    # --------------------------------------------------------------- rendering
    def render(self, frame: np.ndarray, now: float) -> np.ndarray:
        z0 = self.zoom
        if self.doc is not None:
            top = self.cfg.hud_height + 10
            base = self.doc.render_view(self.page, self.w, self.h, (0, top, self.w, self.h - top - 34),
                                        z0.level, z0.tx, z0.ty, sharp=not z0.settling)
        else:
            base = z0.apply(frame)
        scene = self._layers().composite(base)
        for nt in self.cur_notes:
            draw_note(scene, nt, z0.level, z0.tx, z0.ty)
        if self.input_mode == "note":
            draw_note(scene, Note(self.note_anchor[0], self.note_anchor[1], self.input_text), z0.level, z0.tx, z0.ty,
                      editing=True, caret=int(now * 2) % 2 == 0)
        if self.save_request:
            self.save_request = None
            self._save_image(scene, "frame")
        out = scene.copy() if scene is frame else scene

        # skeleton overlay
        if self.cfg.show_skeleton:
            for hand in self.hands:
                p = hand.pts
                col = (0, 255, 120) if hand.key == self.cfg.primary_hand else (200, 200, 200)
                for a, b in self.tracker.connections:
                    cv2.line(out, (int(p[a][0]), int(p[a][1])), (int(p[b][0]), int(p[b][1])), col, 1, cv2.LINE_AA)
                for x, y in p:
                    cv2.circle(out, (int(x), int(y)), 3, col, -1, cv2.LINE_AA)

        z = self.zoom.level
        # laser trail
        n = len(self.trail)
        for i in range(1, n):
            t = i / n
            cv2.line(out, tuple(map(int, self.trail[i - 1])), tuple(map(int, self.trail[i])),
                     tuple(int(c * t) for c in LASER_COLOR), max(1, int(2 + 6 * t)), cv2.LINE_AA)
        # cursor effects
        if self.cursor:
            kind, (cx, cy) = self.cursor
            c = (int(cx), int(cy))
            if kind == "laser":
                draw_glow(out, (cx, cy), LASER_COLOR, 14)
            elif kind == "draw":
                cv2.circle(out, c, max(3, int(self.brush / 2 * z)), self.color, -1, cv2.LINE_AA)
                cv2.circle(out, c, max(6, int(self.brush / 2 * z) + 4), (255, 255, 255), 1, cv2.LINE_AA)
            elif kind == "erase":
                cv2.circle(out, c, int(self.cfg.eraser_px / 2), (255, 255, 255), 2, cv2.LINE_AA)
            elif kind == "pinch":
                cv2.circle(out, c, 10, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(out, c, 16, (0, 200, 255), 2, cv2.LINE_AA)
            elif kind == "hud":
                cv2.circle(out, c, 12, (255, 255, 255), 2, cv2.LINE_AA)
        # click ripples
        self.ripples = [(p, t) for p, t in self.ripples if now - t < 0.45]
        for p, t in self.ripples:
            k = (now - t) / 0.45
            cv2.circle(out, (int(p[0]), int(p[1])), int(12 + 40 * k),
                       tuple(int(255 * (1 - k)) for _ in range(3)), 2, cv2.LINE_AA)
        # page-turn edge zones
        if self.doc is not None and self.zoom.level < 1.05:
            for zone in (-1, 1):
                if not 0 <= self.page + zone < self.doc.page_count:
                    continue
                cx, cy = (26 if zone < 0 else self.w - 26), self.h // 2
                live = self.edge_fx is not None and self.edge_fx[0] == zone
                col = (255, 255, 255) if live else (125, 125, 135)
                pts = np.array([(cx - zone * 6, cy - 13), (cx + zone * 6, cy), (cx - zone * 6, cy + 13)], np.int32)
                cv2.polylines(out, [pts], False, col, 3, cv2.LINE_AA)
                if live:
                    cv2.ellipse(out, (cx, cy), (24, 24), -90, 0, 360 * self.edge_fx[1], (0, 255, 120), 4, cv2.LINE_AA)
        # zoom indicator
        if self.zoom_fx:
            a, b = (tuple(map(int, q)) for q in self.zoom_fx)
            cv2.line(out, a, b, (255, 200, 0), 2, cv2.LINE_AA)
            cv2.circle(out, a, 9, (255, 200, 0), -1, cv2.LINE_AA)
            cv2.circle(out, b, 9, (255, 200, 0), -1, cv2.LINE_AA)
            put_text_centered(out, f"{self.zoom.level:.1f}x", ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 - 18), 0.9,
                              (255, 220, 0), 2)
        # palm-hold progress ring
        if self.palm_fx and self.palm_fx[1] > 0.02:
            (px, py), prog = self.palm_fx
            c = (int(px), int(py))
            cv2.ellipse(out, c, (46, 46), -90, 0, 360, (80, 80, 80), 6, cv2.LINE_AA)
            cv2.ellipse(out, c, (46, 46), -90, 0, 360 * prog, (0, 255, 120), 6, cv2.LINE_AA)
            put_text_centered(out, self.hold_label, (c[0], c[1] + 70), 0.55, (0, 255, 120), 1)
        if now < self.flash_until:                         # capture flash
            out = cv2.convertScaleAbs(out, alpha=1.0, beta=70)

        # camera picture-in-picture while a document fills the view
        if self.doc is not None and self.cfg.pip:   # (toggle with v)
            pw = max(160, self.w // 6)
            ph = int(pw * self.h / self.w)
            small = cv2.resize(frame, (pw, ph), interpolation=cv2.INTER_AREA)
            x0, y0 = self.w - pw - 10, self.h - ph - 10
            out[y0:y0 + ph, x0:x0 + pw] = small
            cv2.rectangle(out, (x0 - 1, y0 - 1), (x0 + pw, y0 + ph), (200, 200, 200), 1)

        # search matches (current one is brighter, with an outline)
        if self.matches and self.doc is not None:
            zz = self.zoom
            ov = out.copy()
            cur_boxes = []
            for k, m in enumerate(self.matches):
                if m.page != self.page:
                    continue
                for rc in m.rects:
                    x0, y0, x1, y1 = self.doc.pt_to_canvas(m.page, rc)
                    X0, Y0 = zz.to_display((x0, y0))
                    X1, Y1 = zz.to_display((x1, y1))
                    box = (int(X0) - 2, int(Y0) - 1, int(X1) + 2, int(Y1) + 1)
                    cv2.rectangle(ov, box[:2], box[2:], (0, 215, 255) if k == self.match_i else (40, 150, 255), -1)
                    if k == self.match_i:
                        cur_boxes.append(box)
            out = cv2.addWeighted(ov, 0.42, out, 0.58, 0)
            for bx in cur_boxes:
                rrect(out, bx[0], bx[1], bx[2], bx[3], 4, (255, 255, 255), 2)

        if now < self._reach_fx_until:
            self._draw_reach_map(out, now)

        # HUD (toolbar + search bar)
        bar = None
        if self.input_mode in ("search", "google"):
            bar = dict(text=self.input_text, info=self.search_info if self.input_mode == "search" else "",
                       caret=int(now * 2) % 2 == 0)
        self.hud.draw(out, now, dict(
            tool=self.tool, color=self.color, size=self.brush,
            size_lo=self.size_range[self.tool][0], size_hi=self.size_range[self.tool][1],
            zoom=self.zoom.level, page=self.page, pages=self.doc.page_count if self.doc else 0,
            snap=self.snap_on, search=self.input_mode == "search", note=self.input_mode == "note",
            google=self.input_mode == "google", bar=bar))
        status = f"{self.mode}   |   snap {'on' if self.snap_on else 'off'}   |   {self.fps:3.0f} fps   |   h = help"
        self._pill(out, status, (14 + (text_w(status, 14) + 28) / 2, self.h - 20), 1.0, 14, fill=(28, 28, 34), alpha_bg=0.6)
        # toasts (newest at the bottom, fading out)
        while self.toasts and self.toasts[0][1] < now:
            self.toasts.popleft()
        for k, (txt, exp) in enumerate(list(self.toasts)[-2:][::-1]):
            self._pill(out, txt, (self.w / 2, self.h - 60 - k * 42), float(np.clip((exp - now) / 0.4, 0, 1)), 17, bold=True)
        if self.show_help:
            n = len(HELP_LINES)
            pw, ph = 700, 28 * n + 70
            x1, y1 = (self.w - pw) // 2, self.cfg.hud_height + 14
            xb, yb = min(self.w, x1 + pw + 14), min(self.h, y1 + ph + 14)
            roi = out[y1:yb, x1:xb]
            ov = roi.copy()
            rrect(ov, 0, 0, pw, ph, 20, (24, 24, 30))
            out[y1:yb, x1:xb] = cv2.addWeighted(ov, 0.94, roi, 0.06, 0)
            put_text(out, "Air-Canvas  -  cheat sheet", (x1 + 26, y1 + 40), 0.72, (255, 255, 255), 2, outline=False)
            for i, line in enumerate(HELP_LINES):
                head = line.isupper()
                put_text(out, line, (x1 + 26, y1 + 76 + 28 * i), 0.47, ACCENT if head else (225, 225, 230),
                         2 if head else 1, outline=False)
        return out

    @staticmethod
    def _pill(img, text: str, center: Point, alpha: float = 1.0, px: int = 16, bold: bool = False,
              fill=(34, 34, 42), alpha_bg: float = 0.88) -> None:
        """A rounded translucent label (used for toasts and the status line)."""
        if alpha <= 0.01 or not text:
            return
        w, h = int(text_w(text, px, bold)) + 30, px + 18
        x1, y1 = int(center[0] - w / 2), int(center[1] - h / 2)
        xa, ya, xb, yb = max(0, x1 - 2), max(0, y1 - 2), min(img.shape[1], x1 + w + 3), min(img.shape[0], y1 + h + 3)
        if xb <= xa or yb <= ya:
            return
        roi = img[ya:yb, xa:xb]
        ov = roi.copy()
        rrect(ov, x1 - xa, y1 - ya, x1 + w - xa, y1 + h - ya, h // 2, fill)
        ov = cv2.addWeighted(ov, alpha_bg, roi, 1.0 - alpha_bg, 0)
        put_text_centered(ov, text, (center[0] - xa, center[1] - ya), px / 31.0, (245, 245, 250), 2 if bold else 1,
                          outline=False)
        img[ya:yb, xa:xb] = cv2.addWeighted(ov, alpha, roi, 1.0 - alpha, 0)

    # --------------------------------------------------------------- keyboard
    def handle_key(self, key: int) -> bool:
        if key in (27, ord("q")):
            return False
        ch = chr(key) if 0 <= key < 128 else ""
        if not ch:                                  # no key pressed (255) - note: "" in "abc" is True!
            return True
        if ch == "s":
            self.save_request = "frame"
        elif ch == "t":
            self._save_image(self.canvas.export_transparent(), "canvas")
        elif ch == "c":
            self.on_button("clear")
        elif ch == "z":
            self.on_button("undo")
        elif ch == "y":
            self.toast("Redo" if self.canvas.redo() else "Nothing to redo")
        elif ch in ("+", "="):
            self.zoom_view(self.cfg.zoom_step)
        elif ch in ("-", "_"):
            self.zoom_view(1 / self.cfg.zoom_step)
        elif ch == "[":
            self.change_size(-1)
        elif ch == "]":
            self.change_size(+1)
        elif ch == ",":
            self.goto_page(-1)
        elif ch == ".":
            self.goto_page(+1)
        elif ch == "v":
            self.cfg.pip = not self.cfg.pip
        elif ch == "d":
            self.set_tool("pen")
        elif ch == "l":
            self.set_tool("highlight")
        elif ch == "u":
            self.set_tool("underline")
        elif ch == "e":
            self.export_doc()
        elif ch == "o":
            self.open_doc()
        elif ch == "/":
            self.on_button("search")
        elif ch == "9":
            self.adjust_reach(-0.04)
        elif ch == "0":
            self.adjust_reach(+0.04)
        elif ch == "g":
            self.start_google()
        elif ch == "a":
            self.start_note()
        elif ch == "w":
            self.on_button("snap")
        elif ch in "1234567":
            self.color = HUD_COLORS[int(ch) - 1]
        elif ch == "r":
            self.zoom.reset()
            self.toast("Zoom reset")
        elif ch == "m":
            if pyautogui is None:
                self.toast("PyAutoGUI unavailable")
            else:
                self.mouse_on = not self.mouse_on
                if not self.mouse_on:
                    self._release_mouse()
                self.toast(f"Mouse control {'ON' if self.mouse_on else 'OFF'}")
        elif ch == "p":
            self.slides_on = not self.slides_on
            self.toast(f"Slide swipe {'ON' if self.slides_on else 'OFF'}")
        elif ch == "n":
            self.switch_camera()
        elif ch == "k":
            self.cfg.show_skeleton = not self.cfg.show_skeleton
        elif ch == "h":
            self.show_help = not self.show_help
        elif ch == "f":
            self.fullscreen = not self.fullscreen
            cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL)
        return True

    KEYS_LEFT, KEYS_RIGHT = {2424832, 65361}, {2555904, 65363}
    KEYS_UP, KEYS_DOWN = {2490368, 65362}, {2621440, 65364}
    KEYS_PGUP, KEYS_PGDN = {2162688, 65365}, {2228224, 65366}
    KEYS_HOME, KEYS_END = {2359296, 65360}, {2293760, 65367}

    KEYS_DEL = {3014656, 65535}

    def handle_special(self, k: int) -> bool:
        """Arrow / PageUp / PageDown / Home / End (waitKeyEx codes for Windows and Linux)."""
        if k in self.KEYS_LEFT or k in self.KEYS_PGUP:
            self.goto_page(-1)
        elif k in self.KEYS_RIGHT or k in self.KEYS_PGDN:
            self.goto_page(+1)
        elif k in self.KEYS_UP:
            self._end_stroke()
            self.zoom.pan(0, self.h * 0.12)
        elif k in self.KEYS_DOWN:
            self._end_stroke()
            self.zoom.pan(0, -self.h * 0.12)
        elif k in self.KEYS_DEL:
            if self.cur_notes:
                self.cur_notes.pop()
                self.toast("Last note deleted")
        elif k in self.KEYS_HOME and self.doc is not None:
            self.goto_page(-self.page)
        elif k in self.KEYS_END and self.doc is not None:
            self.goto_page(self.doc.page_count - 1 - self.page)
        else:
            return False
        return True

    def on_mouse(self, event, x, y, flags, _param) -> None:
        """Mouse fallback: wheel = zoom at cursor, drag = pan, click = toolbar."""
        if event == cv2.EVENT_MOUSEWHEEL:
            try:
                d = cv2.getMouseWheelDelta(flags)
            except Exception:  # noqa: BLE001
                d = 1 if (flags >> 16) > 0 else -1
            self.zoom.zoom_by(self.cfg.zoom_step if d > 0 else 1 / self.cfg.zoom_step, (float(x), float(y)))
        elif event == cv2.EVENT_LBUTTONDOWN:
            b = self.hud.hit((x, y))
            if b is not None and b.name == "slider":
                self._slider_drag = True
                self.set_size(self.hud.slider_value(x, *self.size_range[self.tool]))
            elif b is not None:
                self.on_button(b.name)
            elif self.hud.over((x, y)):
                pass
            elif self.input_mode == "note":
                self.note_anchor = self.zoom.to_canvas((float(x), float(y)))
            else:
                self._end_stroke()
                self._drag = (float(x), float(y))
        elif event == cv2.EVENT_MOUSEMOVE:
            if self._slider_drag:
                self.set_size(self.hud.slider_value(x, *self.size_range[self.tool]))
            elif self._drag is not None:
                self.zoom.pan(x - self._drag[0], y - self._drag[1])
                self._drag = (float(x), float(y))
        elif event == cv2.EVENT_LBUTTONUP:
            self._drag, self._slider_drag = None, False

    # -------------------------------------------------------------------- run
    def run(self) -> None:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, self.w, self.h)
        cv2.setMouseCallback(WINDOW, self.on_mouse)
        prev = time.perf_counter()
        try:
            while True:
                frame = self.cam.read()
                if frame is None:
                    continue
                if frame.shape[1] != self.w or frame.shape[0] != self.h:   # e.g. after switching camera
                    frame = cv2.resize(frame, (self.w, self.h))
                frame = cv2.flip(frame, 1)                      # mirror view feels natural
                now = time.perf_counter()
                self.fps = 0.9 * self.fps + 0.1 / max(now - prev, 1e-6) if self.fps else 30.0
                prev = now

                self.hands = self.tracker.process(frame, now)
                self.update(self.hands, now)
                cv2.imshow(WINDOW, self.render(frame, now))

                k = cv2.waitKeyEx(1)
                if self.input_mode is not None:
                    self.edit_key(k)                       # typing a note / search query
                elif not self.handle_special(k) and not self.handle_key(k & 0xFF):
                    break
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            self._release_mouse()
            self.cam.release()
            self.tracker.close()
            cv2.destroyAllWindows()


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def parse_args() -> Config:
    ap = argparse.ArgumentParser(description="AI Air-Canvas & Presentation Controller")
    ap.add_argument("--camera", type=int, default=0, help="webcam index")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--doc", default="", help="PDF / image / folder of images to annotate (export PPTX to PDF first)")
    ap.add_argument("--reach", type=float, default=0.68,
                    help="fraction of the camera view that covers the whole screen (0.45-1.0, default 0.68)")
    ap.add_argument("--save-hold", type=float, default=4.0, help="seconds to hold an open palm to save (default 4)")
    ap.add_argument("--clear-hold", type=float, default=3.0, help="seconds to hold a fist to clear (default 3)")
    ap.add_argument("--button-hold", type=float, default=1.5,
                    help="seconds to hover SAVE / CLEAR / PDF toolbar buttons (default 1.5)")
    ap.add_argument("--camera-only", action="store_true", help="skip the file picker at startup")
    ap.add_argument("--pip", action="store_true", help="show a small camera preview while a document is open")
    ap.add_argument("--primary", choices=["Left", "Right"], default="Right", help="drawing hand")
    ap.add_argument("--mouse", action="store_true", help="start with OS mouse control enabled")
    ap.add_argument("--slides", action="store_true", help="start with palm-swipe slide control enabled")
    ap.add_argument("--no-skeleton", action="store_true", help="hide the hand skeleton overlay")
    ap.add_argument("--out", default="air_canvas_captures", help="folder for saved PNGs")
    ap.add_argument("--list-cameras", action="store_true",
                    help="probe cameras, save a snapshot of each to the output folder, then exit")
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help="path to hand_landmarker.task (Tasks API; auto-downloaded if missing)")
    a = ap.parse_args()
    return Config(camera_index=a.camera, width=a.width, height=a.height, primary_hand=a.primary,
                  mouse_enabled=a.mouse, slides_enabled=a.slides, show_skeleton=not a.no_skeleton,
                  out_dir=a.out, model_path=a.model, list_cameras=a.list_cameras,
                  doc_path=a.doc, pip=a.pip, camera_only=a.camera_only,
                  reach=a.reach, palm_hold_s=a.save_hold, fist_hold_s=a.clear_hold, dwell_long_s=a.button_hold)


def main() -> None:
    cfg = parse_args()
    if cfg.list_cameras:
        list_cameras(cfg)
        return
    if not cfg.doc_path and not cfg.camera_only:
        cfg.doc_path = pick_file()                      # '' (cancel) = plain camera canvas
    App(cfg).run()


if __name__ == "__main__":
    main()