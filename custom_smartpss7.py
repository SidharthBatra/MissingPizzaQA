"""
Custom SmartPSS (Live + Playback + Auto Pizza + Pizza Track + Portal Compare)
-----------------------------------------------------------------------------
Install:
    pip install PyQt5 python-vlc ultralytics opencv-python requests
    pip install keyring        (optional: API key Windows Credential Manager mein save karne ke liye)
VLC Player must also be installed on the PC (same bitness as Python, e.g. 64-bit).
Run:
    python updated_pss.py
"""

import sys
import os
import csv
import math
import json
import time
import tempfile
import threading
from datetime import datetime, timedelta
from urllib.parse import quote

# Force RTSP over TCP (must be set before OpenCV is imported)
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

# Keep startup failures clear instead of producing a later Qt attribute error.
try:
    from PyQt5 import QtWidgets, QtCore, QtGui  # type: ignore[import-not-found]
except ImportError as exc:
    raise SystemExit(
        "Missing dependency: PyQt5. Install it with: "
        "python -m pip install PyQt5"
    ) from exc

try:
    import vlc  # type: ignore[import-not-found]
except ImportError as exc:
    raise SystemExit(
        "Missing dependency: python-vlc. Install it with: "
        "python -m pip install python-vlc"
    ) from exc

try:
    import requests  # type: ignore[import-not-found]
except ImportError as exc:
    raise SystemExit(
        "Missing dependency: requests. Install it with: "
        "python -m pip install requests"
    ) from exc

try:
    import keyring  # type: ignore[import-not-found]   # optional
except ImportError:
    keyring = None

# ------------------------------------------------------------------
# SETTINGS (edit these as you like)
# ------------------------------------------------------------------
APP_TITLE = "My Custom SmartPSS"
DEVICES_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "devices.json")
ROI_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rois.json")
VLC_OPTIONS = ["--network-caching=300", "--rtsp-tcp", "--no-video-title-show", "--quiet"]
DEFAULT_PORT = 554  # RTSP port (Dahua web/SDK port 37777 is different)

# --- Auto Pizza detection settings ---
# Full path of your trained model (r"..." is required for Windows paths).
# You can also pick one in the app with the "Model (.pt)..." button.
MODEL_PATH = r"C:\Users\ARSH COMPUTERS\OneDrive - Sindh Madressatul Islam University\Desktop\smartpss_custom\OwnRoboFLowUnbakedPizza-v3.pt"
# If the path above is empty or wrong, this default model is used (downloaded from the internet)
FALLBACK_MODEL = "yolov8s.pt"
GONE_AFTER = 2.0            # if no pizza is seen for this many seconds (VIDEO time), the current pizza ends and the next one is new
HOLD_FRAMES = 2             # a pizza is still considered present if 1-2 detections are missed (avoids flicker). 0 = strict
SAVE_GAP = 25               # seconds (VIDEO time) between two saved pictures (can also be changed in the app)
PREVIEW_INTERVAL = 0.04     # preview refresh interval (0.04 = ~25 fps)

# --- Pizza Track settings ---
REID_SECS = 1.0        # a pizza hidden (e.g. by a hand) keeps its identity only if it returns within this time
REID_DIST = 0.5        # max distance from the old position to count as "the same pizza" (multiple of pizza size)
TOUCH_OVERLAP = 0.15   # fraction of the hand box inside the pizza box that counts as a "touch"
TOUCH_MISS = 3         # detections without a hand before "touch ended" is recorded
PALETTE = [(0, 255, 0), (255, 128, 0), (255, 0, 255), (0, 255, 255), (255, 255, 0),
           (128, 0, 255), (0, 128, 255), (255, 0, 128), (128, 255, 0), (0, 255, 128)]  # BGR

# ==================================================================
# PORTAL (orderintel.io) API SETTINGS  <<< YAHAN BADLEIN (portal ki API docs se)
# ==================================================================
PORTAL_BASE = "https://orderintel.io"          # sirf https:// (http par key bhejna band hai)
PORTAL_ORDERS_PATH = "/api/v1/orders"          # TODO 1: docs se asli orders endpoint
PORTAL_AUTH_HEADER = "Authorization"           # TODO 2: "Authorization" ya "X-API-Key"
PORTAL_AUTH_PREFIX = "Bearer "                 #         X-API-Key ho to "" (khali) likhein
PORTAL_PARAM_FROM = "from"                     # TODO 3: start date/time ke parameter ka naam
PORTAL_PARAM_TO = "to"                         #         end date/time ke parameter ka naam
PORTAL_PARAM_PAGE = "page"                     # TODO 4: pagination ka naam; pagination na ho to None
PORTAL_TIME_FIELD = "created_at"               # TODO 5: JSON mein order ke time ka field
PORTAL_ID_FIELD = "id"                         # TODO 6: JSON mein order id ka field
PORTAL_TIME_FORMAT = "%Y-%m-%d %H:%M:%S"       # portal ko date kis format mein bhejni hai
PORTAL_TIME_OFFSET_MIN = 0                     # TODO 7: portal ka time bina timezone ke UTC ho to 300 (Pakistan UTC+5)
MATCH_TOLERANCE_SEC = 180                      # camera aur portal time ka farq jitna chalega (3 min)

# Safety limits (inhe aam taur par na badlein)
PORTAL_MAX_PAGES = 50                          # is se zyada pages kabhi nahi maangega
PORTAL_PAGE_DELAY = 0.5                        # har request ke beech wait (sec)
PORTAL_MAX_RETRIES_429 = 3                     # rate limit par kitni dafa dobara try
PORTAL_COOLDOWN_MS = 5000                      # Compare button dabne ke baad itni der disable
KEYRING_SERVICE = "smartpss_orderintel"
KEY_ENV = "ORDERINTEL_API_KEY"                 # environment variable ka naam
KEY_FILE = os.path.join(os.path.expanduser("~"), ".orderintel", "api_key.txt")  # OneDrive se bahar

vlc_instance = vlc.Instance(*VLC_OPTIONS)


# ------------------------------------------------------------------
# Video clock: real stream time (seconds since the stream started)
# ------------------------------------------------------------------
class VideoClock:
    """Tells the real time (seconds) of the stream.
    Uses the stream's own timestamp (POS_MSEC) first; if that does not work
    it falls back to frames/fps. Time never goes backwards."""

    def __init__(self, cv2, fps):
        self.cv2 = cv2
        self.fps = fps if fps and 1 <= fps <= 120 else 25.0
        self.reset()

    def reset(self):
        self.frames = 0
        self.first_pos = None
        self.last = 0.0
        self.use_pos = False

    def tick(self, cap):
        """Call after every cap.read(). Returns seconds since this stream started."""
        self.frames += 1
        try:
            pos = cap.get(self.cv2.CAP_PROP_POS_MSEC) / 1000.0
        except Exception:
            pos = 0.0
        if self.first_pos is None:
            self.first_pos = pos
        if self.frames == 15:
            # if the timestamp really moves forward, use it
            self.use_pos = (pos - self.first_pos) > 0.2
        if self.use_pos:
            t = pos - self.first_pos
        else:
            t = (self.frames - 1) / self.fps
        if t < self.last:
            t = self.last
        self.last = t
        return t


# ------------------------------------------------------------------
# Theme (Qt stylesheet)
# ------------------------------------------------------------------
def _make_arrow_icons():
    """Draws small arrow images for combo/spin boxes and returns their paths."""
    folder = os.path.join(tempfile.gettempdir(), "smartpss_icons")
    os.makedirs(folder, exist_ok=True)
    paths = {}
    for name, up in (("down", False), ("up", True)):
        pm = QtGui.QPixmap(12, 12)
        pm.fill(QtCore.Qt.transparent)
        p = QtGui.QPainter(pm)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(QtGui.QColor("#9aa4b8"))
        if up:
            pts = [QtCore.QPointF(2, 8), QtCore.QPointF(10, 8), QtCore.QPointF(6, 3)]
        else:
            pts = [QtCore.QPointF(2, 4), QtCore.QPointF(10, 4), QtCore.QPointF(6, 9)]
        p.drawPolygon(QtGui.QPolygonF(pts))
        p.end()
        path = os.path.join(folder, f"{name}.png")
        pm.save(path, "PNG")
        paths[name] = path.replace("\\", "/")
    return paths


STYLE_SHEET = """
* { font-family: "Segoe UI", "Inter", Arial, sans-serif; font-size: 8.5pt; color: #e6e9ef; }
QMainWindow, QDialog, QWidget { background: #12151c; }
QLabel { background: transparent; }
QToolTip { background: #1c212c; color: #e6e9ef; border: 1px solid #2b3242; padding: 4px; }

/* ---------- Tabs ---------- */
QTabWidget::pane { border: 1px solid #232a38; border-radius: 8px; top: -1px; background: #12151c; }
QTabBar::tab { background: transparent; color: #8b95a9; padding: 5px 14px; margin-right: 2px;
               border: none; border-bottom: 3px solid transparent; font-weight: 600; font-size: 9pt;
               min-width: 90px; }
QTabBar::tab:hover { color: #e6e9ef; background: #181d27; }
QTabBar::tab:selected { color: #4da3ff; border-bottom: 3px solid #4da3ff; }

/* ---------- Group boxes (compact) ---------- */
QGroupBox { background: #171b24; border: 1px solid #232a38; border-radius: 8px;
            margin-top: 6px; padding: 6px 6px 3px 6px; font-weight: 600; }
QGroupBox::title { subcontrol-origin: margin; subcontrol-position: top left; left: 10px;
                   padding: 0 4px; color: #4da3ff; background: #12151c; }

/* ---------- Buttons ---------- */
QPushButton { background: #232a38; border: 1px solid #2f384b; border-radius: 6px;
              padding: 2px 8px; font-weight: 600; min-height: 18px; }
QPushButton:hover { background: #2b3446; border-color: #3d4a63; }
QPushButton:pressed { background: #1a2030; }
QPushButton:checked { background: #1f4f86; border-color: #4da3ff; }
QPushButton:disabled { background: #171b24; color: #556073; border-color: #1f2530; }
QPushButton#primary { background: #2f7de1; border: 1px solid #4da3ff; color: white; }
QPushButton#primary:hover { background: #4590f0; }
QPushButton#primary:disabled { background: #1c2a40; color: #5c6b84; border-color: #223049; }
QPushButton#danger { background: #7a2a33; border: 1px solid #a3404b; color: white; }
QPushButton#danger:hover { background: #963542; }
QPushButton#danger:disabled { background: #2a1c20; color: #6b5459; border-color: #3a262b; }

/* ---------- Inputs ---------- */
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QDateEdit, QTimeEdit {
    background: #0e1117; border: 1px solid #2b3242; border-radius: 6px;
    padding: 1px 6px; min-height: 16px; selection-background-color: #2f7de1; }
QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover,
QDateEdit:hover, QTimeEdit:hover { border-color: #3d4a63; }
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus,
QDateEdit:focus, QTimeEdit:focus { border-color: #4da3ff; }
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled,
QDateEdit:disabled, QTimeEdit:disabled { color: #556073; background: #12151c; border-color: #1f2530; }

QComboBox::drop-down, QDateEdit::drop-down { border: none; width: 24px; }
QComboBox::down-arrow, QDateEdit::down-arrow { image: url(@DOWN@); width: 12px; height: 12px; }
QComboBox QAbstractItemView { background: #171b24; border: 1px solid #2b3242; outline: none;
                              selection-background-color: #2f7de1; padding: 4px; }

QSpinBox::up-button, QDoubleSpinBox::up-button, QTimeEdit::up-button
    { subcontrol-origin: border; subcontrol-position: top right; width: 20px; border: none; }
QSpinBox::down-button, QDoubleSpinBox::down-button, QTimeEdit::down-button
    { subcontrol-origin: border; subcontrol-position: bottom right; width: 20px; border: none; }
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow, QTimeEdit::up-arrow { image: url(@UP@); width: 10px; height: 10px; }
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow, QTimeEdit::down-arrow { image: url(@DOWN@); width: 10px; height: 10px; }

QCheckBox { spacing: 8px; background: transparent; }
QCheckBox::indicator { width: 14px; height: 14px; border: 1px solid #3d4a63; border-radius: 3px; background: #0e1117; }
QCheckBox::indicator:checked { background: #2f7de1; border-color: #4da3ff; }
QCheckBox::indicator:unchecked:hover { border-color: #4da3ff; }

/* ---------- Tree / table / log ---------- */
QTreeWidget, QTableWidget, QPlainTextEdit {
    background: #0e1117; border: 1px solid #232a38; border-radius: 8px; alternate-background-color: #131821; }
QTreeWidget { padding: 4px; outline: none; }
QTreeWidget::item { padding: 3px 4px; border-radius: 4px; }
QTreeWidget::item:hover { background: #1a2030; }
QTreeWidget::item:selected { background: #1f4f86; color: white; }
QHeaderView::section { background: #171b24; color: #8b95a9; border: none; border-bottom: 1px solid #2b3242;
                       padding: 5px; font-weight: 600; }
QTableWidget { gridline-color: #1c2230; selection-background-color: #1f4f86; }
QPlainTextEdit { font-family: Consolas, "Cascadia Mono", monospace; font-size: 8.5pt; color: #a9b4c8; }

/* ---------- Scrollbars ---------- */
QScrollBar:vertical { background: transparent; width: 10px; margin: 0; }
QScrollBar::handle:vertical { background: #2b3242; border-radius: 5px; min-height: 30px; }
QScrollBar::handle:vertical:hover { background: #3d4a63; }
QScrollBar:horizontal { background: transparent; height: 10px; margin: 0; }
QScrollBar::handle:horizontal { background: #2b3242; border-radius: 5px; min-width: 30px; }
QScrollBar::handle:horizontal:hover { background: #3d4a63; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }

/* ---------- Status bar / special labels ---------- */
QStatusBar { background: #0e1117; color: #8b95a9; border-top: 1px solid #232a38; }
QStatusBar::item { border: none; }
QLabel#counter { color: #4da3ff; font-weight: 700; font-size: 9pt; padding: 2px 8px;
                 background: #171b24; border: 1px solid #232a38; border-radius: 6px; }
QLabel#hint { color: #6f7a8f; font-size: 8.5pt; }
QLabel#pathinfo { color: #8b95a9; font-size: 8.5pt; }
QLabel#appTitle { font-size: 15pt; font-weight: 700; color: #ffffff; }
QLabel#appSub { color: #6f7a8f; }
"""


def apply_theme(app):
    app.setStyle("Fusion")
    icons = _make_arrow_icons()
    app.setStyleSheet(STYLE_SHEET.replace("@DOWN@", icons["down"]).replace("@UP@", icons["up"]))


# ------------------------------------------------------------------
# Small UI helpers
# ------------------------------------------------------------------
def make_group(title, layout):
    box = QtWidgets.QGroupBox(title)
    box.setLayout(layout)
    return box


def make_grid(pairs, per_row=3):
    """Lays out (label_text, widget) pairs in a tidy grid, `per_row` pairs per row."""
    grid = QtWidgets.QGridLayout()
    grid.setHorizontalSpacing(6)
    grid.setVerticalSpacing(4)
    for i, (text, widget) in enumerate(pairs):
        r, c = divmod(i, per_row)
        lbl = QtWidgets.QLabel(text)
        lbl.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        grid.addWidget(lbl, r, c * 2)
        grid.addWidget(widget, r, c * 2 + 1)
    for c in range(per_row):
        grid.setColumnStretch(c * 2 + 1, 1)
    return grid


def set_role(button, role):
    """role: 'primary' (blue) or 'danger' (red)."""
    button.setObjectName(role)
    button.setCursor(QtCore.Qt.PointingHandCursor)
    return button


def new_button(text, role=None, tip=None):
    b = QtWidgets.QPushButton(text)
    b.setCursor(QtCore.Qt.PointingHandCursor)
    if role:
        b.setObjectName(role)
    if tip:
        b.setToolTip(tip)
    return b


# ------------------------------------------------------------------
# Devices storage
# ------------------------------------------------------------------
def load_devices():
    if os.path.exists(DEVICES_FILE):
        try:
            with open(DEVICES_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
    return []


def save_devices(devices):
    with open(DEVICES_FILE, "w", encoding="utf-8") as f:
        json.dump(devices, f, indent=2)


def load_rois():
    if os.path.exists(ROI_FILE):
        try:
            with open(ROI_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_rois(data):
    with open(ROI_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


# ------------------------------------------------------------------
# RTSP URL builders (Dahua format)
# ------------------------------------------------------------------
def _base(dev):
    user = quote(dev["username"], safe="")
    pwd = quote(dev["password"], safe="")
    return f"rtsp://{user}:{pwd}@{dev['ip']}:{dev['port']}"


def live_url(dev, channel, subtype=0):
    # subtype 0 = main stream, 1 = sub stream
    return f"{_base(dev)}/cam/realmonitor?channel={channel}&subtype={subtype}"


def playback_url(dev, channel, start, end):
    # start/end format: YYYY_MM_DD_HH_MM_SS
    return f"{_base(dev)}/cam/playback?channel={channel}&starttime={start}&endtime={end}"


# ------------------------------------------------------------------
# Video widget
# ------------------------------------------------------------------
class VideoCell(QtWidgets.QFrame):
    clicked = QtCore.pyqtSignal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet("background:black; border:2px solid #232a38; border-radius:4px;")
        self.setMinimumSize(160, 90)
        self.player = vlc_instance.media_player_new()
        self.title = QtWidgets.QLabel("", self)
        self.title.setStyleSheet(
            "color:#4dff9a; background:rgba(0,0,0,150); border:none; padding:3px 8px; "
            "border-radius:4px; font-weight:600;")
        self.title.move(8, 8)
        self.title.hide()

    def _attach(self):
        wid = int(self.winId())
        if sys.platform.startswith("win"):
            self.player.set_hwnd(wid)
        elif sys.platform == "darwin":
            self.player.set_nsobject(wid)
        else:
            self.player.set_xwindow(wid)

    def play(self, url, title=""):
        self._attach()
        self.player.set_media(vlc_instance.media_new(url))
        self.player.play()
        self.title.setText(title)
        self.title.adjustSize()
        self.title.setVisible(bool(title))
        self.title.raise_()

    def toggle_pause(self):
        self.player.pause()

    def stop(self):
        self.player.stop()
        self.title.hide()

    def snapshot(self, path):
        """Saves the current frame to an image file. True = success."""
        return self.player.video_take_snapshot(0, path, 0, 0) == 0

    def release(self):
        self.player.stop()
        self.player.release()

    def set_selected(self, selected):
        color = "#4da3ff" if selected else "#232a38"
        self.setStyleSheet(f"background:black; border:2px solid {color}; border-radius:4px;")

    def mousePressEvent(self, event):
        self.clicked.emit(self)
        super().mousePressEvent(event)


# ------------------------------------------------------------------
# Add Device dialog
# ------------------------------------------------------------------
class DeviceDialog(QtWidgets.QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Add Device")
        self.setMinimumWidth(380)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(18, 18, 18, 18)
        outer.setSpacing(12)

        head = QtWidgets.QLabel("Add a new device")
        head.setObjectName("appTitle")
        sub = QtWidgets.QLabel("Enter the camera / NVR connection details.")
        sub.setObjectName("appSub")
        outer.addWidget(head)
        outer.addWidget(sub)

        form = QtWidgets.QFormLayout()
        form.setHorizontalSpacing(14)
        form.setVerticalSpacing(10)
        self.name = QtWidgets.QLineEdit()
        self.name.setPlaceholderText("e.g. Kitchen NVR")
        self.ip = QtWidgets.QLineEdit()
        self.ip.setPlaceholderText("e.g. 192.168.1.108")
        self.port = QtWidgets.QSpinBox()
        self.port.setRange(1, 65535)
        self.port.setValue(DEFAULT_PORT)
        self.user = QtWidgets.QLineEdit("admin")
        self.pwd = QtWidgets.QLineEdit()
        self.pwd.setEchoMode(QtWidgets.QLineEdit.Password)
        self.channels = QtWidgets.QSpinBox()
        self.channels.setRange(1, 64)
        self.channels.setValue(4)
        form.addRow("Device Name:", self.name)
        form.addRow("IP Address:", self.ip)
        form.addRow("RTSP Port:", self.port)
        form.addRow("Username:", self.user)
        form.addRow("Password:", self.pwd)
        form.addRow("Channels:", self.channels)
        outer.addLayout(form)

        btns = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        btns.button(QtWidgets.QDialogButtonBox.Ok).setText("Add")
        btns.button(QtWidgets.QDialogButtonBox.Ok).setObjectName("primary")
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        outer.addWidget(btns)

    def get_device(self):
        return {
            "name": self.name.text().strip() or self.ip.text().strip(),
            "ip": self.ip.text().strip(),
            "port": self.port.value(),
            "username": self.user.text().strip(),
            "password": self.pwd.text(),
            "channels": self.channels.value(),
        }


def _overlap_ratio(hand, pizza):
    """What fraction of the hand box lies inside the pizza box (0..1)."""
    ix1, iy1 = max(hand[0], pizza[0]), max(hand[1], pizza[1])
    ix2, iy2 = min(hand[2], pizza[2]), min(hand[3], pizza[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area = max(1, (hand[2] - hand[0]) * (hand[3] - hand[1]))
    return inter / area


# ------------------------------------------------------------------
# Live tab
# ------------------------------------------------------------------
class LiveTab(QtWidgets.QWidget):
    def __init__(self, main):
        super().__init__()
        self.main = main
        self.cells = []
        self.selected = None

        root = QtWidgets.QHBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(6)

        left = QtWidgets.QVBoxLayout()
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderLabel("Devices")
        self.tree.setFixedWidth(240)
        self.tree.itemDoubleClicked.connect(self.on_double_click)
        left.addWidget(self.tree, 1)

        hint = QtWidgets.QLabel("Double-click a channel to play it,\nor a device to play all its channels.")
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        left.addWidget(hint)

        btn_add = new_button("＋  Add Device", "primary")
        btn_del = new_button("Delete Device", "danger")
        btn_add.clicked.connect(self.main.add_device)
        btn_del.clicked.connect(self.delete_device)
        left.addWidget(btn_add)
        left.addWidget(btn_del)
        root.addLayout(left)

        right = QtWidgets.QVBoxLayout()
        bar = QtWidgets.QHBoxLayout()
        bar.setSpacing(10)
        bar.addWidget(QtWidgets.QLabel("Layout:"))
        self.layout_combo = QtWidgets.QComboBox()
        for n in (1, 2, 3, 4):
            self.layout_combo.addItem(f"{n}x{n}", n)
        self.layout_combo.setCurrentIndex(1)
        self.layout_combo.currentIndexChanged.connect(self.rebuild_grid)
        bar.addWidget(self.layout_combo)

        bar.addWidget(QtWidgets.QLabel("Stream:"))
        self.stream_combo = QtWidgets.QComboBox()
        self.stream_combo.addItem("Sub Stream (smooth)", 1)
        self.stream_combo.addItem("Main Stream (HD)", 0)
        bar.addWidget(self.stream_combo)

        btn_stop = new_button("Stop Selected")
        btn_stop_all = new_button("Stop All", "danger")
        btn_stop.clicked.connect(self.stop_selected)
        btn_stop_all.clicked.connect(self.stop_all)
        bar.addStretch()
        bar.addWidget(btn_stop)
        bar.addWidget(btn_stop_all)
        right.addLayout(bar)

        self.grid_widget = QtWidgets.QWidget()
        self.grid = QtWidgets.QGridLayout(self.grid_widget)
        self.grid.setSpacing(4)
        self.grid.setContentsMargins(0, 0, 0, 0)
        right.addWidget(self.grid_widget, 1)
        root.addLayout(right, 1)

        self.rebuild_grid()
        self.refresh_tree()

    def refresh_tree(self):
        self.tree.clear()
        for i, dev in enumerate(self.main.devices):
            parent = QtWidgets.QTreeWidgetItem([f"🖥  {dev['name']}"])
            parent.setData(0, QtCore.Qt.UserRole, ("device", i))
            for ch in range(1, dev["channels"] + 1):
                child = QtWidgets.QTreeWidgetItem([f"📹  Channel {ch}"])
                child.setData(0, QtCore.Qt.UserRole, ("channel", i, ch))
                parent.addChild(child)
            self.tree.addTopLevelItem(parent)
            parent.setExpanded(True)

    def rebuild_grid(self):
        for c in self.cells:
            c.release()
            self.grid.removeWidget(c)
            c.deleteLater()
        self.cells = []
        self.selected = None
        n = self.layout_combo.currentData()
        for r in range(n):
            for c in range(n):
                cell = VideoCell()
                cell.clicked.connect(self.select_cell)
                self.grid.addWidget(cell, r, c)
                self.cells.append(cell)
        self.select_cell(self.cells[0])

    def select_cell(self, cell):
        if self.selected:
            self.selected.set_selected(False)
        self.selected = cell
        cell.set_selected(True)

    def on_double_click(self, item, _col):
        data = item.data(0, QtCore.Qt.UserRole)
        if not data:
            return
        if data[0] == "channel":
            self.play_channel(data[1], data[2])
        elif data[0] == "device":
            dev = self.main.devices[data[1]]
            idx = self.cells.index(self.selected) if self.selected else 0
            for ch in range(1, dev["channels"] + 1):
                if idx >= len(self.cells):
                    break
                self.select_cell(self.cells[idx])
                self.play_channel(data[1], ch, advance=False)
                idx += 1

    def play_channel(self, dev_index, channel, advance=True):
        dev = self.main.devices[dev_index]
        if not self.selected:
            return
        url = live_url(dev, channel, self.stream_combo.currentData())
        self.selected.play(url, f"{dev['name']} - CH{channel}")
        if advance:
            idx = self.cells.index(self.selected)
            if idx + 1 < len(self.cells):
                self.select_cell(self.cells[idx + 1])

    def stop_selected(self):
        if self.selected:
            self.selected.stop()

    def stop_all(self):
        for c in self.cells:
            c.stop()

    def delete_device(self):
        item = self.tree.currentItem()
        if not item:
            return
        data = item.data(0, QtCore.Qt.UserRole)
        if data:
            self.main.delete_device(data[1])

    def shutdown(self):
        for c in self.cells:
            c.release()


# ------------------------------------------------------------------
# Playback tab
# ------------------------------------------------------------------
class PlaybackTab(QtWidgets.QWidget):
    def __init__(self, main):
        super().__init__()
        self.main = main
        self.play_start_dt = None
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(4)

        self.dev_combo = QtWidgets.QComboBox()
        self.dev_combo.setMinimumWidth(160)
        self.ch_spin = QtWidgets.QSpinBox()
        self.ch_spin.setRange(1, 64)
        self.date_edit = QtWidgets.QDateEdit(QtCore.QDate.currentDate())
        self.date_edit.setCalendarPopup(True)
        self.date_edit.setDisplayFormat("yyyy-MM-dd")
        self.start_edit = QtWidgets.QTimeEdit(QtCore.QTime(0, 0, 0))
        self.end_edit = QtWidgets.QTimeEdit(QtCore.QTime(23, 59, 59))
        for t in (self.start_edit, self.end_edit):
            t.setDisplayFormat("HH:mm:ss")

        src_grid = make_grid([("Device:", self.dev_combo), ("Channel:", self.ch_spin),
                              ("Date:", self.date_edit), ("From:", self.start_edit),
                              ("To:", self.end_edit)], per_row=5)
        root.addWidget(make_group("Recording Source", src_grid))

        btns = QtWidgets.QHBoxLayout()
        self.btn_play = new_button("▶  Play", "primary")
        self.btn_pause = new_button("⏸  Pause / Resume")
        self.btn_stop = new_button("⏹  Stop", "danger")
        self.btn_play.clicked.connect(self.play)
        self.btn_pause.clicked.connect(lambda: self.video.toggle_pause())
        self.btn_stop.clicked.connect(lambda: self.video.stop())
        for b in (self.btn_play, self.btn_pause, self.btn_stop):
            btns.addWidget(b)
        btns.addStretch()
        self.pos_label = QtWidgets.QLabel("Video time: --")
        self.pos_label.setObjectName("counter")
        btns.addWidget(self.pos_label)
        root.addLayout(btns)

        self.save_dir = os.path.join(os.path.expanduser("~"), "Pictures", "PizzaCaptures")

        self.pizza_name = QtWidgets.QLineEdit()
        self.pizza_name.setPlaceholderText("Pizza name (e.g. pizza1)")

        self.count_spin = QtWidgets.QSpinBox()
        self.count_spin.setRange(1, 20)
        self.count_spin.setValue(10)

        self.interval_spin = QtWidgets.QSpinBox()
        self.interval_spin.setRange(100, 5000)
        self.interval_spin.setSingleStep(100)
        self.interval_spin.setValue(500)
        self.interval_spin.setSuffix(" ms")

        btn_folder = new_button("Save Folder...")
        btn_folder.clicked.connect(self.choose_folder)
        self.btn_snap = new_button("📷  Snapshot (1 picture)")
        self.btn_snap.clicked.connect(self.take_single)
        self.btn_burst = new_button("Capture Burst", "primary")
        self.btn_burst.clicked.connect(self.start_burst)

        cap = make_grid([("Pizza:", self.pizza_name), ("Pictures:", self.count_spin),
                         ("Gap:", self.interval_spin)], per_row=3)
        cap_btns = QtWidgets.QHBoxLayout()
        cap_btns.addWidget(self.btn_snap)
        cap_btns.addWidget(self.btn_burst)
        cap_btns.addWidget(btn_folder)
        cap_btns.addStretch()
        cap_box = QtWidgets.QVBoxLayout()
        cap_box.addLayout(cap)
        cap_box.addLayout(cap_btns)
        self.cap_status = QtWidgets.QLabel(f"Save folder: {self.save_dir}")
        self.cap_status.setObjectName("pathinfo")
        cap_box.addWidget(self.cap_status)
        root.addWidget(make_group("Capture Pictures", cap_box))

        self.video = VideoCell()
        root.addWidget(self.video, 1)

        self.burst_timer = QtCore.QTimer(self)
        self.burst_timer.timeout.connect(self._burst_tick)
        self.burst_left = 0
        self.burst_total = 0
        self.burst_dir = ""
        self.burst_name = ""

        self.pos_timer = QtCore.QTimer(self)
        self.pos_timer.timeout.connect(self._update_pos)
        self.pos_timer.start(500)

        self.refresh_devices()

    def refresh_devices(self):
        self.dev_combo.clear()
        for i, dev in enumerate(self.main.devices):
            self.dev_combo.addItem(dev["name"], i)

    def play(self):
        if self.dev_combo.currentIndex() < 0:
            QtWidgets.QMessageBox.information(self, APP_TITLE, "Please add a device first.")
            return
        dev = self.main.devices[self.dev_combo.currentData()]
        d = self.date_edit.date().toString("yyyy_MM_dd")
        start = f"{d}_{self.start_edit.time().toString('HH_mm_ss')}"
        end = f"{d}_{self.end_edit.time().toString('HH_mm_ss')}"
        ch = self.ch_spin.value()
        url = playback_url(dev, ch, start, end)
        self.play_start_dt = datetime.combine(self.date_edit.date().toPyDate(),
                                              self.start_edit.time().toPyTime())
        self.pos_label.setText("Video time: --")
        self.video.play(url, f"{dev['name']} - CH{ch} Playback")

    def _video_dt(self):
        if self.play_start_dt is None:
            return None
        ms = self.video.player.get_time()
        if ms is None or ms < 0:
            return None
        return self.play_start_dt + timedelta(milliseconds=ms)

    def _update_pos(self):
        dt = self._video_dt()
        if dt is None or not self.video.player.is_playing():
            return
        self.pos_label.setText(f"Video time: {dt.strftime('%Y-%m-%d %H:%M:%S')}")

    def _stamp(self):
        dt = self._video_dt() or datetime.now()
        return dt.strftime("%Y%m%d_%H%M%S")

    def _safe_name(self):
        name = self.pizza_name.text().strip() or "pizza"
        return "".join(c if c.isalnum() or c in "-_" else "_" for c in name)

    def _video_is_active(self):
        if not self.video.player.is_playing():
            QtWidgets.QMessageBox.information(
                self, APP_TITLE, "Start playback first, then take a picture.")
            return False
        return True

    def choose_folder(self):
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Choose folder to save pictures", self.save_dir)
        if folder:
            self.save_dir = folder
            self.cap_status.setText(f"Save folder: {self.save_dir}")

    def take_single(self):
        if not self._video_is_active():
            return
        os.makedirs(self.save_dir, exist_ok=True)
        stamp = self._stamp()
        path = os.path.join(self.save_dir, f"{self._safe_name()}_{stamp}.png")
        ok = self.video.snapshot(path)
        self.cap_status.setText(f"Saved: {path}" if ok else "Could not save the picture.")

    def start_burst(self):
        if self.burst_timer.isActive():
            return
        if not self._video_is_active():
            return
        self.burst_name = self._safe_name()
        session = f"{self.burst_name}_{self._stamp()}"
        self.burst_dir = os.path.join(self.save_dir, session)
        os.makedirs(self.burst_dir, exist_ok=True)
        self.burst_total = self.count_spin.value()
        self.burst_left = self.burst_total
        self.btn_burst.setEnabled(False)
        self.btn_snap.setEnabled(False)
        self.burst_timer.start(self.interval_spin.value())
        self._burst_tick()

    def _burst_tick(self):
        if self.burst_left <= 0:
            self.burst_timer.stop()
            self.btn_burst.setEnabled(True)
            self.btn_snap.setEnabled(True)
            self.cap_status.setText(
                f"Done! {self.burst_total} pictures saved to: {self.burst_dir}")
            return
        number = self.burst_total - self.burst_left + 1
        path = os.path.join(self.burst_dir, f"{self.burst_name}_{number:02d}.png")
        self.video.snapshot(path)
        self.burst_left -= 1
        self.cap_status.setText(f"Capturing {number}/{self.burst_total} ...")

    def shutdown(self):
        self.burst_timer.stop()
        self.pos_timer.stop()
        self.video.release()


# ------------------------------------------------------------------
# Image canvas: shows a frame + lets you draw ROI polygons (normalized 0..1 coordinates)
# ------------------------------------------------------------------
class ROICanvas(QtWidgets.QWidget):
    roi_changed = QtCore.pyqtSignal()

    def __init__(self):
        super().__init__()
        self.image = None
        self.polys = []
        self.current = []
        self.draw_mode = False
        self.mouse_pos = None
        self.setMinimumSize(320, 180)
        self.setMouseTracking(True)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)

    def set_image(self, img):
        self.image = img
        self.update()

    def set_draw_mode(self, on):
        self.draw_mode = on
        if not on:
            self.current = []
        self.setCursor(QtCore.Qt.CrossCursor if on else QtCore.Qt.ArrowCursor)
        self.update()

    def _img_rect(self):
        if self.image is None:
            return QtCore.QRectF()
        w, h = self.image.width(), self.image.height()
        s = min(self.width() / w, self.height() / h)
        tw, th = w * s, h * s
        return QtCore.QRectF((self.width() - tw) / 2, (self.height() - th) / 2, tw, th)

    def _to_norm(self, pos):
        r = self._img_rect()
        if r.isEmpty():
            return None
        x = min(1.0, max(0.0, (pos.x() - r.x()) / r.width()))
        y = min(1.0, max(0.0, (pos.y() - r.y()) / r.height()))
        return (x, y)

    def _to_px(self, p):
        r = self._img_rect()
        return QtCore.QPointF(r.x() + p[0] * r.width(), r.y() + p[1] * r.height())

    def finish_polygon(self):
        if len(self.current) >= 3:
            self.polys.append(self.current)
            self.current = []
            self.roi_changed.emit()
        self.update()

    def undo(self):
        if self.current:
            self.current.pop()
        elif self.polys:
            self.polys.pop()
            self.roi_changed.emit()
        self.update()

    def clear_all(self):
        self.polys = []
        self.current = []
        self.roi_changed.emit()
        self.update()

    def mousePressEvent(self, event):
        if not self.draw_mode:
            return
        if event.button() == QtCore.Qt.LeftButton:
            pt = self._to_norm(event.pos())
            if pt:
                self.current.append(pt)
                self.update()
        elif event.button() == QtCore.Qt.RightButton:
            self.finish_polygon()

    def mouseMoveEvent(self, event):
        self.mouse_pos = event.pos()
        if self.draw_mode and self.current:
            self.update()

    def paintEvent(self, _event):
        p = QtGui.QPainter(self)
        p.fillRect(self.rect(), QtGui.QColor("black"))
        if self.image is None:
            p.setPen(QtGui.QColor("#556073"))
            p.drawText(self.rect(), QtCore.Qt.AlignCenter,
                       "Click 'Load Frame' first (to draw an ROI) or press Start")
            return
        p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
        p.drawImage(self._img_rect(), self.image)
        p.setRenderHint(QtGui.QPainter.Antialiasing)

        for i, poly in enumerate(self.polys):
            pts = [self._to_px(q) for q in poly]
            p.setPen(QtGui.QPen(QtGui.QColor(0, 255, 255), 2))
            p.setBrush(QtGui.QColor(0, 255, 255, 50))
            p.drawPolygon(QtGui.QPolygonF(pts))
            p.setPen(QtGui.QColor(0, 255, 255))
            p.drawText(pts[0] + QtCore.QPointF(6, -6), f"ROI {i + 1}")

        if self.current:
            pts = [self._to_px(q) for q in self.current]
            p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 0), 2))
            p.setBrush(QtCore.Qt.NoBrush)
            p.drawPolyline(QtGui.QPolygonF(pts))
            if self.draw_mode and self.mouse_pos is not None:
                p.drawLine(pts[-1], QtCore.QPointF(self.mouse_pos))
            p.setBrush(QtGui.QColor(255, 255, 0))
            for pt in pts:
                p.drawEllipse(pt, 4, 4)


# ------------------------------------------------------------------
# Grabs one frame for drawing ROIs (in a thread so the UI does not freeze)
# ------------------------------------------------------------------
class FrameGrabber(QtCore.QThread):
    got = QtCore.pyqtSignal(QtGui.QImage)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, url):
        super().__init__()
        self.url = url

    def run(self):
        try:
            import cv2
        except ImportError:
            self.failed.emit("opencv-python is not installed.")
            return
        cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            self.failed.emit("Could not connect to the stream. Check IP, password, port and date/time.")
            return
        frame = None
        for _ in range(5):
            ok, frm = cap.read()
            if ok:
                frame = frm
        cap.release()
        if frame is None:
            self.failed.emit("No frame received.")
            return
        h, w = frame.shape[:2]
        if w > 960:
            frame = cv2.resize(frame, (960, int(h * 960 / w)))
            h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.got.emit(QtGui.QImage(rgb.data, w, h, 3 * w, QtGui.QImage.Format_RGB888).copy())


# ------------------------------------------------------------------
# Auto Pizza detection worker (background thread)
# Seek (playback only): the stream is reopened with a new starttime.
# Pause/Resume: both video and detection stop while paused.
# ------------------------------------------------------------------
class AutoCaptureWorker(QtCore.QThread):
    frame_ready = QtCore.pyqtSignal(QtGui.QImage)
    status = QtCore.pyqtSignal(str)
    counter = QtCore.pyqtSignal(int, int)
    position = QtCore.pyqtSignal(str)

    def __init__(self, url, cfg, rois=None):
        super().__init__()
        self.url = url
        self.cfg = cfg
        self.rois = rois or []
        self._running = True
        self._seek_lock = threading.Lock()
        self._seek_delta = 0.0
        self._paused = threading.Event()

    def stop(self):
        self._running = False
        self._paused.clear()

    def pause(self):
        self._paused.set()

    def resume(self):
        self._paused.clear()

    def seek(self, secs):
        """Positive = forward, negative = backward (seconds)."""
        with self._seek_lock:
            self._seek_delta += secs

    def set_rois(self, rois):
        self.rois = rois

    def _emit_preview(self, cv2, frame, shared):
        show = frame.copy()
        box = shared["box"]
        if shared["present"] and box:
            x1, y1, x2, y2 = box[1]
            cv2.rectangle(show, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cv2.putText(show, f"pizza {box[0]:.2f}", (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        ts = shared.get("ts")
        if ts:
            cv2.putText(show, ts, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5)
            cv2.putText(show, ts, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        h, w = show.shape[:2]
        if w > 960:
            show = cv2.resize(show, (960, int(h * 960 / w)))
            h, w = show.shape[:2]
        rgb = cv2.cvtColor(show, cv2.COLOR_BGR2RGB)
        img = QtGui.QImage(rgb.data, w, h, 3 * w, QtGui.QImage.Format_RGB888).copy()
        self.frame_ready.emit(img)

    def run(self):
        try:
            import cv2
            import numpy as np
            from ultralytics import YOLO
        except ImportError as e:
            self.status.emit(f"ERROR: Library is not installed ({e}). "
                             f"Run in a terminal: pip install ultralytics opencv-python")
            return

        model_path = self.cfg.get("model_path") or MODEL_PATH
        if not os.path.isfile(model_path):
            self.status.emit(f"Model file not found: {model_path}. Using the default model.")
            model_path = FALLBACK_MODEL

        try:
            self.status.emit(f"Loading AI model: {model_path}")
            model = YOLO(model_path)
        except Exception as e:
            self.status.emit(f"ERROR: Could not load the model: {e}")
            return

        names = model.names
        pizza_ids = [k for k, v in names.items() if "pizza" in str(v).lower()]
        if not pizza_ids and len(names) == 1:
            pizza_ids = list(names.keys())
        if not pizza_ids:
            self.status.emit(f"ERROR: No 'pizza' class found in the model. Classes: {list(names.values())}")
            return

        cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            self.status.emit("ERROR: Could not connect to the stream. Check IP, password, port and date/time.")
            return

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps < 1 or fps > 120:
            fps = 25.0

        conf = self.cfg["conf"]
        every_n = max(1, self.cfg["every_n"])
        imgsz = self.cfg["imgsz"]
        base_dir = self.cfg["save_dir"]
        is_playback = self.cfg["block"]
        save_gap = float(self.cfg.get("gap", SAVE_GAP))
        roi_filter = bool(self.cfg.get("roi_filter", False))

        start_dt = self.cfg.get("start_dt")
        end_dt = self.cfg.get("end_dt")
        url_for = self.cfg.get("url_for")
        can_seek = bool(is_playback and start_dt and end_dt and url_for)

        cond = threading.Condition()
        latest = {"idx": 0, "frame": None, "eof": False, "epoch": 0, "t": 0.0, "dt": None}
        shared = {"present": False, "box": None, "ts": ""}

        def reader():
            nonlocal cap
            clock = VideoClock(cv2, fps)
            t0 = None
            idx = 0
            last_emit = 0.0
            was_paused = False
            seg_start = start_dt
            while self._running:
                if can_seek:
                    with self._seek_lock:
                        delta = self._seek_delta
                        self._seek_delta = 0.0
                    if delta:
                        cur = seg_start + timedelta(seconds=clock.last)
                        new = cur + timedelta(seconds=delta)
                        new = max(start_dt, min(new, end_dt - timedelta(seconds=2)))
                        self.status.emit(f"Seeking to {new.strftime('%H:%M:%S')}...")
                        with cond:
                            latest["frame"] = None
                            latest["epoch"] += 1
                        try:
                            cap.release()
                        except Exception:
                            pass
                        newcap = cv2.VideoCapture(url_for(new), cv2.CAP_FFMPEG)
                        if not newcap.isOpened():
                            self.status.emit("ERROR: Stream did not open after seeking.")
                            break
                        cap = newcap
                        seg_start = new
                        clock.reset()
                        t0 = None
                        continue

                if self._paused.is_set():
                    was_paused = True
                    if is_playback:
                        time.sleep(0.1)
                    else:
                        ok, _ = cap.read()
                        if not ok:
                            break
                    continue
                if was_paused:
                    was_paused = False
                    if is_playback and t0 is not None:
                        t0 = time.time() - clock.last

                ok, frm = cap.read()
                if not ok:
                    break
                idx += 1
                seg_t = clock.tick(cap)
                now = time.time()
                if t0 is None:
                    t0 = now - seg_t
                if is_playback:
                    ahead = seg_t - (now - t0)
                    if ahead > 0.05:
                        time.sleep(min(ahead, 0.5))
                    elif ahead < -2.0:
                        t0 = now - seg_t
                    frame_dt = seg_start + timedelta(seconds=seg_t)
                    vt = ((seg_start - start_dt).total_seconds() + seg_t) if start_dt else seg_t
                else:
                    frame_dt = datetime.now()
                    vt = time.time()
                with cond:
                    latest["idx"] = idx
                    latest["frame"] = frm
                    latest["t"] = vt
                    latest["dt"] = frame_dt
                    cond.notify_all()
                now = time.time()
                if now - last_emit >= PREVIEW_INTERVAL:
                    last_emit = now
                    shared["ts"] = frame_dt.strftime("%Y-%m-%d %H:%M:%S")
                    self._emit_preview(cv2, frm, shared)
                    if can_seek:
                        self.position.emit(shared["ts"])
            with cond:
                latest["eof"] = True
                cond.notify_all()

        reader_thread = threading.Thread(target=reader, daemon=True)
        reader_thread.start()

        last_det = 0
        det_gap = every_n
        n_det = 0
        last_hit = -10 ** 9
        last_present_t = -10 ** 9
        last_box = None
        last_save_t = -10 ** 9
        active = False
        pizza_no = 0
        saved = 0
        total = 0
        folder = base_dir
        last_counter = 0.0
        stream_ended = False
        seen_epoch = 0
        t_start = time.time()

        self.status.emit("Detection started. Waiting for a pizza...")
        if roi_filter and not any(len(poly) >= 3 for poly in self.rois):
            self.status.emit("NOTE: ROI filter is on but no ROI is drawn yet. Pizzas are detected in the whole frame.")

        while self._running:
            target = last_det + every_n
            with cond:
                cond.wait_for(
                    lambda: (not self._running) or latest["eof"] or
                            (latest["frame"] is not None and latest["idx"] >= target),
                    timeout=1.0)
                if not self._running:
                    break
                idx = latest["idx"]
                frame = latest["frame"]
                eof = latest["eof"]
                epoch = latest["epoch"]
                t = latest["t"]
                frame_dt = latest["dt"]

            if frame is None or idx < target:
                if eof:
                    stream_ended = True
                    break
                continue

            if epoch != seen_epoch:
                seen_epoch = epoch
                if active:
                    active = False
                    self.status.emit(f"Pizza #{pizza_no}: ended by seek, {saved} frames saved.")
                last_hit = -10 ** 9
                last_present_t = -10 ** 9
                last_save_t = -10 ** 9
                last_box = None
                last_det = 0
                det_gap = every_n
                shared["present"] = False
                shared["box"] = None

            if last_det:
                det_gap = max(1, idx - last_det)
            last_det = idx

            res = model.predict(frame, conf=conf, classes=pizza_ids,
                                imgsz=imgsz, verbose=False)[0]
            n_det += 1

            H, W = frame.shape[:2]
            polys = [np.array([[int(x * W), int(y * H)] for x, y in poly], np.int32)
                     for poly in self.rois if len(poly) >= 3]
            use_filter = roi_filter and bool(polys)

            best = None
            for b in res.boxes:
                c = float(b.conf[0])
                x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
                if use_filter:
                    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                    inside = False
                    for pl in polys:
                        if cv2.pointPolygonTest(pl, (cx, cy), False) >= 0:
                            inside = True
                            break
                    if not inside:
                        continue
                if best is None or c > best[0]:
                    best = (c, (x1, y1, x2, y2))
            if best:
                last_hit = idx
                last_box = best

            hold = HOLD_FRAMES + det_gap - 1
            present = (idx - last_hit) <= hold
            shared["present"] = present
            shared["box"] = last_box

            vtxt = frame_dt.strftime("%H:%M:%S") if frame_dt else ""

            if present:
                last_present_t = t
                if not active:
                    active = True
                    pizza_no += 1
                    saved = 0
                    os.makedirs(folder, exist_ok=True)
                    self.status.emit(f"Pizza #{pizza_no} detected at {vtxt}. Saving pictures...")
                    last_save_t = -10 ** 9

                if (t - last_save_t) >= save_gap:
                    last_save_t = t
                    saved += 1
                    total += 1
                    ts = frame_dt.strftime("%Y%m%d_%H%M%S") if frame_dt else \
                        datetime.now().strftime("%Y%m%d_%H%M%S")
                    path = os.path.join(folder, f"pizza_{pizza_no:03d}_{ts}_{saved:03d}.jpg")
                    cv2.imwrite(path, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    self.status.emit(f"Pizza #{pizza_no}: picture {saved} saved ({vtxt})")

            elif active and (t - last_present_t) > GONE_AFTER:
                active = False
                self.status.emit(f"Pizza #{pizza_no} finished at {vtxt}: {saved} frames saved. "
                                 f"Waiting for the next pizza...")

            now = time.time()
            if now - last_counter >= 0.2:
                last_counter = now
                self.counter.emit(pizza_no, total)

        self._running = False
        reader_thread.join(timeout=2.0)
        if not reader_thread.is_alive():
            cap.release()
        self.counter.emit(pizza_no, total)
        if stream_ended:
            self.status.emit("Stream ended or the connection was lost.")
        if active:
            self.status.emit(f"Pizza #{pizza_no}: {saved} frames saved.")
        elapsed = max(0.001, time.time() - t_start)
        self.status.emit(f"Stopped. Total {pizza_no} pizzas, {total} frames saved. "
                         f"(Detection speed: {n_det / elapsed:.1f} fps)")


# ------------------------------------------------------------------
# Auto Pizza tab
# ------------------------------------------------------------------
class AutoTab(QtWidgets.QWidget):
    def __init__(self, main):
        super().__init__()
        self.main = main
        self.worker = None
        self.grabber = None
        self.save_dir = os.path.join(os.path.expanduser("~"), "Pictures", "PizzaAuto")
        self.model_path = MODEL_PATH
        self.all_rois = load_rois()

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(4)

        self.dev_combo = QtWidgets.QComboBox()
        self.dev_combo.setMinimumWidth(160)
        self.ch_spin = QtWidgets.QSpinBox()
        self.ch_spin.setRange(1, 64)
        self.source_combo = QtWidgets.QComboBox()
        self.source_combo.addItem("Playback (old recording)", "playback")
        self.source_combo.addItem("Live", "live")
        self.source_combo.currentIndexChanged.connect(self._source_changed)
        self.date_edit = QtWidgets.QDateEdit(QtCore.QDate.currentDate())
        self.date_edit.setCalendarPopup(True)
        self.date_edit.setDisplayFormat("yyyy-MM-dd")
        self.start_edit = QtWidgets.QTimeEdit(QtCore.QTime(0, 0, 0))
        self.end_edit = QtWidgets.QTimeEdit(QtCore.QTime(23, 59, 59))
        for t in (self.start_edit, self.end_edit):
            t.setDisplayFormat("HH:mm:ss")
        root.addWidget(make_group("Source", make_grid([
            ("Device:", self.dev_combo), ("Channel:", self.ch_spin), ("Source:", self.source_combo),
            ("Date:", self.date_edit), ("From:", self.start_edit), ("To:", self.end_edit)], per_row=6)))

        self.conf_spin = QtWidgets.QDoubleSpinBox()
        self.conf_spin.setRange(0.10, 0.95)
        self.conf_spin.setSingleStep(0.05)
        self.conf_spin.setValue(0.40)
        self.every_spin = QtWidgets.QSpinBox()
        self.every_spin.setRange(1, 10)
        self.every_spin.setValue(1)
        self.gap_spin = QtWidgets.QSpinBox()
        self.gap_spin.setRange(1, 600)
        self.gap_spin.setValue(SAVE_GAP)
        self.gap_spin.setSuffix(" sec")
        self.size_combo = QtWidgets.QComboBox()
        self.size_combo.addItem("Accurate (640)", 640)
        self.size_combo.addItem("Balanced (480)", 480)
        self.size_combo.addItem("Fast (320)", 320)
        btn_folder = new_button("📁  Save Folder...")
        btn_folder.clicked.connect(self.choose_folder)
        btn_model = new_button("🧠  Model (.pt)...")
        btn_model.clicked.connect(self.choose_model)
        det_box = QtWidgets.QVBoxLayout()
        det_box.addLayout(make_grid([
            ("Sensitivity (confidence):", self.conf_spin), ("Detect every Nth frame:", self.every_spin),
            ("Picture gap:", self.gap_spin), ("Detection size:", self.size_combo)], per_row=4))
        det_btns = QtWidgets.QHBoxLayout()
        det_btns.addWidget(btn_model)
        det_btns.addWidget(btn_folder)
        det_btns.addStretch()
        det_box.addLayout(det_btns)
        root.addWidget(make_group("Detection Settings", det_box))

        self.btn_frame = new_button("Load Frame", tip="Grab one frame so you can draw an ROI on it")
        self.btn_draw = new_button("✏  Draw ROI", tip="Left click = add point, Right click = close polygon")
        self.btn_draw.setCheckable(True)
        self.btn_finish = new_button("Finish ROI")
        self.btn_undo = new_button("Undo")
        self.btn_clear = new_button("Clear ROI", "danger")
        self.roi_filter = QtWidgets.QCheckBox("Save only inside ROI")
        self.roi_filter.setChecked(True)
        roi_row = QtWidgets.QHBoxLayout()
        roi_row.setSpacing(6)
        for b in (self.btn_frame, self.btn_draw, self.btn_finish, self.btn_undo, self.btn_clear):
            roi_row.addWidget(b)
        roi_row.addSpacing(14)
        roi_row.addWidget(self.roi_filter)
        roi_row.addStretch()
        root.addWidget(make_group("ROI", roi_row))

        self.btn_start = new_button("▶  Start Auto Capture", "primary")
        self.btn_pause = new_button("⏸ Pause")
        self.btn_stop = new_button("⏹  Stop", "danger")
        self.btn_pause.setEnabled(False)
        self.btn_stop.setEnabled(False)
        self.btn_start.clicked.connect(self.start)
        self.btn_pause.clicked.connect(self.toggle_pause)
        self.btn_stop.clicked.connect(self.stop)

        self.btn_back = new_button("⏪ Back", tip="Jump backward (Ctrl+Left)")
        self.btn_fwd = new_button("Forward ⏩", tip="Jump forward (Ctrl+Right)")
        self.seek_spin = QtWidgets.QSpinBox()
        self.seek_spin.setRange(1, 600)
        self.seek_spin.setValue(10)
        self.seek_spin.setSuffix(" sec")
        self.pos_label = QtWidgets.QLabel("Video time: --")
        self.btn_back.setEnabled(False)
        self.btn_fwd.setEnabled(False)
        self.btn_back.clicked.connect(lambda: self.seek(-1))
        self.btn_fwd.clicked.connect(lambda: self.seek(1))
        QtWidgets.QShortcut(QtGui.QKeySequence("Ctrl+Left"), self, activated=lambda: self.seek(-1))
        QtWidgets.QShortcut(QtGui.QKeySequence("Ctrl+Right"), self, activated=lambda: self.seek(1))

        self.count_label = QtWidgets.QLabel("Pizzas: 0  |  Frames saved: 0")
        self.count_label.setObjectName("counter")

        ctl = QtWidgets.QHBoxLayout()
        ctl.setSpacing(8)
        for w in (self.btn_start, self.btn_pause, self.btn_stop):
            ctl.addWidget(w)
        ctl.addSpacing(16)
        for w in (self.btn_back, self.seek_spin, self.btn_fwd, self.pos_label):
            ctl.addWidget(w)
        ctl.addStretch()
        ctl.addWidget(self.count_label)
        root.addWidget(make_group("Controls", ctl))

        self.folder_label = QtWidgets.QLabel(f"Save folder: {self.save_dir}")
        self.folder_label.setObjectName("pathinfo")
        self.model_label = QtWidgets.QLabel(f"Model: {self.model_path}")
        self.model_label.setObjectName("pathinfo")
        root.addWidget(self.folder_label)
        root.addWidget(self.model_label)

        self.canvas = ROICanvas()
        root.addWidget(self.canvas, 1)

        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(44)
        root.addWidget(self.log)

        self.btn_frame.clicked.connect(self.load_frame)
        self.btn_draw.toggled.connect(self.canvas.set_draw_mode)
        self.btn_finish.clicked.connect(self.canvas.finish_polygon)
        self.btn_undo.clicked.connect(self.canvas.undo)
        self.btn_clear.clicked.connect(self.canvas.clear_all)
        self.canvas.roi_changed.connect(self._roi_changed)

        self.refresh_devices()
        self._source_changed()
        self.dev_combo.currentIndexChanged.connect(self._load_roi)
        self.ch_spin.valueChanged.connect(self._load_roi)
        self._load_roi()

    def refresh_devices(self):
        self.dev_combo.clear()
        for i, dev in enumerate(self.main.devices):
            self.dev_combo.addItem(dev["name"], i)

    def _source_changed(self):
        is_pb = self.source_combo.currentData() == "playback"
        for w in (self.date_edit, self.start_edit, self.end_edit):
            w.setEnabled(is_pb)

    def _roi_key(self):
        if self.dev_combo.currentIndex() < 0:
            return None
        dev = self.main.devices[self.dev_combo.currentData()]
        return f"auto|{dev['name']}|ch{self.ch_spin.value()}"

    def _load_roi(self):
        key = self._roi_key()
        saved = self.all_rois.get(key, []) if key else []
        self.canvas.polys = [[tuple(p) for p in poly] for poly in saved]
        self.canvas.current = []
        self.canvas.update()

    def _roi_changed(self):
        key = self._roi_key()
        if key:
            self.all_rois[key] = [[list(p) for p in poly] for poly in self.canvas.polys]
            try:
                save_rois(self.all_rois)
            except Exception as e:
                self.add_log(f"Could not save ROI: {e}")
        if self.worker and self.worker.isRunning():
            self.worker.set_rois([list(poly) for poly in self.canvas.polys])

    def _build_url(self):
        dev = self.main.devices[self.dev_combo.currentData()]
        ch = self.ch_spin.value()
        if self.source_combo.currentData() == "live":
            return live_url(dev, ch, 0)
        d = self.date_edit.date().toString("yyyy_MM_dd")
        start = f"{d}_{self.start_edit.time().toString('HH_mm_ss')}"
        end = f"{d}_{self.end_edit.time().toString('HH_mm_ss')}"
        return playback_url(dev, ch, start, end)

    def load_frame(self):
        if self.dev_combo.currentIndex() < 0:
            QtWidgets.QMessageBox.information(self, APP_TITLE, "Please add a device first.")
            return
        if self.worker and self.worker.isRunning():
            QtWidgets.QMessageBox.information(self, APP_TITLE, "Auto capture is running. Please stop it first.")
            return
        if self.grabber and self.grabber.isRunning():
            return
        self.add_log("Loading frame...")
        self.grabber = FrameGrabber(self._build_url())
        self.grabber.got.connect(self.canvas.set_image)
        self.grabber.got.connect(lambda _img: self.add_log("Frame loaded. Press 'Draw ROI' and click to add points."))
        self.grabber.failed.connect(self.add_log)
        self.grabber.start()

    def choose_folder(self):
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Choose folder to save pictures", self.save_dir)
        if folder:
            self.save_dir = folder
            self.folder_label.setText(f"Save folder: {self.save_dir}")

    def choose_model(self):
        start_dir = os.path.dirname(self.model_path) if self.model_path else ""
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Choose YOLO model", start_dir, "YOLO model (*.pt)")
        if path:
            self.model_path = path
            self.model_label.setText(f"Model: {self.model_path}")

    def start(self):
        if self.dev_combo.currentIndex() < 0:
            QtWidgets.QMessageBox.information(self, APP_TITLE, "Please add a device first.")
            return
        dev = self.main.devices[self.dev_combo.currentData()]
        ch = self.ch_spin.value()
        is_live = self.source_combo.currentData() == "live"
        start_dt = end_dt = url_for = None
        if is_live:
            url = live_url(dev, ch, 0)
        else:
            day = self.date_edit.date().toPyDate()
            start_dt = datetime.combine(day, self.start_edit.time().toPyTime())
            end_dt = datetime.combine(day, self.end_edit.time().toPyTime())
            fmt = lambda dt: dt.strftime("%Y_%m_%d_%H_%M_%S")
            url_for = lambda s: playback_url(dev, ch, fmt(s), fmt(end_dt))
            url = url_for(start_dt)

        os.makedirs(self.save_dir, exist_ok=True)
        cfg = {
            "conf": self.conf_spin.value(),
            "every_n": self.every_spin.value(),
            "gap": self.gap_spin.value(),
            "imgsz": self.size_combo.currentData(),
            "save_dir": self.save_dir,
            "block": not is_live,
            "model_path": self.model_path,
            "start_dt": start_dt,
            "end_dt": end_dt,
            "url_for": url_for,
            "roi_filter": self.roi_filter.isChecked(),
        }
        self.btn_draw.setChecked(False)
        self.log.clear()
        self.count_label.setText("Pizzas: 0  |  Frames saved: 0")
        self.pos_label.setText("Video time: --")
        self.worker = AutoCaptureWorker(url, cfg, [list(p) for p in self.canvas.polys])
        self.worker.frame_ready.connect(self.show_frame)
        self.worker.status.connect(self.add_log)
        self.worker.counter.connect(self.update_counter)
        self.worker.position.connect(lambda t: self.pos_label.setText(f"Video time: {t}"))
        self.worker.finished.connect(self._worker_done)
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.btn_pause.setEnabled(True)
        self.btn_pause.setText("⏸ Pause")
        self.btn_back.setEnabled(not is_live)
        self.btn_fwd.setEnabled(not is_live)
        self.worker.start()

    def toggle_pause(self):
        if not (self.worker and self.worker.isRunning()):
            return
        if self.btn_pause.text().startswith("⏸"):
            self.worker.pause()
            self.btn_pause.setText("▶ Resume")
            self.add_log("Paused.")
        else:
            self.worker.resume()
            self.btn_pause.setText("⏸ Pause")
            self.add_log("Resumed.")

    def stop(self):
        if self.worker:
            self.worker.stop()
            self.btn_stop.setEnabled(False)
            self.btn_pause.setEnabled(False)

    def seek(self, direction):
        if self.worker and self.worker.isRunning():
            self.worker.seek(direction * self.seek_spin.value())

    def _worker_done(self):
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.btn_pause.setEnabled(False)
        self.btn_pause.setText("⏸ Pause")
        self.btn_back.setEnabled(False)
        self.btn_fwd.setEnabled(False)

    def update_counter(self, pizzas, frames):
        self.count_label.setText(f"Pizzas: {pizzas}  |  Frames saved: {frames}")

    def add_log(self, text):
        self.log.appendPlainText(f"[{datetime.now().strftime('%H:%M:%S')}] {text}")

    def show_frame(self, img):
        self.canvas.set_image(img)

    def shutdown(self):
        if self.worker and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(5000)


# ==================================================================
# PIZZA TRACK SECTION
#   - Pizza + Hand detection, pizza identity, ROI events
#   - Back / Forward (seek) in playback, like the Auto Pizza tab
# TIME: all logic (re-ID, gone, event times) uses VIDEO time from VideoClock.
# Seek (playback only): the stream is reopened with a new starttime.
# ==================================================================
class TrackWorker(QtCore.QThread):
    frame_ready = QtCore.pyqtSignal(QtGui.QImage)
    status = QtCore.pyqtSignal(str)
    event = QtCore.pyqtSignal(str, str, str)
    counter = QtCore.pyqtSignal(int, int, int)
    position = QtCore.pyqtSignal(str)            # current video time (playback)

    def __init__(self, url, cfg, rois):
        super().__init__()
        self.url = url
        self.cfg = cfg
        self.rois = rois
        self._running = True
        self._seek_lock = threading.Lock()
        self._seek_delta = 0.0

    def stop(self):
        self._running = False

    def set_rois(self, rois):
        self.rois = rois

    def seek(self, secs):
        """Positive = forward, negative = backward (seconds)."""
        with self._seek_lock:
            self._seek_delta += secs

    def _emit_preview(self, cv2, frame, items, ts=""):
        h, w = frame.shape[:2]
        k = min(1.0, 960.0 / w)
        show = cv2.resize(frame, (int(w * k), int(h * k))) if k < 1 else frame.copy()
        for label, (x1, y1, x2, y2), color, th in items:
            x1, y1, x2, y2 = int(x1 * k), int(y1 * k), int(x2 * k), int(y2 * k)
            cv2.rectangle(show, (x1, y1), (x2, y2), color, th)
            cv2.putText(show, label, (x1, max(18, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        if ts:
            cv2.putText(show, ts, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
            cv2.putText(show, ts, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        h, w = show.shape[:2]
        rgb = cv2.cvtColor(show, cv2.COLOR_BGR2RGB)
        self.frame_ready.emit(QtGui.QImage(rgb.data, w, h, 3 * w, QtGui.QImage.Format_RGB888).copy())

    def run(self):
        try:
            import cv2
            import numpy as np
            from ultralytics import YOLO
        except ImportError as e:
            self.status.emit(f"ERROR: Library is not installed ({e}). "
                             f"pip install ultralytics opencv-python")
            return

        model_path = self.cfg.get("model_path") or MODEL_PATH
        if not os.path.isfile(model_path):
            self.status.emit(f"Model file not found: {model_path}. Using the default model.")
            model_path = FALLBACK_MODEL
        try:
            self.status.emit(f"Loading AI model: {model_path}")
            model = YOLO(model_path)
        except Exception as e:
            self.status.emit(f"ERROR: Could not load the model: {e}")
            return

        names = model.names
        self.status.emit(f"Model classes: {list(names.values())}")

        def find_ids(keywords):
            kws = [k.strip().lower() for k in keywords.split(",") if k.strip()]
            return [i for i, v in names.items() if any(w in str(v).lower() for w in kws)]

        pizza_ids = find_ids(self.cfg["pizza_kw"])
        hand_ids = find_ids(self.cfg["hand_kw"])
        if not pizza_ids and len(names) == 1:
            pizza_ids = list(names.keys())
        if not pizza_ids:
            self.status.emit(f"ERROR: No pizza class found in the model. Classes: {list(names.values())}")
            return
        if not hand_ids:
            self.status.emit("WARNING: No hand class found in the model - only pizza will be detected. "
                             "(Check the hand keyword or train a hand class in the model.)")
        class_ids = sorted(set(pizza_ids + hand_ids))

        cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            self.status.emit("ERROR: Could not connect to the stream. Check IP, password, port and date/time.")
            return
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps < 1 or fps > 120:
            fps = 25.0

        conf = self.cfg["conf"]
        every_n = max(1, self.cfg["every_n"])
        imgsz = self.cfg["imgsz"]
        tracker = self.cfg["tracker"]
        roi_filter = self.cfg["roi_filter"]
        is_playback = self.cfg["block"]
        start_dt = self.cfg.get("start_dt")
        end_dt = self.cfg.get("end_dt")
        url_for = self.cfg.get("url_for")
        can_seek = bool(is_playback and start_dt and end_dt and url_for)
        base_dir = self.cfg["save_dir"]

        events_log = []

        def log_event(t, who, text):
            # playback: real recording time = start + video seconds (seek-aware)
            if start_dt is not None:
                ts = (start_dt + timedelta(seconds=t)).strftime("%Y-%m-%d %H:%M:%S")
            else:
                ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            events_log.append((ts, who, text))
            self.event.emit(ts, who, text)

        cond = threading.Condition()
        latest = {"idx": 0, "frame": None, "eof": False, "epoch": 0, "t": 0.0}
        shared = {"items": [], "ts": ""}

        def reader():
            nonlocal cap
            clock = VideoClock(cv2, fps)
            t0 = None
            idx = 0
            last_emit = 0.0
            seg_start = start_dt
            while self._running:
                # ---- Seek request? ----
                if can_seek:
                    with self._seek_lock:
                        delta = self._seek_delta
                        self._seek_delta = 0.0
                    if delta:
                        cur = seg_start + timedelta(seconds=clock.last)
                        new = cur + timedelta(seconds=delta)
                        new = max(start_dt, min(new, end_dt - timedelta(seconds=2)))
                        self.status.emit(f"Seeking to {new.strftime('%H:%M:%S')}...")
                        with cond:
                            latest["frame"] = None
                            latest["epoch"] += 1
                        try:
                            cap.release()
                        except Exception:
                            pass
                        newcap = cv2.VideoCapture(url_for(new), cv2.CAP_FFMPEG)
                        if not newcap.isOpened():
                            self.status.emit("ERROR: Stream did not open after seeking.")
                            break
                        cap = newcap
                        seg_start = new
                        clock.reset()
                        t0 = None
                        continue

                ok, frm = cap.read()
                if not ok:
                    break
                idx += 1
                seg_t = clock.tick(cap)
                now = time.time()
                if t0 is None:
                    t0 = now - seg_t
                if is_playback:
                    ahead = seg_t - (now - t0)
                    if ahead > 0.05:
                        time.sleep(min(ahead, 0.5))
                    elif ahead < -2.0:
                        t0 = now - seg_t
                    if start_dt:
                        vt = (seg_start - start_dt).total_seconds() + seg_t
                        ts_txt = (seg_start + timedelta(seconds=seg_t)).strftime("%Y-%m-%d %H:%M:%S")
                    else:
                        vt = seg_t
                        ts_txt = ""
                else:
                    vt = time.time()
                    ts_txt = ""
                with cond:
                    latest["idx"] = idx
                    latest["frame"] = frm
                    latest["t"] = vt
                    cond.notify_all()
                now = time.time()
                if now - last_emit >= PREVIEW_INTERVAL:
                    last_emit = now
                    shared["ts"] = ts_txt
                    self._emit_preview(cv2, frm, shared["items"], ts_txt)
                    if can_seek and ts_txt:
                        self.position.emit(ts_txt)
            with cond:
                latest["eof"] = True
                cond.notify_all()

        reader_thread = threading.Thread(target=reader, daemon=True)
        reader_thread.start()

        identities = {}
        tid_map = {}
        pizza_no = 0
        last_det = 0
        n_det = 0
        last_counter = 0.0
        stream_ended = False
        seen_epoch = 0
        t_start = time.time()

        self.status.emit("Tracking started. Waiting for a pizza...")
        if not any(len(poly) >= 3 for poly in self.rois):
            self.status.emit("WARNING: No ROI defined. Events are only created inside an ROI, so draw an ROI first.")

        while self._running:
            target = last_det + every_n
            with cond:
                cond.wait_for(
                    lambda: (not self._running) or latest["eof"] or
                            (latest["frame"] is not None and latest["idx"] >= target),
                    timeout=1.0)
                if not self._running:
                    break
                idx = latest["idx"]
                frame = latest["frame"]
                eof = latest["eof"]
                epoch = latest["epoch"]
                t = latest["t"]
            if frame is None or idx < target:
                if eof:
                    stream_ended = True
                    break
                continue

            # ---- Did a seek happen? Reset the old tracking state ----
            if epoch != seen_epoch:
                seen_epoch = epoch
                for info in identities.values():
                    info.update(present=False, in_roi=False, touched=False, touch_miss=0)
                tid_map.clear()
                last_det = 0
                shared["items"] = []
                try:
                    pred = getattr(model, "predictor", None)
                    for tr in (getattr(pred, "trackers", None) or []):
                        tr.reset()
                except Exception:
                    pass

            last_det = idx

            res = model.track(frame, persist=True, tracker=tracker, conf=conf,
                              classes=class_ids, imgsz=imgsz, verbose=False)[0]
            n_det += 1

            H, W = frame.shape[:2]
            polys = [np.array([[int(x * W), int(y * H)] for x, y in poly], np.int32)
                     for poly in self.rois if len(poly) >= 3]
            use_filter = roi_filter and bool(polys)

            pizzas, hands = [], []
            boxes = res.boxes
            n = len(boxes)
            if n:
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                clss = boxes.cls.cpu().numpy().astype(int)
                tids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [None] * n
                for k in range(n):
                    box = tuple(int(v) for v in xyxy[k])
                    cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
                    roi_no = 0
                    for pi, pl in enumerate(polys):
                        if cv2.pointPolygonTest(pl, (cx, cy), False) >= 0:
                            roi_no = pi + 1
                            break
                    inroi = roi_no > 0
                    if use_filter and not inroi:
                        continue
                    d = {"box": box, "conf": float(confs[k]), "c": (cx, cy), "inroi": inroi, "roi": roi_no,
                         "tid": None if tids[k] is None else int(tids[k]),
                         "size": max(box[2] - box[0], box[3] - box[1])}
                    cls = int(clss[k])
                    if cls in pizza_ids:
                        if d["tid"] is None:
                            continue
                        pizzas.append(d)
                    elif cls in hand_ids:
                        hands.append(d)

            active_tids = {d["tid"] for d in pizzas}
            used = set()
            for d in sorted(pizzas, key=lambda x: -x["conf"]):
                tid = d["tid"]
                pno = tid_map.get(tid)
                if pno is None:
                    best, best_dist = None, None
                    for p, info in identities.items():
                        if p in used or info["tid"] in active_tids:
                            continue
                        if not info["present"] or (t - info["last_t"]) > REID_SECS:
                            continue
                        dist = math.hypot(d["c"][0] - info["center"][0], d["c"][1] - info["center"][1])
                        if dist <= REID_DIST * max(info["size"], d["size"]) and (best_dist is None or dist < best_dist):
                            best, best_dist = p, dist
                    if best is not None:
                        pno = best
                        for tt in [tt for tt, v in tid_map.items() if v == pno]:
                            del tid_map[tt]
                        tid_map[tid] = pno
                        identities[pno]["tid"] = tid
                    else:
                        pizza_no += 1
                        pno = pizza_no
                        tid_map[tid] = pno
                        identities[pno] = {"tid": tid, "last_t": t, "center": d["c"], "size": d["size"],
                                           "present": False, "in_roi": False,
                                           "touched": False, "touch_miss": 0}
                used.add(pno)
                d["pno"] = pno
                info = identities[pno]
                info.update(last_t=t, center=d["c"], size=d["size"], present=True)

                if d["inroi"] and not info["in_roi"]:
                    info["in_roi"] = True
                    log_event(t, f"Pizza #{pno}", f"Entered ROI {d['roi']}")
                elif not d["inroi"]:
                    info["in_roi"] = False

            touching = set()
            for hd in hands:
                for d in pizzas:
                    if _overlap_ratio(hd["box"], d["box"]) >= TOUCH_OVERLAP:
                        touching.add(d["pno"])
            for d in pizzas:
                info = identities[d["pno"]]
                if d["pno"] in touching:
                    info["touch_miss"] = 0
                    if not info["touched"]:
                        info["touched"] = True
                else:
                    info["touch_miss"] += 1
                    if info["touched"] and info["touch_miss"] >= TOUCH_MISS:
                        info["touched"] = False

            for p, info in identities.items():
                if info["present"] and (t - info["last_t"]) > GONE_AFTER:
                    info["present"] = False
                    info["touched"] = False
                    info["in_roi"] = False
                    for tt in [tt for tt, v in tid_map.items() if v == p]:
                        del tid_map[tt]

            items = []
            for d in pizzas:
                pno = d["pno"]
                label = f"Pizza #{pno} {d['conf']:.2f}"
                if identities[pno]["touched"]:
                    label += " +HAND"
                items.append((label, d["box"], PALETTE[(pno - 1) % len(PALETTE)], 3))
            for hd in hands:
                items.append((f"Hand {hd['conf']:.2f}", hd["box"], (0, 165, 255), 2))
            shared["items"] = items

            now = time.time()
            if now - last_counter >= 0.2:
                last_counter = now
                self.counter.emit(len(identities), len(pizzas), len(hands))

        self._running = False
        reader_thread.join(timeout=2.0)
        if not reader_thread.is_alive():
            cap.release()
        self.counter.emit(len(identities), 0, 0)
        if stream_ended:
            self.status.emit("Stream ended or the connection was lost.")

        if events_log:
            try:
                os.makedirs(base_dir, exist_ok=True)
                path = os.path.join(base_dir, f"pizza_events_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
                with open(path, "w", newline="", encoding="utf-8-sig") as f:
                    w = csv.writer(f)
                    w.writerow(["Time", "Object", "Event"])
                    w.writerows(events_log)
                self.status.emit(f"Events CSV saved: {path}")
            except Exception as e:
                self.status.emit(f"Could not save CSV: {e}")
        elapsed = max(0.001, time.time() - t_start)
        self.status.emit(f"Stopped. Total {len(identities)} pizza identities. "
                         f"(Detection speed: {n_det / elapsed:.1f} fps)")


# ==================================================================
# PORTAL COMPARE (orderintel.io API)  -  sirf GET requests, portal ka data change nahi hota
# ==================================================================
def load_api_key():
    """Order: environment variable -> Credential Manager -> ~/.orderintel/api_key.txt"""
    key = os.environ.get(KEY_ENV, "").strip()
    if key:
        return key
    if keyring is not None:
        try:
            key = (keyring.get_password(KEYRING_SERVICE, "api_key") or "").strip()
            if key:
                return key
        except Exception:
            pass
    if os.path.exists(KEY_FILE):
        try:
            with open(KEY_FILE, "r", encoding="utf-8") as f:
                return f.read().strip()
        except Exception:
            pass
    return ""


def save_api_key(key):
    if keyring is None:
        return False
    try:
        keyring.set_password(KEYRING_SERVICE, "api_key", key)
        return True
    except Exception:
        return False


def parse_portal_time(value):
    """Portal ka time -> local naive datetime (ISO with Z/+00:00, epoch, ya aam formats)."""
    if isinstance(value, (int, float)):
        if value > 1e12:
            value /= 1000.0
        return datetime.fromtimestamp(value)
    s = str(value).strip()
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is not None:
            return dt.astimezone().replace(tzinfo=None)
        return dt + timedelta(minutes=PORTAL_TIME_OFFSET_MIN)
    except ValueError:
        pass
    s = s.replace("T", " ").split(".")[0]
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%d-%m-%Y %H:%M:%S", "%m/%d/%Y %H:%M:%S",
                "%d/%m/%Y %H:%M:%S"):
        try:
            return datetime.strptime(s, fmt) + timedelta(minutes=PORTAL_TIME_OFFSET_MIN)
        except ValueError:
            pass
    raise ValueError(f"Unknown time format: {value}")


def fetch_portal_orders(api_key, start_dt, end_dt, log=None):
    """[start_dt, end_dt] ke orders -> [{'time': datetime, 'id': ...}]. Sirf GET."""
    if not PORTAL_BASE.lower().startswith("https://"):
        raise RuntimeError("PORTAL_BASE https:// se shuru hona chahiye (key surakshit rakhne ke liye).")

    margin = timedelta(seconds=MATCH_TOLERANCE_SEC)
    lo, hi = start_dt - margin, end_dt + margin

    session = requests.Session()
    session.headers.update({PORTAL_AUTH_HEADER: PORTAL_AUTH_PREFIX + api_key,
                            "Accept": "application/json"})
    params = {PORTAL_PARAM_FROM: lo.strftime(PORTAL_TIME_FORMAT),
              PORTAL_PARAM_TO: hi.strftime(PORTAL_TIME_FORMAT)}

    out, seen_ids, page = [], set(), 1
    while page <= PORTAL_MAX_PAGES:
        if PORTAL_PARAM_PAGE:
            params[PORTAL_PARAM_PAGE] = page

        r = None
        for attempt in range(PORTAL_MAX_RETRIES_429 + 1):
            r = session.get(PORTAL_BASE + PORTAL_ORDERS_PATH, params=params, timeout=30)
            if r.status_code != 429:
                break
            if attempt == PORTAL_MAX_RETRIES_429:
                raise RuntimeError("Portal ne rate limit laga di. Thori der baad dobara try karein.")
            try:
                wait = min(60, int(r.headers.get("Retry-After", "5")))
            except ValueError:
                wait = 5
            if log:
                log(f"Rate limit: {wait} sec intezar...")
            time.sleep(wait)

        if r.status_code in (401, 403):
            raise RuntimeError("API key galat hai ya permission nahi hai.")
        if r.status_code == 404:
            raise RuntimeError("Endpoint nahi mila (404). PORTAL_ORDERS_PATH check karein.")
        r.raise_for_status()

        data = r.json()
        rows = data if isinstance(data, list) else data.get("data", data.get("results", data.get("orders", [])))
        if not rows:
            break

        new_rows = 0
        for row in rows:
            oid = row.get(PORTAL_ID_FIELD, "")
            key = oid if oid != "" else id(row)
            if key in seen_ids:
                continue
            seen_ids.add(key)
            new_rows += 1
            t = parse_portal_time(row[PORTAL_TIME_FIELD])
            if lo <= t <= hi:
                out.append({"time": t, "id": oid})

        # pagination nahi / page parameter ignore ho raha ho (wahi data dobara aaye) -> ruk jao
        if not PORTAL_PARAM_PAGE or isinstance(data, list) or new_rows == 0:
            break
        page += 1
        time.sleep(PORTAL_PAGE_DELAY)
    return out


def compare_times(detected, orders, start_dt, end_dt, tol=MATCH_TOLERANCE_SEC):
    """detected: [datetime]; orders: [{'time','id'}] -> [(time, status, note)]"""
    used, rows = set(), []
    for d in sorted(detected):
        best = None
        for i, o in enumerate(orders):
            if i in used:
                continue
            diff = abs((o["time"] - d).total_seconds())
            if diff <= tol and (best is None or diff < best[0]):
                best = (diff, i)
        if best:
            used.add(best[1])
            rows.append((d, "OK", f"Order {orders[best[1]]['id']} (farq {best[0]:.0f} sec)"))
        else:
            rows.append((d, "MISSING PIZZA", "Camera par pizza dikha, portal mein entry nahi"))
    for i, o in enumerate(orders):
        if i not in used and start_dt <= o["time"] <= end_dt:
            rows.append((o["time"], "NO PIZZA ON CAMERA", f"Portal order {o['id']}, camera par nahi mila"))
    rows.sort(key=lambda r: r[0])
    return rows


class CompareWorker(QtCore.QThread):
    done = QtCore.pyqtSignal(list)
    failed = QtCore.pyqtSignal(str)
    status = QtCore.pyqtSignal(str)

    def __init__(self, api_key, start_dt, end_dt, detected):
        super().__init__()
        self.api_key = api_key
        self.start_dt = start_dt
        self.end_dt = end_dt
        self.detected = detected

    def run(self):
        try:
            orders = fetch_portal_orders(self.api_key, self.start_dt, self.end_dt, log=self.status.emit)
            self.status.emit(f"Portal se {len(orders)} orders mile.")
            self.done.emit(compare_times(self.detected, orders, self.start_dt, self.end_dt))
        except requests.exceptions.RequestException as e:
            self.failed.emit(f"Network/Portal error: {type(e).__name__}")   # key/URL leak nahi hoti
        except Exception as e:
            self.failed.emit(f"Portal error: {e}")


class CompareDialog(QtWidgets.QDialog):
    def __init__(self, rows, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Portal Comparison")
        self.resize(780, 500)
        lay = QtWidgets.QVBoxLayout(self)
        miss = sum(1 for r in rows if r[1] == "MISSING PIZZA")
        extra = sum(1 for r in rows if r[1] == "NO PIZZA ON CAMERA")
        ok = sum(1 for r in rows if r[1] == "OK")
        head = QtWidgets.QLabel(f"Matched: {ok}   |   MISSING PIZZA: {miss}   |   Portal-only: {extra}")
        head.setObjectName("counter")
        lay.addWidget(head)

        table = QtWidgets.QTableWidget(len(rows), 3)
        table.setHorizontalHeaderLabels(["Time", "Status", "Details"])
        table.horizontalHeader().setStretchLastSection(True)
        table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        table.verticalHeader().setVisible(False)
        table.setColumnWidth(0, 150)
        table.setColumnWidth(1, 160)
        for r, (t, status, note) in enumerate(rows):
            for c, val in enumerate((t.strftime("%Y-%m-%d %H:%M:%S"), status, note)):
                item = QtWidgets.QTableWidgetItem(val)
                if status == "MISSING PIZZA":
                    item.setBackground(QtGui.QColor(122, 42, 51))
                elif status == "NO PIZZA ON CAMERA":
                    item.setBackground(QtGui.QColor(120, 85, 20))
                table.setItem(r, c, item)
        lay.addWidget(table)

        btn = new_button("Export CSV")
        btn.clicked.connect(lambda: self._export(rows))
        lay.addWidget(btn)

    def _export(self, rows):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save CSV", "comparison.csv", "CSV (*.csv)")
        if path:
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                w.writerow(["Time", "Status", "Details"])
                for t, s, n in rows:
                    w.writerow([t.strftime("%Y-%m-%d %H:%M:%S"), s, n])


class PortalCompare(QtCore.QObject):
    """TrackTab ke saath jurta hai: button + detected pizza times + compare."""
    DEDUP_SEC = 5      # seek se wahi hissa dobara dekhne par duplicate detection na ginein

    def __init__(self, tab):
        super().__init__(tab)
        self.tab = tab
        self.detected = {}       # "Pizza #N" -> ROI mein pehli dafa aane ka time
        self.api_key = None
        self.worker = None
        self.button = new_button("📊  Compare with Portal",
                                 tip="Detected pizzas ko orderintel.io ke orders se compare karo")
        self.button.clicked.connect(self.compare)

    def reset(self):
        self.detected = {}

    def on_event(self, ts, who, text):
        """Har pizza ka sirf pehla 'Entered ROI' count hota hai."""
        if not text.startswith("Entered ROI") or who in self.detected:
            return
        try:
            dt = datetime.strptime(ts, "%Y-%m-%d %H:%M:%S")
        except ValueError:
            return
        for old in self.detected.values():       # backward seek ka duplicate
            if abs((old - dt).total_seconds()) <= self.DEDUP_SEC:
                return
        self.detected[who] = dt

    def _get_key(self):
        if self.api_key:
            return self.api_key
        key = load_api_key()
        if not key:
            key, ok = QtWidgets.QInputDialog.getText(
                self.tab, "Portal API key", "API key paste karein:", QtWidgets.QLineEdit.Password)
            key = key.strip()
            if not ok or not key:
                return None
            if keyring is not None:
                ans = QtWidgets.QMessageBox.question(
                    self.tab, "API key", "Key ko Windows Credential Manager mein mehfooz karein?")
                if ans == QtWidgets.QMessageBox.Yes:
                    save_api_key(key)
        self.api_key = key
        return key

    def compare(self):
        tab = self.tab
        if not self.detected:
            QtWidgets.QMessageBox.information(
                tab, APP_TITLE, "Pehle tracking chalayein, abhi koi detected pizza nahi hai.")
            return
        if tab.worker and tab.worker.isRunning():
            QtWidgets.QMessageBox.information(tab, APP_TITLE, "Pehle tracking Stop karein, phir compare karein.")
            return
        key = self._get_key()
        if not key:
            return

        times = list(self.detected.values())
        if tab.source_combo.currentData() == "playback":
            day = tab.date_edit.date().toPyDate()
            start_dt = datetime.combine(day, tab.start_edit.time().toPyTime())
            end_dt = datetime.combine(day, tab.end_edit.time().toPyTime())
        else:
            start_dt = min(times) - timedelta(minutes=5)
            end_dt = max(times) + timedelta(minutes=5)

        tab.add_log("Portal se data le rahe hain...")
        self.button.setEnabled(False)
        self.worker = CompareWorker(key, start_dt, end_dt, times)
        self.worker.status.connect(tab.add_log)
        self.worker.done.connect(self._done)
        self.worker.failed.connect(self._failed)
        self.worker.start()

    def _enable_later(self):
        QtCore.QTimer.singleShot(PORTAL_COOLDOWN_MS, lambda: self.button.setEnabled(True))

    def _failed(self, msg):
        self._enable_later()
        self.api_key = None          # galat key ho to dobara poochhe
        self.tab.add_log(msg)
        QtWidgets.QMessageBox.warning(self.tab, APP_TITLE, msg)

    def _done(self, rows):
        self._enable_later()
        miss = [r for r in rows if r[1] == "MISSING PIZZA"]
        for t, _s, _n in miss:
            self.tab.add_log(f"ALERT: Missing pizza at {t.strftime('%H:%M:%S')}")
        if miss:
            times = "\n".join(t.strftime("%Y-%m-%d %H:%M:%S") for t, _s, _n in miss[:15])
            QtWidgets.QMessageBox.warning(
                self.tab, "MISSING PIZZA ALERT",
                f"{len(miss)} pizza camera par dikhe lekin portal mein nahi hain:\n\n{times}")
        CompareDialog(rows, self.tab).exec_()


# ------------------------------------------------------------------
# Pizza Track tab
# ------------------------------------------------------------------
class TrackTab(QtWidgets.QWidget):
    def __init__(self, main):
        super().__init__()
        self.main = main
        self.worker = None
        self.grabber = None
        self.save_dir = os.path.join(os.path.expanduser("~"), "Pictures", "PizzaTrack")
        self.model_path = MODEL_PATH
        self.all_rois = load_rois()

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(4)

        self.dev_combo = QtWidgets.QComboBox()
        self.dev_combo.setMinimumWidth(160)
        self.ch_spin = QtWidgets.QSpinBox()
        self.ch_spin.setRange(1, 64)
        self.source_combo = QtWidgets.QComboBox()
        self.source_combo.addItem("Playback (choose date/time)", "playback")
        self.source_combo.addItem("Live", "live")
        self.source_combo.currentIndexChanged.connect(self._source_changed)
        self.date_edit = QtWidgets.QDateEdit(QtCore.QDate.currentDate())
        self.date_edit.setCalendarPopup(True)
        self.date_edit.setDisplayFormat("yyyy-MM-dd")
        self.start_edit = QtWidgets.QTimeEdit(QtCore.QTime(0, 0, 0))
        self.end_edit = QtWidgets.QTimeEdit(QtCore.QTime(23, 59, 59))
        for t in (self.start_edit, self.end_edit):
            t.setDisplayFormat("HH:mm:ss")
        root.addWidget(make_group("Source", make_grid([
            ("Device:", self.dev_combo), ("Channel:", self.ch_spin), ("Source:", self.source_combo),
            ("Date:", self.date_edit), ("From:", self.start_edit), ("To:", self.end_edit)], per_row=6)))

        self.pizza_kw = QtWidgets.QLineEdit("pizza")
        self.hand_kw = QtWidgets.QLineEdit("hand")
        self.conf_spin = QtWidgets.QDoubleSpinBox()
        self.conf_spin.setRange(0.10, 0.95)
        self.conf_spin.setSingleStep(0.05)
        self.conf_spin.setValue(0.40)
        self.every_spin = QtWidgets.QSpinBox()
        self.every_spin.setRange(1, 10)
        self.every_spin.setValue(1)
        self.size_combo = QtWidgets.QComboBox()
        self.size_combo.addItem("Accurate (640)", 640)
        self.size_combo.addItem("Balanced (480)", 480)
        self.size_combo.addItem("Fast (320)", 320)
        self.tracker_combo = QtWidgets.QComboBox()
        self.tracker_combo.addItem("ByteTrack (fast)", "bytetrack.yaml")
        self.tracker_combo.addItem("BoT-SORT (more stable)", "botsort.yaml")
        self.roi_filter = QtWidgets.QCheckBox("Detect only inside ROI")
        self.roi_filter.setChecked(True)
        btn_model = new_button("🧠  Model (.pt)...")
        btn_model.clicked.connect(self.choose_model)
        btn_folder = new_button("📁  Save Folder...")
        btn_folder.clicked.connect(self.choose_folder)
        det_box = QtWidgets.QVBoxLayout()
        det_box.setSpacing(3)
        det_box.addLayout(make_grid([
            ("Pizza class:", self.pizza_kw), ("Hand class:", self.hand_kw), ("Confidence:", self.conf_spin),
            ("Every Nth frame:", self.every_spin), ("Size:", self.size_combo), ("Tracker:", self.tracker_combo)],
            per_row=6))
        det_btns = QtWidgets.QHBoxLayout()
        det_btns.addWidget(self.roi_filter)
        det_btns.addStretch()
        det_btns.addWidget(btn_model)
        det_btns.addWidget(btn_folder)
        det_box.addLayout(det_btns)
        root.addWidget(make_group("Detection Settings", det_box))

        self.btn_frame = new_button("Load Frame", tip="Grab one frame so you can draw an ROI on it")
        self.btn_draw = new_button("✏  Draw ROI", tip="Left click = add point, Right click = close polygon")
        self.btn_draw.setCheckable(True)
        self.btn_finish = new_button("Finish ROI")
        self.btn_undo = new_button("Undo")
        self.btn_clear = new_button("Clear ROI", "danger")
        self.btn_start = new_button("▶  Start Tracking", "primary")
        self.btn_stop = new_button("⏹  Stop", "danger")
        self.btn_stop.setEnabled(False)
        self.count_label = QtWidgets.QLabel("Pizza IDs: 0  |  Visible now: 0  |  Hands: 0")
        self.count_label.setObjectName("counter")

        # Portal compare button (detected times + API compare)
        self.portal = PortalCompare(self)

        # --- Seek controls (same as Auto Pizza) ---
        self.btn_back = new_button("⏪ Back", tip="Jump backward (Ctrl+Left)")
        self.btn_fwd = new_button("Forward ⏩", tip="Jump forward (Ctrl+Right)")
        self.seek_spin = QtWidgets.QSpinBox()
        self.seek_spin.setRange(1, 600)
        self.seek_spin.setValue(10)
        self.seek_spin.setSuffix(" sec")
        self.pos_label = QtWidgets.QLabel("Video time: --")
        self.btn_back.setEnabled(False)
        self.btn_fwd.setEnabled(False)
        self.btn_back.clicked.connect(lambda: self.seek(-1))
        self.btn_fwd.clicked.connect(lambda: self.seek(1))
        QtWidgets.QShortcut(QtGui.QKeySequence("Ctrl+Left"), self, activated=lambda: self.seek(-1))
        QtWidgets.QShortcut(QtGui.QKeySequence("Ctrl+Right"), self, activated=lambda: self.seek(1))

        ctl_row = QtWidgets.QHBoxLayout()
        ctl_row.setSpacing(6)
        for b in (self.btn_frame, self.btn_draw, self.btn_finish, self.btn_undo, self.btn_clear):
            ctl_row.addWidget(b)
        ctl_row.addSpacing(14)
        ctl_row.addWidget(self.btn_start)
        ctl_row.addWidget(self.btn_stop)
        ctl_row.addWidget(self.portal.button)
        ctl_row.addStretch()
        ctl_row.addWidget(self.count_label)

        seek_row = QtWidgets.QHBoxLayout()
        seek_row.setSpacing(6)
        for w in (self.btn_back, self.seek_spin, self.btn_fwd, self.pos_label):
            seek_row.addWidget(w)
        seek_row.addStretch()

        ctl_box = QtWidgets.QVBoxLayout()
        ctl_box.setSpacing(3)
        ctl_box.addLayout(ctl_row)
        ctl_box.addLayout(seek_row)
        root.addWidget(make_group("ROI & Controls", ctl_box))

        self.info_label = QtWidgets.QLabel(f"Model: {self.model_path}   |   Save folder: {self.save_dir}")
        self.info_label.setObjectName("pathinfo")
        root.addWidget(self.info_label)

        mid = QtWidgets.QHBoxLayout()
        mid.setSpacing(8)
        self.canvas = ROICanvas()
        mid.addWidget(self.canvas, 4)
        self.table = QtWidgets.QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Time", "Object", "Event"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        self.table.setColumnWidth(0, 130)
        self.table.setColumnWidth(1, 80)
        mid.addWidget(self.table, 1)
        root.addLayout(mid, 1)

        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(40)
        root.addWidget(self.log)

        self.btn_frame.clicked.connect(self.load_frame)
        self.btn_draw.toggled.connect(self.canvas.set_draw_mode)
        self.btn_finish.clicked.connect(self.canvas.finish_polygon)
        self.btn_undo.clicked.connect(self.canvas.undo)
        self.btn_clear.clicked.connect(self.canvas.clear_all)
        self.canvas.roi_changed.connect(self._roi_changed)
        self.btn_start.clicked.connect(self.start)
        self.btn_stop.clicked.connect(self.stop)

        self.refresh_devices()
        self._source_changed()
        self.dev_combo.currentIndexChanged.connect(self._load_roi)
        self.ch_spin.valueChanged.connect(self._load_roi)
        self._load_roi()

    def refresh_devices(self):
        self.dev_combo.clear()
        for i, dev in enumerate(self.main.devices):
            self.dev_combo.addItem(dev["name"], i)

    def _source_changed(self):
        is_pb = self.source_combo.currentData() == "playback"
        for w in (self.date_edit, self.start_edit, self.end_edit):
            w.setEnabled(is_pb)

    def _roi_key(self):
        if self.dev_combo.currentIndex() < 0:
            return None
        dev = self.main.devices[self.dev_combo.currentData()]
        return f"{dev['name']}|ch{self.ch_spin.value()}"

    def _load_roi(self):
        key = self._roi_key()
        saved = self.all_rois.get(key, []) if key else []
        self.canvas.polys = [[tuple(p) for p in poly] for poly in saved]
        self.canvas.current = []
        self.canvas.update()

    def _roi_changed(self):
        key = self._roi_key()
        if key:
            self.all_rois[key] = [[list(p) for p in poly] for poly in self.canvas.polys]
            try:
                save_rois(self.all_rois)
            except Exception as e:
                self.add_log(f"Could not save ROI: {e}")
        if self.worker and self.worker.isRunning():
            self.worker.set_rois([list(poly) for poly in self.canvas.polys])

    def _build_url(self):
        dev = self.main.devices[self.dev_combo.currentData()]
        ch = self.ch_spin.value()
        if self.source_combo.currentData() == "live":
            return live_url(dev, ch, 0)
        d = self.date_edit.date().toString("yyyy_MM_dd")
        start = f"{d}_{self.start_edit.time().toString('HH_mm_ss')}"
        end = f"{d}_{self.end_edit.time().toString('HH_mm_ss')}"
        return playback_url(dev, ch, start, end)

    def choose_folder(self):
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Save folder", self.save_dir)
        if folder:
            self.save_dir = folder
            self._update_info()

    def choose_model(self):
        start_dir = os.path.dirname(self.model_path) if self.model_path else ""
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Choose YOLO model", start_dir, "YOLO model (*.pt)")
        if path:
            self.model_path = path
            self._update_info()

    def _update_info(self):
        self.info_label.setText(f"Model: {self.model_path}   |   Save folder: {self.save_dir}")

    def add_log(self, text):
        self.log.appendPlainText(f"[{datetime.now().strftime('%H:%M:%S')}] {text}")

    def add_event(self, ts, who, text):
        row = self.table.rowCount()
        self.table.insertRow(row)
        for col, val in enumerate((ts, who, text)):
            self.table.setItem(row, col, QtWidgets.QTableWidgetItem(val))
        self.table.scrollToBottom()
        self.portal.on_event(ts, who, text)

    def update_counter(self, total, now_pizzas, now_hands):
        self.count_label.setText(
            f"Pizza IDs: {total}  |  Visible now: {now_pizzas}  |  Hands: {now_hands}")

    def load_frame(self):
        if self.dev_combo.currentIndex() < 0:
            QtWidgets.QMessageBox.information(self, APP_TITLE, "Please add a device first.")
            return
        if self.worker and self.worker.isRunning():
            QtWidgets.QMessageBox.information(self, APP_TITLE, "Tracking is running. Please stop it first.")
            return
        if self.grabber and self.grabber.isRunning():
            return
        self.add_log("Loading frame...")
        self.grabber = FrameGrabber(self._build_url())
        self.grabber.got.connect(self.canvas.set_image)
        self.grabber.got.connect(lambda _img: self.add_log("Frame loaded. Press 'Draw ROI' and click to add points."))
        self.grabber.failed.connect(self.add_log)
        self.grabber.start()

    def start(self):
        if self.dev_combo.currentIndex() < 0:
            QtWidgets.QMessageBox.information(self, APP_TITLE, "Please add a device first.")
            return
        dev = self.main.devices[self.dev_combo.currentData()]
        ch = self.ch_spin.value()
        is_live = self.source_combo.currentData() == "live"
        start_dt = end_dt = url_for = None
        if is_live:
            url = live_url(dev, ch, 0)
        else:
            day = self.date_edit.date().toPyDate()
            start_dt = datetime.combine(day, self.start_edit.time().toPyTime())
            end_dt = datetime.combine(day, self.end_edit.time().toPyTime())
            fmt = lambda dt: dt.strftime("%Y_%m_%d_%H_%M_%S")
            url_for = lambda s: playback_url(dev, ch, fmt(s), fmt(end_dt))
            url = url_for(start_dt)

        cfg = {
            "model_path": self.model_path,
            "pizza_kw": self.pizza_kw.text(),
            "hand_kw": self.hand_kw.text(),
            "conf": self.conf_spin.value(),
            "every_n": self.every_spin.value(),
            "imgsz": self.size_combo.currentData(),
            "tracker": self.tracker_combo.currentData(),
            "roi_filter": self.roi_filter.isChecked(),
            "block": not is_live,
            "start_dt": start_dt,
            "end_dt": end_dt,
            "url_for": url_for,
            "save_dir": self.save_dir,
        }
        self.btn_draw.setChecked(False)
        self.log.clear()
        self.table.setRowCount(0)
        self.portal.reset()
        self.update_counter(0, 0, 0)
        self.pos_label.setText("Video time: --")
        self.worker = TrackWorker(url, cfg, [list(p) for p in self.canvas.polys])
        self.worker.frame_ready.connect(self.canvas.set_image)
        self.worker.status.connect(self.add_log)
        self.worker.event.connect(self.add_event)
        self.worker.counter.connect(self.update_counter)
        self.worker.position.connect(lambda t: self.pos_label.setText(f"Video time: {t}"))
        self.worker.finished.connect(self._worker_done)
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.btn_back.setEnabled(not is_live)
        self.btn_fwd.setEnabled(not is_live)
        self.worker.start()

    def stop(self):
        if self.worker:
            self.worker.stop()
            self.btn_stop.setEnabled(False)

    def seek(self, direction):
        """direction: -1 = backward, +1 = forward (step size from the seek box)."""
        if self.worker and self.worker.isRunning():
            self.worker.seek(direction * self.seek_spin.value())

    def _worker_done(self):
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.btn_back.setEnabled(False)
        self.btn_fwd.setEnabled(False)

    def shutdown(self):
        if self.worker and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(5000)


# ------------------------------------------------------------------
# Main window
# ------------------------------------------------------------------
class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        self.resize(1280, 720)
        self.devices = load_devices()

        self.tabs = QtWidgets.QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.tabBar().setElideMode(QtCore.Qt.ElideNone)
        self.tabs.tabBar().setUsesScrollButtons(False)
        self.live_tab = LiveTab(self)
        self.playback_tab = PlaybackTab(self)
        self.auto_tab = AutoTab(self)
        self.track_tab = TrackTab(self)
        self.tabs.addTab(self.live_tab, "📺  Live")
        self.tabs.addTab(self.playback_tab, "⏪  Playback")
        self.tabs.addTab(self.auto_tab, "🍕  Auto Pizza")
        self.tabs.addTab(self.track_tab, "🎯  Pizza Track")

        header = QtWidgets.QWidget()
        hl = QtWidgets.QHBoxLayout(header)
        hl.setContentsMargins(18, 12, 18, 4)
        title = QtWidgets.QLabel(APP_TITLE)
        title.setObjectName("appTitle")
        sub = QtWidgets.QLabel("Live view, playback and AI pizza detection")
        sub.setObjectName("appSub")
        col = QtWidgets.QVBoxLayout()
        col.setSpacing(0)
        col.addWidget(title)
        col.addWidget(sub)
        hl.addLayout(col)
        hl.addStretch()

        central = QtWidgets.QWidget()
        cl = QtWidgets.QVBoxLayout(central)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(0)
        inner = QtWidgets.QVBoxLayout()
        inner.setContentsMargins(4, 2, 4, 2)
        inner.addWidget(self.tabs)
        cl.addLayout(inner, 1)
        self.setCentralWidget(central)

        for lbl in self.findChildren(QtWidgets.QLabel):
            if lbl.objectName() in ("pathinfo", "hint"):
                lbl.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.setStatusBar(QtWidgets.QStatusBar())
        self._update_status()
        self.tabs.currentChanged.connect(lambda _i: self._update_status())

    def _update_status(self):
        self.statusBar().showMessage(
            f"Ready   •   {len(self.devices)} device(s)   •   Tab: {self.tabs.tabText(self.tabs.currentIndex()).strip()}")

    def add_device(self):
        dlg = DeviceDialog(self)
        if dlg.exec_() == QtWidgets.QDialog.Accepted:
            dev = dlg.get_device()
            if not dev["ip"]:
                QtWidgets.QMessageBox.warning(self, APP_TITLE, "IP address is required.")
                return
            self.devices.append(dev)
            self.save_and_refresh()

    def delete_device(self, index):
        name = self.devices[index]["name"]
        ok = QtWidgets.QMessageBox.question(self, APP_TITLE, f"Delete '{name}'?")
        if ok == QtWidgets.QMessageBox.Yes:
            del self.devices[index]
            self.save_and_refresh()

    def save_and_refresh(self):
        save_devices(self.devices)
        self.live_tab.refresh_tree()
        self.playback_tab.refresh_devices()
        self.auto_tab.refresh_devices()
        self.track_tab.refresh_devices()
        self._update_status()

    def closeEvent(self, event):
        self.track_tab.shutdown()
        self.auto_tab.shutdown()
        self.live_tab.shutdown()
        self.playback_tab.shutdown()
        super().closeEvent(event)


if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    apply_theme(app)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())