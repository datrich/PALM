"""Xem 8 camera Raspberry Pi (camera_ros tren pi1..pi4, moi Pi 2 camera) qua ROS 2 tren mang day 192.168.1.x.

    pi_cams.bat (double-click)               # = pixi run pi-cams
    pixi run pi-cams                         # xem; Pi chua phat anh / sai cau hinh -> tu SSH bat lai camera
    pixi run pi-cams -- --start              # SSH bat lai camera tren 4 Pi voi config/pi_cams.yaml roi xem
    pixi run pi-cams -- --start --size 640 480 --quality 70   # nhe hon (mac dinh theo config: 1280x960 q80)
    pixi run pi-cams -- --show               # bang phoi sang / gain / gain mau THUC TE cua 8 camera
    pixi run pi-cams -- --set ExposureTime=8000 AnalogueGain=9.0   # doi ngay tren ca 8 camera (khong luu)
    pixi run pi-cams -- --stop               # tat camera tren 4 Pi
    pixi run pi-cams -- --list               # liet ke topic anh nen tim thay roi thoat

Cau hinh chung (phoi sang, gain, can bang trang co dinh, 30 fps, ...) nam trong config/pi_cams.yaml va duoc
truyen vao camera_ros luc khoi dong node. Dat luc khoi dong la cach duy nhat chuyen phoi sang sang thu cong:
camera_ros khong chuyen duoc ExposureTimeMode tu auto sang manual khi dang chay. Khi dang chay, cac tham so
duoc gui tung cai mot (gui nhieu cai trong 1 lenh thi camera_ros co the bo qua ExposureTime) va duoc kiem tra
lai qua metadata cua tung khung (/diagnostics).

Pi chi co rmw_fastrtps_cpp (repo rospian khong co rmw_zenoh), nen script nay tu dat
RMW_IMPLEMENTATION=rmw_fastrtps_cpp va mot profile FastDDS chi dung IP 192.168.1.x cua PC, truoc khi
import rclpy. Cac node khac cua workspace (Isaac Sim, panel) van chay Zenoh va khong thay cac topic nay.

Lan dau: chay tools/setup_pi_network.ps1 bang quyen Administrator (them IP 192.168.1.10 cho card
Ethernet + mo tuong lua UDP tu 192.168.1.0/24).
SSH: dung ssh cua Windows. Dat bien PI_SSH_PASSWORD de khoi go mat khau 4 lan (hoac cai ssh key).

Chuot/phim: click 1 o = chon camera de chinh, double-click = chi xem camera do (lan nua = ve luoi),
F11 / F = toan man hinh, S = luu anh JPEG hien tai cua 8 camera vao recordings/pi_cams/<thoi gian>/,
Esc = thoat phong to/toan man hinh roi dong cua so, Q = thoat.
Thanh duoi: chon camera (hoac ca 8) + chon tham so, keo 1 thanh truot chung de chinh truc tiep.
"Ve config" = dat lai theo config/pi_cams.yaml, "Luu config" = ghi gia tri cua camera dang chon vao file.

Do cube AprilTag (muc `cube:` cua config): T (hoac nut "Cube") bat/tat; moi tag hien khoang cach + goc nhin,
cube hien khung, truc va pose tam cube theo intrinsic da calibrate; L = in bo cuc mat cube do duoc. Chi tiet: tools/pi_cube.py.
    pixi run pi-cams -- --cube                           # mo thang che do do cube

Extrinsic tu cube: E (hoac nut "Extrinsic") bat/tat; dat cube dung yen o nhieu cho cho >= 2 camera cung thay, tu chup
khi cube dung yen ~1 s, Space = chup tay, Backspace = bo lan cuoi, V = cua so bo tri camera nhin tu tren xuong.
Ket qua: recordings/pi_extrinsics/<thoi gian>/cameras.yaml. Chi tiet: tools/pi_extrinsics.py.
    pixi run pi-cams -- --extrinsics                     # mo thang che do extrinsic

Tay 3D: H (hoac nut "Tay 3D") bat/tat; MediaPipe tren 8 camera, ghep cac khung cung timestamp cam bien, triangulate
khung xuong tay (khuyu tay -> dau ngon) trong he world cua extrinsic, hien trong cua so 3D. Chi tiet: tools/pi_hands.py.
    pixi run pi-cams -- --hands                          # ca hai tay; --hands right / --hands left = chi 1 tay

Calibrate noi bang bang ChArUco (muc `charuco:` cua config, bang A4 5x7 o 34/26 mm DICT_4X4_50):
C (hoac nut "Calib") bat/tat, Space = chup, Enter = calibrate, U = xem anh khu meo. Chi tiet: tools/pi_calib.py.
    pixi run pi-cams -- --calib                          # mo thang che do calib
    pixi run pi-cams -- --calib-resume                   # calib tiep session moi nhat (doc lai anh da chup)
    pixi run pi-cams -- --board-pdf                      # PDF A4 cua bang de in (recordings/pi_calib/charuco_board.pdf)
"""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PI_HOSTS = ["192.168.1.21", "192.168.1.22", "192.168.1.23", "192.168.1.24"]  # pi1..pi4 (IP tinh eth0)
SUBNET = "192.168.1."
TOPIC = "/pi{pi}/cam{cam}/camera/image_raw/compressed"
ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "pi_cams.yaml"
# Control kieu so thuc cua libcamera: gia tri nguyen trong YAML/--set phai doi sang float, neu khong
# camera_ros tu choi (sai kieu tham so ROS).
FLOAT_CONTROLS = {"AnalogueGain", "Brightness", "Contrast", "Saturation", "Sharpness", "ExposureValue", "ColourGains"}
# Thanh truot chung: (ten hien thi, control, phan tu cua mang hoac None, min, max, he so slider, dinh dang)
SLIDERS = [
    ("Phoi sang", "ExposureTime", None, 100, 33000, 1, lambda v: f"{v / 1000:.1f} ms"),
    ("Gain", "AnalogueGain", None, 1.0, 10.66, 100, lambda v: f"{v:.2f}"),
    ("Gain mau do (R)", "ColourGains", 0, 0.5, 4.0, 100, lambda v: f"{v:.2f}"),
    ("Gain mau xanh duong (B)", "ColourGains", 1, 0.5, 4.0, 100, lambda v: f"{v:.2f}"),
    ("Do sang", "Brightness", None, -1.0, 1.0, 100, lambda v: f"{v:+.2f}"),
    ("Tuong phan", "Contrast", None, 0.0, 4.0, 100, lambda v: f"{v:.2f}"),
    ("Bao hoa mau", "Saturation", None, 0.0, 4.0, 100, lambda v: f"{v:.2f}"),
    ("Do net", "Sharpness", None, 0.0, 8.0, 100, lambda v: f"{v:.2f}"),
]

FASTDDS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<dds xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles">
  <profiles>
    <transport_descriptors>
      <transport_descriptor>
        <transport_id>pi_rig_udp</transport_id>
        <type>UDPv4</type>
        <interfaceWhiteList><address>{ip}</address></interfaceWhiteList>
      </transport_descriptor>
    </transport_descriptors>
    <participant profile_name="pi_rig_wired" is_default_profile="true">
      <rtps>
        <userTransports><transport_id>pi_rig_udp</transport_id></userTransports>
        <useBuiltinTransports>false</useBuiltinTransports>
      </rtps>
    </participant>
  </profiles>
</dds>
"""

# ------------------------------------------------------------------ cau hinh camera

def coerce(name: str, value):
    if name in FLOAT_CONTROLS:
        return [float(v) for v in value] if isinstance(value, (list, tuple)) else float(value)
    return value


def load_config(path: Path = CONFIG) -> dict:
    import yaml

    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cfg["controls"] = {k: coerce(k, v) for k, v in (cfg.get("controls") or {}).items()}
    return cfg


def yaml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return f"{v:.2f}"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(yaml_value(x) for x in v) + "]"
    return str(v)


def save_controls(path: Path, values: dict) -> list[str]:
    """Ghi gia tri moi vao `controls:` cua file YAML, giu nguyen chu thich. Tra ve cac khoa da ghi."""
    import re

    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    done = []
    for i, line in enumerate(lines):
        m = re.match(r"^(\s+)(\w+)(:\s*)(\[[^\]]*\]|[^#\n]*?)(\s*#.*)?(\r?\n)?$", line)
        if m and m.group(2) in values and m.group(1):
            head = f"{m.group(1)}{m.group(2)}{m.group(3)}{yaml_value(values[m.group(2)])}"
            comment = m.group(5) or ""
            if comment:  # giu chu thich o cung cot neu du cho
                col = len(m.group(1) + m.group(2) + m.group(3) + m.group(4)) + len(comment) - len(comment.lstrip())
                head += " " * max(1, col - len(head)) + comment.lstrip()
            lines[i] = head + (m.group(6) or "")
            done.append(m.group(2))
    path.write_text("".join(lines), encoding="utf-8")
    return done


def ros_value(v) -> str:
    """Gia tri cho `--ros-args -p name:=value`."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(ros_value(x) for x in v) + "]"
    return str(v)


def launch_controls(controls: dict) -> dict:
    out = dict(controls)
    if "AnalogueGain" in out:
        out.setdefault("AnalogueGainMode", 1)  # gain thu cong (ExposureTime -> camera_ros tu dat ExposureTimeMode manual)
    return out


def sync_server(cfg: dict) -> str | None:
    """Camera server cua dong bo khung hinh (vd. 'pi1/cam0'), None neu tat (muc `frame_sync` cua config)."""
    fs = cfg.get("frame_sync") or {}
    return fs.get("server", "pi1/cam0") if fs.get("enabled") else None


PACED_XML = """IP=$(ip -4 -o addr show eth0 | awk '{{print $4}}' | cut -d/ -f1)
cat > /tmp/fastdds_cam.xml <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<dds xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles">
  <profiles>
    <transport_descriptors>
      <transport_descriptor>
        <transport_id>wired_udp</transport_id>
        <type>UDPv4</type>
        <interfaceWhiteList><address>$IP</address></interfaceWhiteList>
      </transport_descriptor>
    </transport_descriptors>
    <participant profile_name="wired_paced" is_default_profile="true">
      <rtps>
        <userTransports><transport_id>wired_udp</transport_id></userTransports>
        <useBuiltinTransports>false</useBuiltinTransports>
        <flow_controller_descriptor_list>
          <flow_controller_descriptor>
            <name>paced</name>
            <scheduler>FIFO</scheduler>
            <max_bytes_per_period>{bytes_per_ms}</max_bytes_per_period>
            <period_ms>1</period_ms>
          </flow_controller_descriptor>
        </flow_controller_descriptor_list>
      </rtps>
    </participant>
    <data_writer profile_name="paced_writer" is_default_profile="true">
      <qos>
        <publishMode>
          <kind>ASYNCHRONOUS</kind>
          <flow_controller_name>paced</flow_controller_name>
        </publishMode>
      </qos>
    </data_writer>
  </profiles>
</dds>
EOF
export FASTRTPS_DEFAULT_PROFILES_FILE=/tmp/fastdds_cam.xml FASTDDS_DEFAULT_PROFILES_FILE=/tmp/fastdds_cam.xml
export RMW_FASTRTPS_PUBLICATION_MODE=AUTO   # de publishMode trong XML co hieu luc"""


def start_script(size, quality: int, controls: dict, server: str | None = None, pace_mbps: float | None = None) -> str:
    """Lenh bash chay tren Pi: tat camera_node cu, bat 2 node voi cau hinh chung (giong ~/start_cameras.sh).
    server (vd. 'pi1/cam0'): bat dong bo khung hinh libcamera, camera do SyncMode=1 (server), con lai 2 (client);
    tren Pi co server, camera client bat truoc.
    pace_mbps: gioi han toc do gui moi camera (flow controller FastDDS, profile sinh ra /tmp/fastdds_cam.xml);
    None/0 = dung ~/.ros/fastdds_wired.xml (gui het khung ngay lap tuc)."""
    w, h = size
    params = " ".join(f"-p '{k}:={ros_value(v)}'" for k, v in launch_controls(controls).items())
    dds = (PACED_XML.format(bytes_per_ms=int(pace_mbps * 1e6 / 8 / 1000)) if pace_mbps else
           "export FASTRTPS_DEFAULT_PROFILES_FILE=$HOME/.ros/fastdds_wired.xml "
           "FASTDDS_DEFAULT_PROFILES_FILE=$HOME/.ros/fastdds_wired.xml")
    return f"""source /opt/ros/jazzy/setup.bash; source ~/ros2_ws/install/setup.bash
{dds}
N=$(hostname); BIN=$HOME/ros2_ws/install/camera_ros/lib/camera_ros/camera_node; S="{server or ''}"
pkill -INT -x camera_node; sleep 2; pkill -9 -x camera_node
ORDER="0 1"; [ "$S" = "$N/cam0" ] && ORDER="1 0"
for c in $ORDER; do
  SYNC=""; [ -n "$S" ] && SYNC="-p SyncMode:=$([ "$S" = "$N/cam$c" ] && echo 1 || echo 2)"
  nohup $BIN --ros-args -r __ns:=/$N/cam$c -p camera:=$c -p sensor_mode:=1640:1232 -p width:={w} -p height:={h} \\
    -p jpeg_quality:={quality} -p frame_id:=${{N}}_cam$c {params} $SYNC > /tmp/cam$c.log 2>&1 < /dev/null &
  sleep 3   # 2 node cung liet ke camera mot luc co the dung do nhau
done
sleep 3; echo "$N: $(pgrep -c -x camera_node) camera node, {w}x{h} q{quality}, cau hinh chung${{S:+, dong bo khung (server $S)}}"
"""


def start_pis(hosts: list[str], command: str, user: str, server_host: str | None = None) -> bool:
    """Bat camera tren cac Pi; Pi co camera server dong bo bat sau cung (client phai chay truoc server)."""
    first = [h for h in hosts if h != server_host]
    ok = ssh_all(first, command, user, timeout=90) if first else True
    if server_host in hosts:
        ok = ssh_all([server_host], command, user, timeout=90) and ok
    return ok


STOP_SCRIPT = "pkill -INT -x camera_node; sleep 2; pkill -9 -x camera_node; echo stopped"


def mismatch(meta: dict, controls: dict) -> list[str]:
    """Khac biet giua metadata thuc te cua camera va cau hinh (rong = dung cau hinh)."""
    if not meta:
        return ["chua co metadata"]
    out = []
    if "ExposureTime" in controls and "ExposureTime" in meta:
        want, got = controls["ExposureTime"], meta["ExposureTime"]
        if abs(got - want) > max(60, 0.03 * want):
            out.append(f"ExposureTime {got} != {want}")
    if "AnalogueGain" in controls and "AnalogueGain" in meta:
        want, got = controls["AnalogueGain"], meta["AnalogueGain"]
        if abs(got - want) > 0.03 * want:
            out.append(f"AnalogueGain {got:.2f} != {want}")
    if controls.get("AwbEnable") is False and "ColourGains" in controls and "ColourGains" in meta:
        if any(abs(a - b) > 0.02 for a, b in zip(meta["ColourGains"], controls["ColourGains"])):
            out.append(f"ColourGains {meta['ColourGains']} != {controls['ColourGains']}")
    return out


# ------------------------------------------------------------------ mang + DDS

def wired_ip(probe: str = PI_HOSTS[0]) -> str | None:
    """IP cua PC ma Windows dung de di toi Pi (khong gui goi nao). None neu khong thuoc 192.168.1.x."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect((probe, 7400))
            ip = s.getsockname()[0]
        except OSError:
            return None
    return ip if ip.startswith(SUBNET) else None


def use_fastdds(ip: str) -> Path:
    """Chuyen process nay sang FastDDS chi tren card co IP `ip`. Phai goi truoc `import rclpy`."""
    xml = Path(tempfile.gettempdir()) / "fastdds_pi_rig.xml"
    xml.write_text(FASTDDS_XML.format(ip=ip), encoding="utf-8")
    os.environ["RMW_IMPLEMENTATION"] = "rmw_fastrtps_cpp"
    os.environ["FASTDDS_DEFAULT_PROFILES_FILE"] = str(xml)
    os.environ["FASTRTPS_DEFAULT_PROFILES_FILE"] = str(xml)
    os.environ.setdefault("ROS_DOMAIN_ID", "0")  # Pi khong dat ROS_DOMAIN_ID -> 0
    return xml


# ------------------------------------------------------------------ SSH tren 4 Pi

def _ssh_env() -> dict:
    env = dict(os.environ)
    pw = os.environ.get("PI_SSH_PASSWORD")
    if pw:
        askpass = Path(tempfile.gettempdir()) / "pi_cams_askpass.cmd"
        askpass.write_text(f"@echo {pw}\r\n", encoding="ascii")
        env.update(SSH_ASKPASS=str(askpass), SSH_ASKPASS_REQUIRE="force", DISPLAY="none")
    return env


def ssh_all(hosts: list[str], command: str, user: str = "pi", timeout: float = 60) -> bool:
    env = _ssh_env()
    interactive = "PI_SSH_PASSWORD" not in os.environ

    def run(host):
        cmd = ["ssh", "-o", "ConnectTimeout=5", "-o", "StrictHostKeyChecking=accept-new", f"{user}@{host}", command]
        try:
            r = subprocess.run(cmd, env=env, timeout=timeout, text=True,
                               stdin=None if interactive else subprocess.DEVNULL, capture_output=not interactive)
            out = (r.stdout or "").strip().splitlines()[-1:] if not interactive else []
            return host, r.returncode == 0, " ".join(out) or (r.stderr or "").strip()[-200:]
        except (subprocess.TimeoutExpired, FileNotFoundError) as e:
            return host, False, str(e)

    if interactive:  # go mat khau lan luot tung Pi
        results = [run(h) for h in hosts]
    else:
        with ThreadPoolExecutor(len(hosts)) as ex:
            results = list(ex.map(run, hosts))
    for host, ok, msg in results:
        print(f"  {host}: {'OK' if ok else 'LOI'} {msg}")
    return all(ok for _, ok, _ in results)


# ------------------------------------------------------------------ ROS

class Feed:
    """Anh JPEG moi nhat + dem fps cua mot camera (ghi tu thread ROS, doc tu thread Qt)."""

    def __init__(self, name: str):
        self.name = name
        self.lock = threading.Lock()
        self.jpeg: bytes | None = None
        self.stamp = 0.0       # thoi diem chup theo dong ho Pi (s)
        self.received = 0.0    # thoi diem nhan theo dong ho PC (s)
        self.seq = 0
        self.fps = 0.0
        self._mark = (time.perf_counter(), 0)  # (thoi diem, seq) cua lan tinh fps truoc
        self.meta: dict = {}   # metadata libcamera cua khung moi nhat (ExposureTime, AnalogueGain, ...)
        self.stamps: deque = deque(maxlen=90)  # timestamp cam bien cac khung gan day (do dong bo)
        self.frames: deque = deque(maxlen=8)   # (stamp, received, jpeg) ~0.25 s gan nhat: ghep bo anh cung timestamp

    def put(self, data: bytes, stamp: float) -> None:
        now = time.time()
        with self.lock:
            self.jpeg, self.stamp, self.received = data, stamp, now
            self.seq += 1
            self.stamps.append(stamp)
            self.frames.append((stamp, now, data))

    def recent_stamps(self) -> list[float]:
        with self.lock:
            return list(self.stamps)

    def recent_frames(self) -> list[tuple[float, float, bytes]]:
        with self.lock:
            return list(self.frames)

    def set_meta(self, meta: dict) -> None:
        with self.lock:
            self.meta = meta

    def get_meta(self) -> dict:
        with self.lock:
            return dict(self.meta)

    def latest(self):
        """(jpeg, seq) khong dung den bo dem fps (cho thread do bang calib)."""
        with self.lock:
            return self.jpeg, self.seq

    def get(self):
        with self.lock:
            t, seq0 = self._mark
            now = time.perf_counter()
            if now - t >= 2.0:  # so khung moi trong ~2 s (khong phu thuoc callback den don cuc)
                self.fps = (self.seq - seq0) / (now - t)
                self._mark = (now, self.seq)
            return self.jpeg, self.seq, self.fps, self.stamp, self.received


def sync_offsets(feeds: dict, ref: str, window: float = 1.0) -> dict[str, tuple[float, float]]:
    """{camera: (lech ms, dao dong ms)} thoi diem chup cua moi camera so voi khung gan nhat cua camera `ref`, theo
    timestamp cam bien (gio he thong cua tung Pi, camera_ros quy SensorTimestamp ve gio he thong). Lech tinh theo
    modulo chu ky khung, trung vi tren cac khung trong `window` giay cuoi. Chi dung khi dong ho cac Pi khop nhau (PTP)."""
    import numpy as np

    rs = np.array(feeds[ref].recent_stamps()) if ref in feeds else np.array([])
    if len(rs) < 5:
        return {}
    T = float(np.median(np.diff(rs)))
    out = {}
    for name, f in feeds.items():
        st = np.array(f.recent_stamps())
        if len(st) < 5 or T <= 0:
            continue
        st = st[st >= st[-1] - window]
        i = np.clip(np.searchsorted(rs, st), 1, len(rs) - 1)
        near = np.where(np.abs(st - rs[i - 1]) < np.abs(st - rs[i]), rs[i - 1], rs[i])
        d = (st - near + T / 2) % T - T / 2
        out[name] = (float(np.median(d)) * 1000, float(np.percentile(np.abs(d - np.median(d)), 90)) * 1000)
    return out


def parse_meta(values) -> dict:
    """KeyValue cua camera_ros (/diagnostics) -> dict so."""
    import re

    out = {}
    for kv in values:
        nums = re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", kv.value)
        if kv.key in ("ExposureTime", "FrameDuration", "ColourTemperature") and nums:
            out[kv.key] = int(float(nums[0]))
        elif kv.key in ("AnalogueGain", "DigitalGain", "Lux") and nums:
            out[kv.key] = float(nums[0])
        elif kv.key == "ColourGains" and len(nums) >= 2:
            out[kv.key] = [round(float(nums[0]), 3), round(float(nums[1]), 3)]
        elif kv.key == "SyncReady":  # chi co khi SyncMode != 0
            out[kv.key] = kv.value.strip().lower() in ("true", "1")
        elif kv.key == "ScalerCrop" and len(nums) >= 4:  # "(x, y)/wxh": vung cam bien duoc dung (FOV)
            out[kv.key] = [int(float(n)) for n in nums[:4]]
    return out


def start_ros(topics: dict[str, str]):
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from diagnostic_msgs.msg import DiagnosticArray
    from sensor_msgs.msg import CompressedImage

    rclpy.init()
    node = Node("pi_cams_viewer")
    feeds = {name: Feed(name) for name in topics}
    for name, topic in topics.items():
        feed = feeds[name]
        node.create_subscription(
            CompressedImage, topic,
            lambda m, f=feed: f.put(bytes(m.data), m.header.stamp.sec + m.header.stamp.nanosec * 1e-9),
            qos_profile_sensor_data)  # best effort: khop ca publisher reliable lan best effort
    by_frame = {name.replace("/", "_"): feed for name, feed in feeds.items()}  # frame_id = piN_camK

    def on_diag(msg):
        feed = by_frame.get(msg.header.frame_id)
        if feed is not None and msg.status:
            feed.set_meta(parse_meta(msg.status[0].values))

    node.create_subscription(DiagnosticArray, "/diagnostics", on_diag, 20)  # camera_ros: metadata moi khung
    ex = SingleThreadedExecutor()
    ex.add_node(node)
    thread = threading.Thread(target=ex.spin, daemon=True)
    thread.start()

    def stop():
        ex.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()

    return node, feeds, stop


def missing_pis(node, topics: dict[str, str], wait: float = 4.0) -> list[int]:
    """So thu tu cac Pi chua co publisher nao sau `wait` giay discovery (node dang duoc spin o thread khac)."""
    end = time.time() + wait
    pending = set(topics)
    while time.time() < end and pending:
        pending = {n for n in pending if node.count_publishers(topics[n]) == 0}
        time.sleep(0.25)
    by_pi: dict[int, list[bool]] = {}
    for name, topic in topics.items():
        by_pi.setdefault(int(name.split("/")[0][2:]), []).append(name in pending)
    return sorted(p for p, flags in by_pi.items() if all(flags))


def set_controls(node, cams: list[str], updates: dict, cache: dict | None = None) -> dict:
    """Dat tham so tren cac node /piN/camK/camera, TUNG tham so mot (ca camera song song).
    `cache`: dict giu client giua cac lan goi (thanh truot goi lien tuc)."""
    from rclpy.parameter import Parameter
    from rcl_interfaces.srv import SetParameters

    own = cache is None
    cache = {} if own else cache
    for c in cams:
        if c not in cache:
            cache[c] = node.create_client(SetParameters, f"/{c}/camera/set_parameters")
    clients = {c: cache[c] for c in cams}
    results: dict[str, list[str]] = {c: [] for c in cams}
    for c, cli in clients.items():
        if not cli.service_is_ready() and not cli.wait_for_service(timeout_sec=3.0):
            results[c].append("khong thay node")
    for key, value in updates.items():
        msg = Parameter(key, value=coerce(key, value)).to_parameter_msg()
        futures = {c: cli.call_async(SetParameters.Request(parameters=[msg]))
                   for c, cli in clients.items() if not results[c]}
        end = time.time() + 5.0
        while time.time() < end and not all(f.done() for f in futures.values()):
            time.sleep(0.02)
        for c, f in futures.items():
            r = f.result().results[0] if f.done() else None
            if r is None or not r.successful:
                results[c].append(f"{key}: {r.reason if r else 'timeout'}")
        time.sleep(0.15)  # >= 1 khung: camera_ros bo qua gia tri chua kip ap neu co gia tri moi den
    if own:
        for cli in clients.values():
            node.destroy_client(cli)
    return results


class CameraController:
    """Gui thay doi tu thanh truot o thread rieng; gop cac gia tri lien tiep cua cung 1 tham so (chi gui gia tri moi nhat)."""

    def __init__(self, node, cams: list[str], controls: dict):
        self.node, self.cams = node, cams
        self.state = {c: dict(controls) for c in cams}  # gia tri da yeu cau cho tung camera
        self.lock = threading.Lock()
        self.event = threading.Event()
        self.pending: dict = {}
        self.clients: dict = {}
        self.status = ""
        threading.Thread(target=self._run, daemon=True).start()

    def request(self, cams: list[str], key: str, values: dict) -> None:
        """values: {camera: gia tri}. Gop theo (nhom camera, tham so)."""
        with self.lock:
            for c in cams:
                self.state[c][key] = values[c]
            self.pending[(tuple(cams), key)] = dict(values)
        self.event.set()

    def _run(self):
        while True:
            self.event.wait()
            self.event.clear()
            with self.lock:
                jobs = list(self.pending.items())
                self.pending.clear()
            for (cams, key), values in jobs:
                groups: dict = {}
                for c in cams:  # camera cung gia tri -> 1 lan goi song song
                    groups.setdefault(repr(values[c]), []).append(c)
                errs = []
                for group in groups.values():
                    res = set_controls(self.node, group, {key: values[group[0]]}, self.clients)
                    errs += [f"{c}: {'; '.join(e)}" for c, e in res.items() if e]
                self.status = ("LOI " + " | ".join(errs)) if errs else f"Da dat {key} cho {len(cams)} camera"


def print_table(feeds: dict, controls: dict) -> int:
    print(f"{'camera':10s} {'phoi sang':>10s} {'gain':>6s} {'dgain':>6s} {'gain mau R/B':>14s} {'lux':>5s}  kiem tra")
    bad = 0
    for name, feed in feeds.items():
        m = feed.get_meta()
        if not m:
            print(f"{name:10s} {'(khong co du lieu)':>44s}")
            bad += 1
            continue
        diff = mismatch(m, controls)
        bad += bool(diff)
        cg = m.get("ColourGains", [0, 0])
        print(f"{name:10s} {m.get('ExposureTime', 0) / 1000:8.2f}ms {m.get('AnalogueGain', 0):6.2f} {m.get('DigitalGain', 0):6.3f} "
              f"{cg[0]:6.2f} /{cg[1]:5.2f} {m.get('Lux', 0):5.0f}  {'OK' if not diff else '; '.join(diff)}")
    return bad


def list_topics(seconds: float = 4.0) -> None:
    import rclpy
    from rclpy.node import Node

    rclpy.init()
    node = Node("pi_cams_list")
    end = time.time() + seconds
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.2)
    found = sorted(t for t, types in node.get_topic_names_and_types() if "sensor_msgs/msg/CompressedImage" in types)
    print(f"{len(found)} topic CompressedImage:")
    for t in found:
        print(f"  {t}  ({node.count_publishers(t)} publisher)")
    node.destroy_node()
    rclpy.try_shutdown()


# ------------------------------------------------------------------ Qt

def build_window(feeds: dict, columns: int, snapshot_dir: Path, controller: CameraController | None = None,
                 config_path: Path = CONFIG, calib=None, cube=None, extr=None, sync_ref: str | None = None,
                 hands=None):
    from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
    from PySide6.QtGui import QColor, QFont, QImage, QKeySequence, QPainter, QPen, QPixmap, QPolygonF, QShortcut
    from PySide6.QtWidgets import (QCheckBox, QComboBox, QGridLayout, QHBoxLayout, QLabel, QPushButton, QSizePolicy,
                                   QSlider, QVBoxLayout, QWidget)
    import cv2
    import numpy as np

    # Giai ma JPEG + thu nho trong thread pool: 8 camera 1280x960 x 30 fps giai ma tren thread giao dien chi hien
    # duoc ~10 fps. OpenCV nha GIL nen cac thread chay song song that.
    pool = ThreadPoolExecutor(min(8, os.cpu_count() or 4))
    sync_view: dict = {}  # camera -> (lech ms, dao dong ms) so voi camera server dong bo (cap nhat 2 lan/s)

    def decode(name: str, jpeg: bytes, box: tuple[int, int], undistort: bool, half: bool):
        """JPEG -> (QImage vua khung `box`, (rong, cao) anh goc, da khu meo?) hoac None.
        half: giai ma thang o 1/2 (libjpeg, nhanh ~2 lan) khi o hinh nho hon nua anh goc."""
        rgb = calib.undistort(name, jpeg) if undistort else None
        undistorted = rgb is not None
        if undistorted:
            w, h = rgb.shape[1], rgb.shape[0]
        else:
            rgb = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_REDUCED_COLOR_2 if half else cv2.IMREAD_COLOR)
            if rgb is None:
                return None
            w, h = (rgb.shape[1] * 2, rgb.shape[0] * 2) if half else (rgb.shape[1], rgb.shape[0])
        k = min(box[0] / rgb.shape[1], box[1] / rgb.shape[0])
        if k > 0 and abs(k - 1) > 0.01:
            rgb = cv2.resize(rgb, (max(1, round(rgb.shape[1] * k)), max(1, round(rgb.shape[0] * k))),
                             interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
        if not undistorted:
            rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)  # doi mau sau khi thu nho: it diem anh hon
        img = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888).copy()
        return img, (w, h), undistorted

    class Tile(QLabel):
        def __init__(self, feed: Feed):
            super().__init__()
            self.feed, self.seq, self.image = feed, -1, None
            self.src = (0, 0)       # kich thuoc anh goc
            self.job = None         # Future cua lan giai ma dang chay
            self.painted = 0.0      # thoi diem ve o lan cuoi (perf_counter)
            self.undistorted = False
            self.on_click = self.on_double_click = None
            self.selected = None
            self.setMinimumSize(240, 180)
            self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
            self.setAlignment(Qt.AlignCenter)
            self.set_selected(False)
            self.setText(f"{feed.name}\nchua co anh")

        def set_selected(self, on: bool):
            if on != self.selected:
                self.selected = on
                self.setStyleSheet("background:#111; color:#bbb;" + ("border:2px solid #3af;" if on else "border:2px solid #111;"))

        def refresh(self):
            jpeg, seq, fps, stamp, received = self.feed.get()
            stale = jpeg is not None and time.time() - received > 1.0
            fresh = False
            if self.job is not None and self.job.done():
                res, self.job = self.job.result(), None
                if res is not None:
                    self.image, self.src, self.undistorted = res
                    fresh = True
            box = self.contentsRect().size()
            if jpeg is not None and seq != self.seq and self.job is None:  # moi lan chi 1 anh dang giai ma
                self.seq = seq
                half = self.src[0] >= 2 * box.width() and self.src[1] >= 2 * box.height()  # theo kich thuoc anh truoc
                self.job = pool.submit(decode, self.feed.name, jpeg, (box.width(), box.height()),
                                       bool(calib and calib.active and calib.undistort_on), half)
            if self.image is None:
                return
            now = time.perf_counter()
            if not fresh and now - self.painted < 0.25:  # khong co anh moi: chi ve lai chu (fps, mat tin hieu) 4 lan/s
                return
            self.painted = now
            pix = QPixmap.fromImage(self.image)
            if abs(pix.width() - box.width()) > 2 and abs(pix.height() - box.height()) > 2:  # vua doi kich thuoc o
                pix = pix.scaled(box, Qt.KeepAspectRatio, Qt.FastTransformation)
            lag_ms = (received - stamp) * 1000
            info = f"{self.feed.name}  {self.src[0]}x{self.src[1]}  {fps:4.1f} fps"
            if 0 <= lag_ms < 5000:  # chi co nghia khi dong ho Pi va PC dong bo (NTP/PTP); am = lech dong ho
                info += f"  tre {lag_ms:.0f} ms"
            if stale:
                info += "  MAT TIN HIEU"
            m = self.feed.get_meta()
            cam = ""
            if m:
                cg = m.get("ColourGains", [0, 0])
                cam = (f"exp {m.get('ExposureTime', 0) / 1000:.1f} ms  gain {m.get('AnalogueGain', 0):.2f}  "
                       f"R {cg[0]:.2f} B {cg[1]:.2f}")
            p = QPainter(pix)
            p.setFont(QFont("Consolas", 10))
            if calib and calib.active:
                self._draw_calib(p, pix)
            y = pix.height() - (60 if calib and calib.active else 40)
            if cube and cube.active:
                self._draw_cube(p, pix, y)
                y -= 20
                if extr and extr.active:
                    self._draw_extr(p, pix, y)
                    y -= 20
            if hands and hands.active:
                self._draw_hands(p, pix, y)
            p.fillRect(0, 0, pix.width(), 20, QColor(0, 0, 0, 160))
            p.setPen(QColor(255, 80, 80) if stale else QColor(120, 255, 120))
            p.drawText(6, 15, info)
            sv = sync_view.get(self.feed.name)
            if sv is not None:  # lech thoi diem chup so voi camera server (timestamp cam bien)
                text = "sync ref" if self.feed.name == sync_ref else f"sync {sv[0]:+.2f} ms ±{sv[1]:.2f}"
                worst = abs(sv[0]) + sv[1]
                p.setPen(QColor(120, 255, 120) if worst < 1 else QColor(255, 210, 80) if worst < 5 else QColor(255, 90, 90))
                p.drawText(pix.width() - p.fontMetrics().horizontalAdvance(text) - 6, 15, text)
            if cam:
                p.fillRect(0, pix.height() - 20, pix.width(), 20, QColor(0, 0, 0, 160))
                p.setPen(QColor(255, 220, 120))
                p.drawText(6, pix.height() - 5, cam)
            p.end()
            self.setPixmap(pix)

        def _draw_calib(self, p, pix):
            """O luoi da phu (xanh), goc ChArUco dang thay (xanh = dung yen, vang = dang chay), vien trang khi chup."""
            from pi_calib import GRID, TARGET_VIEWS

            v = calib.view(self.feed.name)
            w, h = pix.width(), pix.height()
            if not self.undistorted:
                cw, ch = w / GRID[0], h / GRID[1]
                p.setPen(Qt.NoPen)
                for r, c in zip(*v["grid"].nonzero()):
                    p.fillRect(QRectF(c * cw, r * ch, cw, ch), QColor(0, 200, 0, min(110, 30 + 8 * int(v["grid"][r, c]))))
                if v["corners"] is not None:
                    p.setBrush(QColor(0, 255, 0) if v["still"] else QColor(255, 200, 0))
                    for x, y in v["corners"] * (w / self.src[0]):
                        p.drawEllipse(QPointF(x, y), 3, 3)
            if v["flash"]:
                p.setPen(QPen(QColor(255, 255, 255), 6))
                p.setBrush(Qt.NoBrush)
                p.drawRect(pix.rect())
            text = f"calib {v['n']}/{TARGET_VIEWS} anh  phu {v['cover']:.0%}"
            if v["rms"] is not None:
                text += f"  RMS {v['rms']:.2f} px"
            if self.undistorted:
                text += "  DA KHU MEO"
            p.fillRect(0, h - 40, w, 20, QColor(0, 0, 0, 160))
            p.setPen(QColor(120, 220, 255))
            p.drawText(6, h - 25, text)

        def _draw_cube(self, p, pix, y):
            """Vien tag (xanh = tin cay, cam = nhin qua xien / 2 nghiem gan nhau; net day = mep tren cua tag),
            khoang cach + goc nhin tung tag, khung + truc cube (x do, y xanh la, z xanh duong), dong tom tat o hang y."""
            from pi_cube import MAX_VIEW_DEG, MIN_AMBIGUITY

            r = cube.view(self.feed.name)
            w = pix.width()
            text, warn = "cube: chua thay tag", False
            if r is not None:
                s = w / r["size"][0]
                cb = r["cube"]
                if not self.undistorted:  # toa do diem anh theo anh goc (co meo)
                    if cb:
                        p.setPen(QPen(QColor(0, 220, 255), 1))
                        for a, b in cube.cube.box_edges:
                            p.drawLine(QPointF(*cb["box"][a] * s), QPointF(*cb["box"][b] * s))
                        o = QPointF(*cb["axes"][0] * s)
                        for k, col in enumerate((QColor(255, 60, 60), QColor(60, 255, 60), QColor(80, 140, 255))):
                            p.setPen(QPen(col, 3))
                            p.drawLine(o, QPointF(*cb["axes"][k + 1] * s))
                    fm = p.fontMetrics()
                    labels = []
                    for i, c in sorted(r["found"].items()):
                        tg = r["tags"].get(i)
                        weak = tg is None or tg["view_deg"] > MAX_VIEW_DEG or tg["amb"] < MIN_AMBIGUITY
                        col = QColor(255, 170, 0) if weak else QColor(0, 255, 120)
                        q = c * s
                        p.setBrush(Qt.NoBrush)
                        p.setPen(QPen(col, 2))
                        p.drawPolygon(QPolygonF([QPointF(*v) for v in q]))
                        p.setPen(QPen(col, 4))
                        p.drawLine(QPointF(*q[0]), QPointF(*q[1]))
                        p.setPen(col)
                        tw = fm.horizontalAdvance(str(i))
                        p.drawText(QPointF(q[:, 0].mean() - tw / 2, q[:, 1].mean() + 4), str(i))
                        labels.append((f"tag {i}: " + (f"{tg['dist_mm']:4.0f} mm  {tg['view_deg']:2.0f}°" if tg else "?"), col))
                    if labels:  # danh sach canh cube (cube nho trong anh: chu dat tren tag se che mat tag)
                        pts = np.vstack(list(r["found"].values())) * s
                        lw = max(fm.horizontalAdvance(t) for t, _ in labels) + 8
                        x0 = pts[:, 0].max() + 10
                        if x0 + lw > w:
                            x0 = max(0, pts[:, 0].min() - 10 - lw)
                        y0 = min(max(22, pts[:, 1].min()), y - 17 * len(labels))
                        p.fillRect(QRectF(x0, y0, lw, 17 * len(labels) + 2), QColor(0, 0, 0, 170))
                        for k, (t, col) in enumerate(labels):
                            p.setPen(col)
                            p.drawText(QPointF(x0 + 4, y0 + 14 + 17 * k), t)
                if cb:
                    x, yy, z = cb["t"] * 1000
                    text = (f"cube {cb['dist_mm']:.0f}mm xyz {x:+.0f} {yy:+.0f} {z:.0f}  RMS {cb['rms']:.2f}px  "
                            f"{cb['n']} tag lech {cb['spread_mm']:.1f}mm {cb['spread_deg']:.1f}°")
                    if cb["rms"] > 2.0:  # cac tag khong khop 1 cube: sai bo cuc mat / kich thuoc trong config
                        text, warn = (f"cube: RMS {cb['rms']:.0f}px, cac tag khong khop 1 cube -> sai bo cuc mat / "
                                      f"kich thuoc trong config? (xem thanh duoi, phim L)"), True
                elif r["found"] and not r["intr"]:
                    text, warn = f"cube: thay tag {','.join(map(str, sorted(r['found'])))} nhung CHUA CO intrinsic", True
            p.fillRect(0, y, w, 20, QColor(0, 0, 0, 160))
            p.setPen(QColor(255, 90, 90) if warn else QColor(120, 255, 200))
            p.drawText(6, y + 15, text)

        def _draw_extr(self, p, pix, y):
            """Che do extrinsic: trang thai cube tren camera nay (dung yen = duoc chup), vien sang khi vua chup,
            va khi da giai: vi tri cube trong world theo camera nay, lech so voi trung binh cac camera."""
            name, w = self.feed.name, pix.width()
            if time.time() - extr.flash.get(name, 0) < 0.4:
                p.setPen(QPen(QColor(80, 220, 255), 6))
                p.setBrush(Qt.NoBrush)
                p.drawRect(pix.rect())
            state = extr.state(name)
            text = {"still": "extr: cube dung yen", "moving": "extr: cube dang di chuyen",
                    "noisy": "extr: cho cube dung yen ...", "": "extr: khong thay cube"}[state]
            col = QColor(120, 255, 120) if state == "still" else QColor(200, 200, 200)
            res = extr.result
            if res:
                if name not in res["cams"]:
                    text += "  |  CHUA NOI (can 1 lan chup cung camera da noi)"
                    col = QColor(255, 170, 0)
                else:
                    wc = extr.world_cube()
                    if name in wc:
                        x, yy, z = wc[name] * 1000
                        text += f"  |  world {x:+.0f} {yy:+.0f} {z:+.0f} mm"
                        if len(wc) > 1:
                            d = np.linalg.norm(wc[name] - np.mean(list(wc.values()), axis=0)) * 1000
                            text += f"  lech TB {d:.1f} mm"
                            if d > 10:
                                col = QColor(255, 120, 90)
            p.fillRect(0, y, w, 20, QColor(0, 0, 0, 160))
            p.setPen(col)
            p.drawText(6, y + 15, text)

        def _draw_hands(self, p, pix, y):
            """Che do tay 3D: diem MediaPipe 2D cua bo anh vua xu ly (xam; khuyu tay Pose = cham to), khung xuong 3D
            chieu lai (cam = tay phai, xanh = tay trai), dong trang thai camera nay."""
            from pi_hands import BONES, SIDE_VI

            name, w = self.feed.name, pix.width()
            r = hands.get()
            cam = hands.rig.cams.get(name) if hands.rig else None
            text, col = "tay: dang khoi dong ...", QColor(200, 200, 200)
            if cam is None:
                text, col = "tay: camera nay chua co extrinsic (cameras.yaml)", QColor(255, 170, 0)
            elif r is not None:
                s = w / cam.size[0]
                d = r["dets"].get(name)
                if d and not self.undistorted:
                    p.setPen(Qt.NoPen)
                    p.setBrush(QColor(220, 220, 220, 170))
                    for h in d["hands"]:
                        for x, yy in h["px"] * s:
                            p.drawEllipse(QPointF(x, yy), 2, 2)
                    for arm in d["arms"].values():
                        if arm["ve"] > 0.5:
                            p.drawEllipse(QPointF(*arm["elbow"] * s), 5, 5)
                    p.setBrush(Qt.NoBrush)
                parts = []
                for side in hands.visible_sides():
                    P, h = r["proj"].get(name, {}).get(side), r["hands"].get(side)
                    if P is None or h is None:
                        continue
                    c = QColor(255, 140, 40) if side == "Right" else QColor(50, 200, 255)
                    if not self.undistorted:
                        p.setPen(QPen(c, 2))
                        for a, b in BONES:
                            if np.isfinite(P[[a, b]]).all():
                                p.drawLine(QPointF(*P[a] * s), QPointF(*P[b] * s))
                    parts.append(SIDE_VI[side] + ("" if name in h["views"] else " (cam nay khong khop)"))
                if name not in r["cams"]:
                    text, col = "tay: khung cua camera nay lech timestamp / mat khung -> khong vao bo anh", QColor(255, 120, 90)
                else:
                    text = f"tay: {len(d['hands']) if d else 0} ban tay 2D" + ("  |  3D: " + ", ".join(parts) if parts else "")
                    if hands.elbow and d:  # vi sao co / khong co khuyu tay tren camera nay
                        arms = d["arms"].values()
                        seen = sum(a["ve"] > 0.5 and a["inside"] for a in arms)
                        text += ("  |  Pose: khong thay nguoi" if not arms else f"  |  Pose: {seen} khuyu"
                                 + ("" if seen else " (ngoai anh / bi che)"))
                    col = QColor(255, 210, 140)
            p.fillRect(0, y, w, 20, QColor(0, 0, 0, 160))
            p.setPen(col)
            p.drawText(6, y + 15, text)

        def mousePressEvent(self, e):
            if self.on_click:
                self.on_click(self)

        def mouseDoubleClickEvent(self, e):
            if self.on_double_click:
                self.on_double_click(self)

    class RigView(QWidget):
        """Nhin tu tren xuong he world (= cube lan chup dau): camera (cham + truc nhin + goc nhin ngang), vi tri cube
        cac lan chup (o xam), vi tri cube hien tai theo tung camera (cham mau camera)."""
        COLORS = [QColor(255, 99, 99), QColor(255, 180, 60), QColor(90, 220, 90), QColor(80, 170, 255)]

        def __init__(self):
            super().__init__()
            self.setWindowTitle("Bo tri camera - nhin tu tren xuong (world = cube lan chup dau, x do, y xanh la)")
            self.setStyleSheet("background:#111;")
            self.resize(720, 720)

        def paintEvent(self, e):
            from pi_extrinsics import inv_T

            p = QPainter(self)
            p.setRenderHint(QPainter.Antialiasing)
            p.setFont(QFont("Consolas", 9))
            res = extr.result
            W, H = self.width(), self.height()
            if not res:
                p.setPen(QColor(200, 200, 200))
                p.drawText(20, 30, "Chua co ket qua: bat Extrinsic (E) va chup cube dung yen o vai cho")
                p.end()
                return
            cams = {n: inv_T(T) for n, T in res["cams"].items()}
            cubes = [T[:3, 3] for T in res["cubes"].values()]
            pts = np.array([T[:3, 3] for T in cams.values()] + cubes)
            lo, hi = pts[:, :2].min(0) - 0.15, pts[:, :2].max(0) + 0.15
            k = min((W - 220) / (hi[0] - lo[0]), (H - 60) / (hi[1] - lo[1]))  # chua cho chu ben phai camera
            mid = (lo + hi) / 2

            def m2p(v):  # m (x, y) -> diem ve; y huong len
                return QPointF((W - 180) / 2 + (v[0] - mid[0]) * k, (H + 20) / 2 - (v[1] - mid[1]) * k)

            # luoi 100 mm
            p.setPen(QPen(QColor(40, 40, 40), 1))
            for gx in np.arange(np.floor(lo[0] * 10) / 10, hi[0] + 0.1, 0.1):
                p.drawLine(m2p((gx, lo[1])), m2p((gx, hi[1])))
            for gy in np.arange(np.floor(lo[1] * 10) / 10, hi[1] + 0.1, 0.1):
                p.drawLine(m2p((lo[0], gy)), m2p((hi[0], gy)))
            p.setPen(QPen(QColor(255, 70, 70), 2))
            p.drawLine(m2p((0, 0)), m2p((0.1, 0)))
            p.setPen(QPen(QColor(70, 255, 70), 2))
            p.drawLine(m2p((0, 0)), m2p((0, 0.1)))
            p.setPen(QPen(QColor(110, 110, 110), 1))
            p.setBrush(Qt.NoBrush)
            e2 = cube.cube.edge / 2
            for T in res["cubes"].values():
                q = [T[:3, :3] @ np.array([sx * e2, sy * e2, 0]) + T[:3, 3] for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
                p.drawPolygon(QPolygonF([m2p(v) for v in q]))
            wc = extr.world_cube()
            for i, (n, Twc) in enumerate(sorted(cams.items())):
                col = self.COLORS[(int(n.split("/")[0][2:]) - 1) % 4]
                c = Twc[:3, 3]
                K, _d, size = cube.intr.get(n, (None, None, None))
                p.setPen(QPen(col, 1, Qt.DashLine))
                if K is not None:  # tia qua mep trai / phai giua anh -> goc nhin ngang
                    for u in (0, size[0]):
                        ray = Twc[:3, :3] @ np.array([(u - K[0, 2]) / K[0, 0], 0, 1.0])
                        p.drawLine(m2p(c), m2p(c + ray / max(np.linalg.norm(ray[:2]), 1e-6) * 0.25))
                p.setPen(QPen(col, 2))
                z = Twc[:3, 2]
                p.drawLine(m2p(c), m2p(c + z / max(np.linalg.norm(z[:2]), 1e-6) * 0.12))
                p.setBrush(col)
                p.drawEllipse(m2p(c), 5, 5)
                if n in wc:
                    p.drawEllipse(m2p(wc[n]), 3, 3)
                p.setBrush(Qt.NoBrush)
                s = res["std"].get(n, (float("nan"), 0))
                label = f"{n} z{c[2] * 1000:+.0f} ±{s[0]:.0f}mm"
                o = m2p(c)
                p.setPen(col)
                p.drawText(QPointF(o.x() + 8, o.y() - 6), label)
            p.setPen(QColor(220, 220, 220))
            p.drawText(10, 16, f"{extr.summary()}   (luoi 100 mm)")
            p.end()

    class Window(QWidget):
        def __init__(self):
            super().__init__()
            self.setWindowTitle(f"Pi cameras ({len(feeds)})  -  click: chon camera, double-click: phong to, "
                                f"F11: toan man hinh, S: luu anh, Q: thoat")
            self.zoomed = None
            self.setStyleSheet("background:#000; color:#ddd;")
            outer = QVBoxLayout(self)
            outer.setSpacing(2)
            outer.setContentsMargins(2, 2, 2, 2)
            self.grid = grid = QGridLayout()
            grid.setSpacing(2)
            outer.addLayout(grid, 1)
            self.tiles = []
            rows = (len(feeds) + columns - 1) // columns
            for i, feed in enumerate(feeds.values()):
                tile = Tile(feed)
                # cot = Pi, hang = camera (feeds sap xep pi1/cam0, pi1/cam1, pi2/cam0, ...)
                tile.home = (i % rows, i // rows)
                grid.addWidget(tile, *tile.home)
                tile.on_click = lambda t: self.select_camera(t.feed.name)
                tile.on_double_click = self.toggle_zoom
                self.tiles.append(tile)
            self.controls_bar = self.calib_bar = self.calib_btn = self.cube_bar = self.cube_btn = None
            self.extr_bar = self.extr_btn = self.rig_view = None
            if controller:
                self.controls_bar = self._build_controls()
                outer.addWidget(self.controls_bar)
            if calib:
                self.calib_bar = self._build_calib()
                self.calib_bar.setVisible(False)
                outer.addWidget(self.calib_bar)
            if cube:
                self.cube_bar = self._build_cube()
                self.cube_bar.setVisible(False)
                outer.addWidget(self.cube_bar)
                self._layout_t = 0.0
            if extr:
                self.extr_bar = self._build_extr()
                self.extr_bar.setVisible(False)
                outer.addWidget(self.extr_bar)
                self.rig_view = RigView()
                self._extr_t = 0.0
            self.hands_bar = self.hands_btn = self.hand_view = None
            if hands:
                self.hands_bar = self._build_hands()
                self.hands_bar.setVisible(False)
                outer.addWidget(self.hands_bar)
                self._hands_t = 0.0
            self.timer = QTimer(self)
            self.timer.timeout.connect(self._tick)
            self.timer.start(15)  # lay anh vua giai ma xong som; o chi ve lai khi co anh moi
            keymap = [(("Q",), self.close), (("S",), self.snapshot), (("F11", "F"), self.toggle_fullscreen),
                      (("Esc",), self.escape)]
            if calib:
                keymap += [((str(i + 1),), lambda i=i: self.select_pi(i)) for i in range(len(feeds) // 2)]
                keymap += [(("C",), self.toggle_calib), (("Space",), self.space),
                           (("Return", "Enter"), self.calib_run), (("U",), lambda: self.undist_box.toggle())]
            if cube:
                keymap += [(("T",), self.toggle_cube), (("L",), self.print_layout)]
            if extr:
                keymap += [(("E",), self.toggle_extr), (("Backspace",), self.extr_undo), (("V",), self.show_rig)]
                if not calib:
                    keymap += [(("Space",), self.space)]
            if hands:
                keymap += [(("H",), self.toggle_hands)]
            for keys, fn in keymap:
                for k in keys:
                    QShortcut(QKeySequence(k), self, activated=fn)
            self.resize(4 * 400, 2 * 300 + 70)

        # ---------- thanh chinh tham so
        def _build_controls(self):
            bar = QWidget()
            bar.setStyleSheet("QWidget{background:#1b1b1b; color:#ddd;} QComboBox,QPushButton{padding:3px 8px;}")
            h = QHBoxLayout(bar)
            h.setContentsMargins(8, 4, 8, 4)
            self.cam_box = QComboBox()
            self.cam_box.addItem(f"Tat ca ({len(feeds)} camera)", list(feeds))
            for name in feeds:
                self.cam_box.addItem(name, [name])
            self.param_box = QComboBox()
            for spec in SLIDERS:
                self.param_box.addItem(spec[0], spec)
            self.slider = QSlider(Qt.Horizontal)
            self.slider.setMinimumWidth(300)
            self.value_label = QLabel()
            self.value_label.setMinimumWidth(80)
            self.value_label.setStyleSheet("font: bold 11pt Consolas; color:#ffd479;")
            reset_btn = QPushButton("Ve config")
            save_btn = QPushButton("Luu config")
            self.status_label = QLabel()
            self.status_label.setStyleSheet("color:#8a8;")
            self.status_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)  # chu dai khong noi rong cua so
            for w in (QLabel("Camera"), self.cam_box, QLabel("Tham so"), self.param_box):
                h.addWidget(w)
            h.addWidget(self.slider, 1)
            for w in (self.value_label, reset_btn, save_btn):
                h.addWidget(w)
            if calib:
                self.calib_btn = QPushButton("Calib (C)")
                self.calib_btn.setCheckable(True)
                self.calib_btn.setFocusPolicy(Qt.NoFocus)
                self.calib_btn.clicked.connect(lambda on: self.toggle_calib(on))
                h.addWidget(self.calib_btn)
            if cube:
                self.cube_btn = QPushButton("Cube (T)")
                self.cube_btn.setCheckable(True)
                self.cube_btn.setFocusPolicy(Qt.NoFocus)
                self.cube_btn.clicked.connect(lambda on: self.toggle_cube(on))
                h.addWidget(self.cube_btn)
            if extr:
                self.extr_btn = QPushButton("Extrinsic (E)")
                self.extr_btn.setCheckable(True)
                self.extr_btn.setFocusPolicy(Qt.NoFocus)
                self.extr_btn.clicked.connect(lambda on: self.toggle_extr(on))
                h.addWidget(self.extr_btn)
            if hands:
                self.hands_btn = QPushButton("Tay 3D (H)")
                self.hands_btn.setCheckable(True)
                self.hands_btn.setFocusPolicy(Qt.NoFocus)
                self.hands_btn.clicked.connect(lambda on: self.toggle_hands(on))
                h.addWidget(self.hands_btn)
            if sync_ref:
                self.sync_label = QLabel()
                self.sync_label.setStyleSheet("font: 10pt Consolas;")
                h.addWidget(self.sync_label)
            h.addWidget(self.status_label)
            self._loading = False
            self.cam_box.currentIndexChanged.connect(self._load_slider)
            self.param_box.currentIndexChanged.connect(self._load_slider)
            self.slider.valueChanged.connect(self._slider_moved)
            reset_btn.clicked.connect(self.reset_to_config)
            save_btn.clicked.connect(self.save_to_config)
            self._load_slider()
            return bar

        # ---------- thanh calib ChArUco (hien khi bat che do calib)
        def _build_calib(self):
            bar = QWidget()
            bar.setStyleSheet("QWidget{background:#14202a; color:#cde;} QPushButton{padding:3px 8px;}")
            h = QHBoxLayout(bar)
            h.setContentsMargins(8, 4, 8, 4)
            self.auto_box = QCheckBox("Tu chup")
            self.auto_box.setChecked(calib.auto)
            self.auto_box.toggled.connect(lambda on: setattr(calib, "auto", on))
            self.undist_box = QCheckBox("Khu meo (U)")
            self.undist_box.toggled.connect(lambda on: setattr(calib, "undistort_on", on))
            shot_btn = QPushButton("Chup (Space)")
            shot_btn.clicked.connect(self.calib_capture)
            self.run_btn = QPushButton("Calibrate (Enter)")
            self.run_btn.clicked.connect(self.calib_run)
            clear_btn = QPushButton("Xoa anh")
            clear_btn.clicked.connect(self.calib_clear)
            # Calib tung Pi: chi 2 camera cua Pi dang chon hien to, duoc do bang va chup (phim 1..4)
            self.pi_box = QComboBox()
            for pi in dict.fromkeys(n.split("/")[0] for n in feeds):
                self.pi_box.addItem(f"{pi} ({pi[2:]})", [n for n in feeds if n.startswith(pi + "/")])
            self.pi_box.addItem(f"Tat ca ({len(feeds)} camera)", list(feeds))
            self.pi_box.currentIndexChanged.connect(lambda *_: self._apply_calib_view())
            self.calib_status = QLabel()
            self.calib_status.setStyleSheet("color:#8bd;")
            self.calib_status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            for w in (self.pi_box, self.auto_box, self.undist_box, shot_btn, self.run_btn, clear_btn):
                w.setFocusPolicy(Qt.NoFocus)  # de Space/Enter luon la phim tat cua cua so
            for w in (QLabel(calib.board.describe()), QLabel("Pi"), self.pi_box, self.auto_box, shot_btn, self.run_btn,
                      self.undist_box, clear_btn):
                h.addWidget(w)
            h.addWidget(self.calib_status, 1)
            return bar

        # ---------- thanh do cube AprilTag (hien khi bat che do cube)
        def _build_cube(self):
            bar = QWidget()
            bar.setStyleSheet("QWidget{background:#142a20; color:#cfe;} QPushButton{padding:3px 8px;}")
            h = QHBoxLayout(bar)
            h.setContentsMargins(8, 4, 8, 4)
            layout_btn = QPushButton("In bo cuc (L)")
            layout_btn.setFocusPolicy(Qt.NoFocus)
            layout_btn.clicked.connect(self.print_layout)
            self.cube_status = QLabel()
            self.cube_status.setStyleSheet("color:#9d9;")
            self.cube_status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            h.addWidget(QLabel(cube.describe()))
            h.addWidget(layout_btn)
            h.addWidget(self.cube_status, 1)
            return bar

        def toggle_cube(self, on=None):
            cube.active = (not cube.active) if on is None else bool(on)
            self.cube_bar.setVisible(cube.active)
            if self.cube_btn:
                self.cube_btn.setChecked(cube.active)
            for t in self.tiles:
                t.painted = 0.0  # ve lai ngay (them/bo lop cube)

        def print_layout(self):
            if cube and cube.active:
                text, faces = cube.layout_report()
                print(text + ("\nDan vao muc cube: cua config/pi_cams.yaml:\n" + faces if faces else ""), flush=True)
                self.cube_status.setText(text + ("  -> da in YAML ra terminal" if faces else ""))

        # ---------- thanh extrinsic tu cube (hien khi bat che do extrinsic)
        def _build_extr(self):
            bar = QWidget()
            bar.setStyleSheet("QWidget{background:#2a2014; color:#fec;} QPushButton{padding:3px 8px;}")
            h = QHBoxLayout(bar)
            h.setContentsMargins(8, 4, 8, 4)
            auto = QCheckBox("Tu chup")
            auto.setChecked(extr.auto)
            auto.toggled.connect(lambda on: setattr(extr, "auto", on))
            shot = QPushButton("Chup (Space)")
            shot.clicked.connect(self.extr_capture)
            undo = QPushButton("Bo lan cuoi (Backspace)")
            undo.clicked.connect(self.extr_undo)
            clear = QPushButton("Xoa het")
            clear.clicked.connect(extr.reset)
            rig = QPushButton("Bo tri (V)")
            rig.clicked.connect(self.show_rig)
            self.extr_status = QLabel()
            self.extr_status.setStyleSheet("color:#fd9;")
            self.extr_status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            for w in (auto, shot, undo, clear, rig):
                w.setFocusPolicy(Qt.NoFocus)
                h.addWidget(w)
            h.addWidget(self.extr_status, 1)
            return bar

        def toggle_extr(self, on=None):
            extr.active = (not extr.active) if on is None else bool(on)
            self.extr_bar.setVisible(extr.active)
            if self.extr_btn:
                self.extr_btn.setChecked(extr.active)
            if extr.active:
                if not cube.active:
                    self.toggle_cube(True)
                if not extr.snaps:
                    extr.status = ("Dat cube dung yen o giua ban (lan chup dau = goc he world), roi doi cho / xoay cube "
                                   "10-20 lan; moi lan cube dung yen ~1 s tren >= 2 camera thi tu chup.")
                self.show_rig()
            for t in self.tiles:
                t.painted = 0.0

        def space(self):
            if extr and extr.active:
                self.extr_capture()
            elif calib:
                self.calib_capture()

        def extr_capture(self):
            n = extr.capture()
            if n:
                extr.status = f"Chup {n} camera dang thay cube dung yen, dang giai ..."

        def extr_undo(self):
            if extr and extr.active:
                extr.drop_last()
                extr.status = f"Da bo lan chup cuoi, con {len(extr.snaps)}"

        def show_rig(self):
            if self.rig_view:
                self.rig_view.show()
                self.rig_view.raise_()

        # ---------- tay 3D (MediaPipe + triangulate, tools/pi_hands.py)
        def _build_hands(self):
            bar = QWidget()
            bar.setStyleSheet("QWidget{background:#2a1424; color:#fce;} QPushButton,QComboBox{padding:3px 8px;}")
            h = QHBoxLayout(bar)
            h.setContentsMargins(8, 4, 8, 4)
            self.side_box = QComboBox()
            for label, key in (("Ca hai tay", "both"), ("Tay phai", "right"), ("Tay trai", "left")):
                self.side_box.addItem(label, key)
            self.side_box.setCurrentIndex(max(0, self.side_box.findData(hands.side)))
            self.side_box.currentIndexChanged.connect(lambda *_: setattr(hands, "side", self.side_box.currentData()))
            elbow = QCheckBox("Khuyu tay (Pose)")
            elbow.setChecked(hands.elbow)
            elbow.toggled.connect(lambda on: setattr(hands, "elbow", on))
            view = QPushButton("Cua so 3D")
            view.clicked.connect(self.show_hands_view)
            self.hands_status = QLabel()
            self.hands_status.setStyleSheet("color:#f9d; font: 9pt Consolas;")
            self.hands_status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            for w in (self.side_box, elbow, view):
                w.setFocusPolicy(Qt.NoFocus)
                h.addWidget(w)
            h.addWidget(self.hands_status, 1)
            return bar

        def toggle_hands(self, on=None):
            on = (not hands.active) if on is None else bool(on)
            hands.set_active(on)
            self.hands_bar.setVisible(on)
            if self.hands_btn:
                self.hands_btn.setChecked(on)
            if on:
                self.show_hands_view()
            for t in self.tiles:
                t.painted = 0.0

        def show_hands_view(self):
            if self.hand_view is None:
                try:
                    from pi_hands import make_view

                    self.hand_view = make_view(hands)
                    # 2 o chon tay (thanh duoi + cua so 3D) cung chi 1 gia tri hands.side
                    self.hand_view.side_box.currentIndexChanged.connect(
                        lambda *_: self.side_box.setCurrentIndex(self.side_box.findData(hands.side)))
                    self.side_box.currentIndexChanged.connect(
                        lambda *_: self.hand_view.side_box.setCurrentIndex(self.hand_view.side_box.findData(hands.side)))
                except ImportError as e:
                    hands.status = f"Khong mo duoc cua so 3D ({e}): chay `pixi install`"
                    return
            self.hand_view.show()
            self.hand_view.raise_()

        def closeEvent(self, e):
            for w in (self.rig_view, self.hand_view):
                if w is not None:
                    w.close()
            if hands:
                hands.active = False
            super().closeEvent(e)

        def toggle_calib(self, on=None):
            calib.active = (not calib.active) if on is None else bool(on)
            self.calib_bar.setVisible(calib.active)
            if self.calib_btn:
                self.calib_btn.setChecked(calib.active)
            if calib.active and not calib.status:
                calib.status = calib.hint
            self._apply_calib_view()

        def pi_cams(self) -> list[str]:
            """Camera cua Pi dang chon trong che do calib (ca 8 neu chon "Tat ca")."""
            return self.pi_box.currentData()

        def select_pi(self, index: int):
            if calib.active and index < self.pi_box.count():
                self.pi_box.setCurrentIndex(index)

        def _apply_calib_view(self):
            """Calib: chi hien 2 camera cua Pi dang chon, canh nhau, va chi do bang tren 2 camera do. Tat calib: ve luoi."""
            names = self.pi_cams() if calib.active else list(feeds)
            calib.only = set(names) if calib.active else None
            self.zoomed = None
            for t in self.tiles:
                self.grid.removeWidget(t)
            single = calib.active and len(names) < len(feeds)
            for i, t in enumerate(self.tiles):
                show = t.feed.name in names
                if show:
                    self.grid.addWidget(t, *((0, names.index(t.feed.name)) if single else t.home))
                t.setVisible(show)
                t.seq = -1  # ve lai anh (doi kich thuoc o, bo/them khu meo)
            if single:
                calib.status = (f"Calib {names[0].split('/')[0]}: chi {', '.join(names)} duoc do bang va chup. "
                                f"Phim 1-{self.pi_box.count() - 1} doi Pi.")

        def calib_cams(self) -> list[str]:
            """Camera ma Chup/Calibrate/Xoa tac dong: camera dang chon o o "Camera" neu no thuoc Pi dang calib,
            neu khong thi ca cac camera cua Pi dang calib."""
            group = self.pi_cams()
            sel = [c for c in self.selected_cams() if c in group]
            return sel if len(sel) == 1 and len(group) > 1 else group

        def calib_capture(self):
            if calib.active:
                n = calib.capture_now(self.calib_cams())
                calib.status = f"Chup {n} camera dang thay bang" if n else "Khong camera nao dang thay du goc bang"

        def calib_run(self):
            if calib.active and not calib.busy:
                self.run_btn.setEnabled(False)
                calib.calibrate_async(self.calib_cams())

        def calib_clear(self):
            cams = self.calib_cams()
            n = calib.clear(cams)
            calib.status = f"Da xoa {n} anh cua {len(cams)} camera"

        def selected_cams(self) -> list[str]:
            return self.cam_box.currentData() if hasattr(self, "cam_box") else []

        def select_camera(self, name: str):
            if hasattr(self, "cam_box"):
                self.cam_box.setCurrentIndex(self.cam_box.findText(name))

        def _current(self, cam: str, key: str):
            """Gia tri hien tai: metadata thuc te neu co (phoi sang/gain/gain mau), neu khong thi gia tri da dat."""
            meta = feeds[cam].get_meta()
            if key in meta and key in ("ExposureTime", "AnalogueGain", "ColourGains"):
                return meta[key]
            return controller.state[cam].get(key)

        def _load_slider(self, *_):
            label, key, idx, lo, hi, scale, fmt = self.param_box.currentData()
            ref = self.selected_cams()[0]
            v = self._current(ref, key)
            v = v[idx] if idx is not None and v is not None else v
            self._loading = True
            self.slider.setRange(int(round(lo * scale)), int(round(hi * scale)))
            self.slider.setSingleStep(100 if key == "ExposureTime" else 1)
            self.slider.setPageStep(1000 if key == "ExposureTime" else 10)
            if v is not None:
                self.slider.setValue(int(round(v * scale)))
            self._loading = False
            self.value_label.setText(fmt(v) if v is not None else "?")

        def _slider_moved(self, raw: int):
            label, key, idx, lo, hi, scale, fmt = self.param_box.currentData()
            v = raw / scale if scale != 1 else raw
            self.value_label.setText(fmt(v))
            if self._loading:
                return
            cams = self.selected_cams()
            values = {}
            for c in cams:
                if idx is None:
                    values[c] = int(v) if key == "ExposureTime" else float(v)
                else:  # ColourGains [R, B]: giu phan tu con lai cua camera tham chieu (dong bo nhom)
                    cur = list(self._current(cams[0], key) or [1.0, 1.0])
                    cur[idx] = float(v)
                    values[c] = [round(cur[0], 3), round(cur[1], 3)]
            controller.request(cams, key, values)

        def reset_to_config(self):
            cfg = load_config(config_path)["controls"]
            cams = self.selected_cams()
            for key in dict.fromkeys(spec[1] for spec in SLIDERS):
                if key in cfg:
                    controller.request(cams, key, {c: cfg[key] for c in cams})
            self.status_label.setText(f"Dat lai {len(cams)} camera theo {config_path.name}")
            QTimer.singleShot(1500, self._load_slider)

        def save_to_config(self):
            ref = self.selected_cams()[0]
            values = {key: controller.state[ref][key] for key in dict.fromkeys(spec[1] for spec in SLIDERS)
                      if key in controller.state[ref]}
            done = save_controls(config_path, values)
            self.status_label.setText(f"Da luu {len(done)} tham so cua {ref} vao {config_path.name}")

        # ---------- hien thi
        def _update_sync(self):
            """Lech dong bo khung hinh (2 lan/s): tung o + nhan tong o thanh duoi."""
            now = time.perf_counter()
            if not sync_ref or now - getattr(self, "_sync_t", 0.0) < 0.5:
                return
            self._sync_t = now
            sync_view.clear()
            sync_view.update(sync_offsets(feeds, sync_ref))
            if self.controls_bar and sync_view:
                worst = max(abs(o) + j for o, j in sync_view.values())
                col = "#7f7" if worst < 1 else "#fd5" if worst < 5 else "#f66"
                self.sync_label.setText(f"Dong bo: lech toi da {worst:.2f} ms ({len(sync_view)} cam)")
                self.sync_label.setStyleSheet(f"font: 10pt Consolas; color:{col};")
                self.sync_label.setToolTip("Lech thoi diem chup so voi " + sync_ref + " theo timestamp cam bien "
                                           "(trung vi ± dao dong 90 %). Chi dung khi dong ho 4 Pi da khop (PTP).")

        def _tick(self):
            self._update_sync()
            sel = set(self.selected_cams()) if self.controls_bar and self.cam_box.currentIndex() > 0 else set()
            for t in self.tiles:
                t.set_selected(t.feed.name in sel)
                if t.isVisible():
                    t.refresh()
            if self.controls_bar and controller.status:
                self.status_label.setText(controller.status)
                controller.status = ""
            if self.calib_bar:
                if calib.status:
                    self.calib_status.setText(calib.status)
                    self.calib_status.setToolTip(calib.status)
                    calib.status = ""
                self.run_btn.setEnabled(not calib.busy)
            if self.cube_bar and cube.active:
                cube.only = {t.feed.name for t in self.tiles if t.isVisible()}  # chi do camera dang hien
                now = time.perf_counter()
                if now - self._layout_t > 1.0:
                    self._layout_t = now
                    text = cube.status or cube.layout_report()[0]
                    self.cube_status.setText(text)
                    self.cube_status.setToolTip(text)
            if self.extr_bar and extr.active:
                now = time.perf_counter()
                if now - self._extr_t > 0.1:
                    self._extr_t = now
                    extr.tick()
                    text = extr.status or extr.summary()
                    if extr.busy:
                        text = "Dang giai ... " + text
                    wc = extr.world_cube()
                    if len(wc) > 1:
                        m = np.mean(list(wc.values()), axis=0)
                        d = max(np.linalg.norm(v - m) for v in wc.values()) * 1000
                        text = f"Cube hien tai: {len(wc)} camera, lech TB toi da {d:.1f} mm  |  " + text
                    self.extr_status.setText(text)
                    self.extr_status.setToolTip(extr.report() if extr.result else text)
                    if self.rig_view.isVisible():
                        self.rig_view.update()
            if self.hands_bar and hands.active:
                now = time.perf_counter()
                if now - self._hands_t > 0.25:
                    self._hands_t = now
                    text = hands.summary()
                    self.hands_status.setText(text)
                    self.hands_status.setToolTip(text)

        def toggle_zoom(self, tile):
            """Double-click: chi hien 1 camera; double-click lan nua: ve luoi."""
            self.zoomed = None if self.zoomed is tile else tile
            group = self.pi_cams() if calib and calib.active else list(feeds)
            for t in self.tiles:
                t.setVisible(t is self.zoomed if self.zoomed is not None else t.feed.name in group)

        def toggle_fullscreen(self):
            self.showNormal() if self.isFullScreen() else self.showFullScreen()

        def escape(self):  # thoat phong to / toan man hinh truoc, roi moi dong cua so
            if self.zoomed is not None:
                self.toggle_zoom(self.zoomed)
            elif self.isFullScreen():
                self.showNormal()
            else:
                self.close()

        def snapshot(self):
            out = snapshot_dir / time.strftime("%Y%m%d_%H%M%S")
            out.mkdir(parents=True, exist_ok=True)
            n = 0
            for feed in feeds.values():
                jpeg = feed.get()[0]
                if jpeg:
                    (out / f"{feed.name.replace('/', '_')}.jpg").write_bytes(jpeg)
                    n += 1
            print(f"Da luu {n} anh vao {out}")

    return Window()


# ------------------------------------------------------------------ main

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", action="store_true", help="SSH bat lai camera tren cac Pi voi cau hinh chung roi xem")
    ap.add_argument("--show", action="store_true", help="in phoi sang/gain/gain mau thuc te cua tung camera roi thoat")
    ap.add_argument("--set", nargs="+", metavar="KEY=VALUE", help="doi control tren ca 8 camera dang chay roi thoat")
    ap.add_argument("--config", type=Path, default=CONFIG, help="file cau hinh chung (mac dinh config/pi_cams.yaml)")
    ap.add_argument("--stop", action="store_true", help="SSH vao cac Pi tat camera_node roi thoat")
    ap.add_argument("--list", action="store_true", help="liet ke topic CompressedImage roi thoat")
    ap.add_argument("--no-auto", action="store_true", help="khong tu SSH bat lai camera tren Pi chua phat anh / sai cau hinh")
    ap.add_argument("--size", nargs=2, type=int, metavar=("W", "H"), help="kich thuoc anh (mac dinh theo file cau hinh)")
    ap.add_argument("--quality", type=int, help="chat luong JPEG (mac dinh theo file cau hinh)")
    ap.add_argument("--hosts", nargs="+", default=PI_HOSTS, help="IP/ten cac Pi (thu tu = pi1..piN)")
    ap.add_argument("--user", default="pi")
    ap.add_argument("--pis", nargs="+", type=int, default=[1, 2, 3, 4], help="so thu tu Pi trong ten topic")
    ap.add_argument("--pc-ip", help="IP cua PC tren mang Pi (mac dinh tu do: IP 192.168.1.x dung de toi Pi)")
    ap.add_argument("--columns", type=int, default=4)
    ap.add_argument("--calib", action="store_true", help="mo cua so o che do calibrate ChArUco (phim C)")
    ap.add_argument("--cube", action="store_true", help="mo cua so o che do do cube AprilTag (phim T)")
    ap.add_argument("--extrinsics", action="store_true", help="mo cua so o che do extrinsic tu cube (phim E)")
    ap.add_argument("--hands", nargs="?", const="both", choices=["both", "right", "left"],
                    help="mo cua so o che do tay 3D (phim H): ca hai tay (mac dinh), right = chi tay phai, left = chi tay trai")
    ap.add_argument("--elbow", action="store_true",
                    help="tay 3D: them khuyu tay (MediaPipe Pose, cham hon); mac dinh chi ban tay (co tay -> dau ngon)")
    ap.add_argument("--hands-device", choices=["auto", "gpu", "cpu"], default="auto",
                    help="tay 3D: gpu = model MediaPipe dang ONNX tren CUDA, 8 camera 1 lo (can tools/mp_to_onnx.py); "
                         "cpu = MediaPipe Tasks; auto = gpu neu duoc")
    ap.add_argument("--cameras", type=Path,
                    help="cameras.yaml cho tay 3D (mac dinh: moi nhat trong recordings/pi_extrinsics)")
    ap.add_argument("--intrinsics", type=Path,
                    help="intrinsics.yaml cho do cube (mac dinh: session moi nhat trong recordings/pi_calib)")
    ap.add_argument("--calib-resume", nargs="?", type=Path, const=Path("latest"), metavar="DIR",
                    help="calib tiep tu session cu (mac dinh: moi nhat trong recordings/pi_calib): doc lai anh, chup tiep vao do")
    ap.add_argument("--board-pdf", nargs="?", type=Path, const=ROOT.parent / "recordings" / "pi_calib" / "charuco_board.pdf",
                    metavar="FILE", help="ghi PDF A4 cua bang ChArUco trong config (de in) roi thoat")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.stop:
        print("Tat camera tren cac Pi ...")
        return 0 if ssh_all(args.hosts, STOP_SCRIPT, args.user) else 1

    cfg = load_config(args.config)
    if args.board_pdf:
        from pi_calib import board_pdf

        print(f"Da ghi {board_pdf(cfg.get('charuco'), args.board_pdf)}  -> in 100 % (Actual size), do lai thuoc 100 mm")
        return 0
    controls = cfg["controls"]
    size = args.size or cfg.get("size", [1280, 960])
    quality = args.quality or cfg.get("jpeg_quality", 70)
    server = sync_server(cfg)
    start_cmd = start_script(size, quality, controls, server, cfg.get("pace_mbps"))
    server_host = None
    if server and int(server.split("/")[0][2:]) in args.pis:
        server_host = args.hosts[args.pis.index(int(server.split("/")[0][2:]))]

    ip = args.pc_ip or wired_ip(args.hosts[0])
    if ip is None:
        print("PC chua co IP 192.168.1.x tren card Ethernet noi voi cac Pi.\n"
              "Chay 1 lan bang PowerShell (Run as Administrator):\n"
              "  powershell -ExecutionPolicy Bypass -File tools\\setup_pi_network.ps1", file=sys.stderr)
        return 2
    xml = use_fastdds(ip)
    print(f"ROS 2: rmw_fastrtps_cpp, domain {os.environ['ROS_DOMAIN_ID']}, chi dung {ip} ({xml})")

    if args.start:
        print(f"Bat lai camera {size[0]}x{size[1]} q{quality} voi cau hinh chung tren {len(args.hosts)} Pi ...")
        start_pis(args.hosts, start_cmd, args.user, server_host)
    if args.list:
        list_topics()
        return 0

    topics = {f"pi{p}/cam{c}": TOPIC.format(pi=p, cam=c) for p in args.pis for c in (0, 1)}
    node, feeds, stop = start_ros(topics)
    try:
        if args.show or args.set:
            missing_pis(node, topics)
            time.sleep(1.0)
            if args.set:
                import yaml

                updates = {}
                for item in args.set:
                    key, _, raw = item.partition("=")
                    updates[key.strip()] = yaml.safe_load(raw)
                cams = [n for n in topics if node.count_publishers(topics[n]) > 0]
                print(f"Dat {updates} tren {len(cams)} camera (tung tham so mot) ...")
                for cam, errs in set_controls(node, cams, updates).items():
                    if errs:
                        print(f"  {cam}: LOI {'; '.join(errs)}")
                controls = {**controls, **{k: coerce(k, v) for k, v in updates.items()}}
                time.sleep(1.5)  # cho vai khung de metadata cap nhat
            bad = print_table(feeds, controls)
            if args.set and any(d.startswith("ExposureTime") for f in feeds.values() for d in mismatch(f.get_meta(), controls)):
                print("ExposureTime khong doi duoc tren camera dang o phoi sang tu dong (camera_ros chi chuyen sang "
                      "thu cong luc khoi dong) -> chay `pixi run pi-cams -- --start`.")
            if args.set:
                print("Chi doi tam thoi. Muon giu lau dai thi sua config/pi_cams.yaml.")
            return 1 if bad else 0

        from PySide6.QtWidgets import QApplication

        app = QApplication(sys.argv[:1])
        if not args.start and not args.no_auto:
            print("Tim camera tren mang ...")
            missing = missing_pis(node, topics)
            time.sleep(1.0)  # cho metadata cua camera dang chay
            wrong = sorted({int(n.split("/")[0][2:]) for n, f in feeds.items()
                            if node.count_publishers(topics[n]) > 0 and mismatch(f.get_meta(), controls)}
                           - set(missing))
            restart = sorted(set(missing) | set(wrong))
            if restart:
                hosts = [args.hosts[args.pis.index(p)] for p in restart]
                why = [f"pi{p}: {'chua phat anh' if p in missing else 'sai cau hinh'}" for p in restart]
                print(f"{', '.join(why)} -> SSH bat lai camera voi cau hinh chung ...")
                start_pis(hosts, start_cmd, args.user, server_host)
            else:
                print("Ca 8 camera dang phat dung cau hinh chung.")
        controller = CameraController(node, list(feeds), controls)
        try:
            from pi_calib import Calibrator
        except ImportError as e:
            print(f"Khong co OpenCV ({e}) -> tat phan calibrate. Chay `pixi install`.")
            calib = None
        else:
            calib = Calibrator(feeds, cfg.get("charuco"), ROOT.parent / "recordings" / "pi_calib")
            if args.calib_resume:
                root = ROOT.parent / "recordings" / "pi_calib"
                session = args.calib_resume
                if session == Path("latest"):
                    found = sorted(d for d in root.glob("2*_*") if d.is_dir())
                    session = found[-1] if found else None
                if session is None or not Path(session).is_dir():
                    print(f"Khong tim thay session calib {args.calib_resume} (trong {root})")
                else:
                    counts = calib.resume(Path(session))
                    print(f"Calib tiep {session}: " + (", ".join(f"{c} {n} anh" for c, n in sorted(counts.items())) or "chua co anh"))
                args.calib = True
            if quality < 75:
                calib.hint = f"JPEG q{quality}: nen chay lai voi --start --quality 80 khi calib. " + calib.hint
        cube = None
        if calib is not None:  # cung can OpenCV
            from pi_cube import CubeTracker, latest_intrinsics

            intr = args.intrinsics or latest_intrinsics(ROOT.parent / "recordings" / "pi_calib")
            cube = CubeTracker(feeds, cfg.get("cube"), intr)
            print(f"Cube (phim T): {cube.describe()}")
        extr = None
        if cube is not None:
            from pi_extrinsics import ExtrinsicCollector

            extr = ExtrinsicCollector(cube, ROOT.parent / "recordings" / "pi_extrinsics", intr)
        hands = None
        if calib is not None:
            try:
                import mediapipe  # noqa: F401
                from pi_hands import HandTracker
            except ImportError as e:
                print(f"Khong co MediaPipe ({e}) -> tat che do tay 3D. Chay `pixi install`.")
            else:
                hands = HandTracker(feeds, ROOT.parent / "recordings" / "pi_extrinsics", args.cameras, args.hands or "both",
                                    cube, args.hands_device)
                hands.elbow = args.elbow
                print(f"Tay 3D (phim H): {hands.describe()}")
        win = build_window(feeds, args.columns, ROOT.parent / "recordings" / "pi_cams", controller, args.config, calib,
                           cube, extr, server if server in feeds else None, hands)
        win.show()
        if calib and args.calib:
            win.toggle_calib(True)
        if cube and args.cube:
            win.toggle_cube(True)
        if extr and args.extrinsics:
            win.toggle_extr(True)
        if hands and args.hands:
            win.toggle_hands(True)
        return app.exec()
    finally:
        stop()


if __name__ == "__main__":
    sys.exit(main())
