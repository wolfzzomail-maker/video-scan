# -*- coding: utf-8 -*-
"""video_scan 的回归测试：造一段结构已知的视频，看它认不认得出来。

素材（10 秒，320x180，30fps，GOP 30）：
    0–2s   静止图 A（纯色 + 字）
    2–4s   静止图 B —— 跟 A 完全不同 = 场景切换
    4–7s   testsrc2 动画 —— 这一段在动 = 活跃段
    7–10s  静止图 C —— 又换一张

要验的四件事：
  1. 场景切换能认出来（I 帧间隔被打断）
  2. 活跃段只落在动画那 3 秒
  3. **每个静止段都要有代表帧**（这是踩过的坑：静止的信息图在压缩域里
     跟空白没区别，只按「变化量」推荐会整段漏掉）
  4. 推荐帧数远小于总帧数

跑法：python selftest_video_scan.py [工作目录]
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cv2                     # noqa: E402
import numpy as np             # noqa: E402

import video_scan              # noqa: E402

FFMPEG = Path(os.environ.get("FFMPEG") or shutil.which("ffmpeg") or "ffmpeg")

SEGS = [                       # (起, 止, 名字)
    (0.0, 2.0, "A"),
    (2.0, 4.0, "B"),
    (4.0, 7.0, "动画"),
    (7.0, 10.0, "C"),
]


def make_slide(path: Path, bg, fg, text: str):
    img = np.full((180, 320, 3), bg, np.uint8)
    cv2.rectangle(img, (20, 20), (300, 160), fg, 3)
    cv2.putText(img, text, (45, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.1, fg, 3)
    # imwrite 不认中文路径，走 imencode + tofile
    ok, buf = cv2.imencode(".png", img)
    assert ok
    buf.tofile(str(path))


def build(dir_: Path) -> Path:
    dir_.mkdir(parents=True, exist_ok=True)
    make_slide(dir_ / "a.png", (30, 30, 30), (255, 255, 255), "SLIDE-A")
    make_slide(dir_ / "b.png", (200, 220, 255), (10, 10, 90), "SLIDE-B")
    make_slide(dir_ / "c.png", (240, 240, 240), (20, 120, 20), "SLIDE-C")

    out = dir_ / "scan_test.mp4"
    cmd = [
        str(FFMPEG), "-y", "-hide_banner", "-loglevel", "error",
        "-loop", "1", "-framerate", "30", "-t", "2", "-i", str(dir_ / "a.png"),
        "-loop", "1", "-framerate", "30", "-t", "2", "-i", str(dir_ / "b.png"),
        "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=3",
        "-loop", "1", "-framerate", "30", "-t", "3", "-i", str(dir_ / "c.png"),
        "-filter_complex",
        "[0:v]setsar=1[a];[1:v]setsar=1[b];[2:v]setsar=1[c];[3:v]setsar=1[d];"
        "[a][b][c][d]concat=n=4:v=1:a=0[v]",
        "-map", "[v]", "-c:v", "libx264", "-g", "30", "-crf", "18",
        "-pix_fmt", "yuv420p", str(out),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg 失败：{r.stderr[-800:]}")
    return out


def main() -> int:
    dir_ = (Path(sys.argv[1]) if len(sys.argv) > 1
            else Path(tempfile.gettempdir()) / "video_scan_test")
    video = build(dir_)
    info = video_scan.scan(video)
    segs = video_scan.active_segments(info)
    rec = video_scan.recommend(info, segs)
    rec_t = {round(f["t"], 2) for f in rec}

    ok = 0
    bad = []

    def check(name, cond, detail=""):
        nonlocal ok
        if cond:
            ok += 1
            print(f"  [OK]   {name}")
        else:
            bad.append(name)
            print(f"  [FAIL] {name}  {detail}")

    print(f"\n视频 {info['width']}x{info['height']} {info['frames']} 帧 "
          f"{info['duration_s']}s  GOP {info['gop']}")
    print(f"硬切 {[(f['n'], f['t'], f['mad']) for f in info['frames_detail'] if f.get('cut')]}")
    print(f"活跃段 {[(s['start_s'], s['end_s']) for s in segs]}")
    print(f"推荐 {len(rec)} 帧：{sorted(rec_t)}")

    # 1. 场景切换：A→B 和 动画→C 是必然的硬切，B→动画 也是大变化
    cuts_t = [f["t"] for f in info["frames_detail"] if f.get("cut")]
    check("认出 A→B 的切换（2s 附近）", any(1.9 <= t <= 2.5 for t in cuts_t), cuts_t)
    check("认出 动画→C 的切换（7s 附近）", any(6.9 <= t <= 7.5 for t in cuts_t), cuts_t)

    # 2. 活跃段只落在动画那 3 秒
    lit = [sg for sg in segs if sg["end_s"] > 4.0 and sg["start_s"] < 7.0]
    check("动画段被认成活跃段", bool(lit), segs)
    outside = [sg for sg in segs if sg["end_s"] <= 4.0 or sg["start_s"] >= 7.0]
    check("三张静止图没被误判成活跃段", not outside, outside)

    # 3. 每个静止段都要有代表帧
    for t0, t1, name in SEGS:
        if name == "动画":
            hit = [t for t in rec_t if t0 <= t < t1]
            check(f"{name}段有推荐帧（{t0}-{t1}s）", bool(hit), rec_t)
        else:
            hit = [t for t in rec_t if t0 <= t < t1]
            check(f"静止图 {name} 有代表帧（{t0}-{t1}s）", bool(hit), rec_t)

    # 4. 推荐帧数远小于总帧数
    frac = len(rec) / info["frames"]
    check(f"推荐占比 {frac:.1%} < 30%", frac < 0.30, f"{len(rec)}/{info['frames']}")

    print(f"\n{ok}/{ok + len(bad)} 通过" + (f"；失败 {bad}" if bad else ""))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
