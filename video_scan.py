# -*- coding: utf-8 -*-
"""video_scan —— 从压缩流里读视频：不解画面也能知道「哪几段值得真看」。

题：既然视频那样压缩，是不是也能那样读取。
答案是可以，而且编码器早就把答案算好了。四类信号，各管一种「值得看」：

    每帧的压缩字节数   画面变了就得花更多比特。同一视频里，某帧的字节数
                      远高于同类型帧的中位数 = 这一帧装了大量新信息。
                      这是「持续变化」的信号（运动、动画、淡入）。
    pict_type          I / P / B。I 帧整帧重画，是天然的候选点。
    帧间缩略图差       32x18 灰度、相邻两帧的平均绝对差。突变的直接证据。
                      这是「硬切」的信号 —— 换镜头那一帧差得极大（实测
                      224），而同一镜头里中位只有 0.07。
    运动向量           被运动补偿解释掉的块往哪走、走多远 —— 解释「怎么动的」。

**别拿「1 - 运动向量覆盖率」当「新内容比例」**：x264 只导出有意义的向量，
skip 块（没残差、不值得记）根本不导出。实测 640x360 的画面某一帧只报 1 个块，
按覆盖率算会说「99.9% 是新内容」，其实那一帧几乎没变。

**别拿「I 帧间隔被打断」当场景切换**：编码器会为了别的原因插 I 帧。实测
120.47s 那处间隔被打断，但前后两帧的缩略图差只有 0.3 —— 画面根本没换。
缩略图差才是可靠判据。

**也别只按「变化量」推荐**：静止的图表、PPT、大字标题在压缩域里跟空白一样
便宜，但对理解内容很关键。所以静止段还要定期补快照。

用法：
    python video_scan.py <视频> [--timeline] [--top N] [--json out.json]
    python video_scan.py <视频> --dump 255,3606 --dump-dir frames

拿 side_data 必须走 decode（PyAV 没有「只读 header」的路），所以 CPU 上还是解码了
一遍 —— 省掉的是「逐帧存图 + 两两做差分 + 每张都送进模型看」那一大坨。
实测 383 秒 / 11464 帧的视频 7 秒跑完（53x 实时），推荐 0.6% 的帧。
"""
import argparse
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import av
import numpy as np

EXPORT_MVS = 1 << 28       # AV_CODEC_FLAG2_EXPORT_MVS；0x10000 是 IGNORE_CROP，别弄混
CUT_MAD = 40.0             # 帧间 32x18 灰度缩略图平均绝对差 ≥ 这个数 → 硬切
ACTIVE_RATIO = 2.0         # 某秒的 P/B 中位字节数超过基线这么多倍 → 这一秒在动
NMS_SEC = 1.0              # 推荐帧之间的最小间隔（秒）


def _mvs(frame):
    for d in frame.side_data:
        if str(d.type) == "MOTION_VECTORS":
            return d.to_ndarray()
    return None


def scan(path):
    c = av.open(str(path))
    s = c.streams.video[0]
    W, H = s.codec_context.width, s.codec_context.height
    fps = float(s.average_rate) if s.average_rate else 0.0

    # 第一遍：packet 字节数（按显示时间戳索引）
    sizes = {}
    for pkt in c.demux(s):
        if pkt.pts is None or pkt.size == 0:
            continue
        sizes[int(pkt.pts)] = pkt.size

    # 第二遍：解码一遍，顺手算每帧的 32x18 灰度缩略图和帧间差
    c.seek(0)
    s.codec_context.flags2 |= EXPORT_MVS
    frames = []
    no_mv = []
    prev_small = None
    for n, f in enumerate(c.decode(s), 1):
        if f.pts is None:
            continue
        t = float(f.time) if f.time is not None else (n - 1) / fps if fps else 0.0
        typ = str(f.pict_type)
        size = sizes.get(int(f.pts))
        rec = {"n": n, "t": round(t, 3), "type": typ, "size": size}

        # 帧间缩略图差：硬切的直接证据。比「I 帧间隔被打断」可靠 ——
        # 编码器会为了别的原因插 I 帧（实测 120.47s 那处差只有 0.3，
        # 画面根本没换），而按间隔判会把它当成场景切换。
        small = f.reformat(width=32, height=18, format="gray").to_ndarray()
        g = small.astype(np.float32).reshape(-1)
        mad = float(np.mean(np.abs(g - prev_small))) if prev_small is not None else None
        prev_small = g
        rec["mad"] = round(mad, 2) if mad is not None else None
        if mad is not None and mad >= CUT_MAD:
            rec["cut"] = True

        if typ == "I":
            rec["mv_blocks"] = 0
            rec["motion"] = None
        else:
            mv = _mvs(f)
            if mv is None:
                rec["mv_blocks"] = 0
                rec["motion"] = None
                no_mv.append(n)
            else:
                sc = mv["motion_scale"].astype(float)
                mag = np.hypot(mv["motion_x"] / sc, mv["motion_y"] / sc)
                rec["mv_blocks"] = int(len(mv))
                rec["motion"] = round(float(np.median(mag)), 2)
        frames.append(rec)

    n_decoded = len(frames)
    c.close()

    # 按类型算基线（中位数），只在对得上的帧上算
    baseline = {}
    for typ in ("I", "P", "B"):
        v = [f["size"] for f in frames if f["type"] == typ and f["size"]]
        if v:
            baseline[typ] = float(np.median(v))

    for f in frames:
        b = baseline.get(f["type"])
        f["ratio"] = round(f["size"] / b, 2) if (b and f["size"]) else None

    ifs = [f for f in frames if f["type"] == "I"]
    gaps = [b["n"] - a["n"] for a, b in zip(ifs, ifs[1:])]
    gop = max(gaps) if gaps else None

    return {
        "file": str(path),
        "codec": s.codec_context.name,
        "width": W, "height": H,
        "fps": round(fps, 3),
        "frames": n_decoded,
        "duration_s": round(n_decoded / fps, 2) if fps else None,
        "gop": gop,
        "baseline_bytes": {k: int(v) for k, v in baseline.items()},
        "frames_detail": frames,
        "no_mv_frames": no_mv,
    }


def score(f):
    s = 0.0
    if f.get("cut"):
        s += 200
    elif f["n"] == 1:
        s += 100                                   # 片头，看一眼知道是什么
    r = f["ratio"]
    if r and f["type"] != "I":
        s += min(r, 20.0) * 5                      # 字节数是基线的几倍
    if f["motion"]:
        s += min(f["motion"] / 10.0, 1.0) * 5      # 怎么动的，辅助
    return s


def active_segments(info):
    """逐秒看 P/B 的中位倍数，连续的活跃秒合成一段。这才是「哪几段值得看」。"""
    per_sec = {}
    for f in info["frames_detail"]:
        if f["type"] == "I" or not f["ratio"]:
            continue
        k = int(f["t"])
        per_sec.setdefault(k, []).append(f)
    rows = []
    for k in sorted(per_sec):
        rs = [f["ratio"] for f in per_sec[k]]
        rows.append({"sec": k, "median_ratio": round(float(np.median(rs)), 2),
                     "n": len(rs), "top": max(per_sec[k], key=lambda f: f["ratio"] or 0)})

    segs = []
    cur = None
    for r in rows:
        if r["median_ratio"] >= ACTIVE_RATIO:
            if cur is None:
                cur = {"start": r["sec"], "end": r["sec"], "ratios": [], "frames": []}
            cur["end"] = r["sec"]
            cur["ratios"].append(r["median_ratio"])
            cur["frames"].append(r["top"])
        else:
            if cur is not None:
                segs.append(cur)
                cur = None
    if cur is not None:
        segs.append(cur)
    out = []
    for sg in segs:
        peak = max(sg["frames"], key=lambda f: f["ratio"] or 0)
        out.append({
            "start_s": sg["start"], "end_s": sg["end"] + 1,
            "duration_s": sg["end"] + 1 - sg["start"],
            "median_ratio": round(float(np.median(sg["ratios"])), 2),
            "peak_frame": peak["n"], "peak_t": peak["t"], "peak_ratio": peak["ratio"],
        })
    return out


def recommend(info, segs, seg_step_s=3.0, gap_step_s=20.0):
    """推荐真看的帧 = 片头 + 硬切 + 活跃段峰值 + 静止段快照。

    每类信号管一种「值得看」，互不替代：

      片头            视频是什么，看一眼就知道
      硬切            帧间缩略图差突然很大 = 换镜头了。这是「突变」
      活跃段峰值      这一段的字节预算远超基线 = 一直在动。这是「持续变化」。
                      硬切看不见渐变（淡入的图文每帧只变一点），靠这条补
      静止段快照      画面不动不等于没内容（静止的图表、PPT、大字标题在
                      压缩域里跟空白一样便宜）。每 gap_step_s 秒补一帧

    不是「所有分数高的帧」—— 那样活跃段里每 1 秒都能挑出一帧，几十秒的段
    就吐出几十帧，跟均匀抽帧没区别。段才是单位：一段活跃给你一眼，
    长段每 seg_step_s 秒再补一眼局部峰值。
    """
    pick = []

    first = info["frames_detail"][0] if info["frames_detail"] else None
    if first:
        pick.append(first)
    for f in info["frames_detail"]:
        if f.get("cut"):
            pick.append(f)

    for sg in segs:
        seg_fs = [f for f in info["frames_detail"]
                  if sg["start_s"] <= f["t"] < sg["end_s"]
                  and f["type"] != "I" and f["ratio"]]
        if not seg_fs:
            continue
        # 按 seg_step_s 切窗口，每个窗口取 ratio 最高的那一帧
        t0 = sg["start_s"]
        while t0 < sg["end_s"]:
            win = [f for f in seg_fs if t0 <= f["t"] < t0 + seg_step_s]
            if win:
                pick.append(max(win, key=lambda f: f["ratio"] or 0))
            t0 += seg_step_s

    # 静止段也要各给一帧。压缩域读的是「变化」不是「内容」——
    # 一张静止的信息图（PPT、图表、大字标题）压缩字节数极低，在压缩域里
    # 跟空白没区别，但对理解内容很关键。每个静止段补一个 I 帧当代表。
    gaps = []
    prev_end = 0.0
    for sg in sorted(segs, key=lambda s: s["start_s"]):
        if sg["start_s"] > prev_end:
            gaps.append((prev_end, float(sg["start_s"])))
        prev_end = max(prev_end, float(sg["end_s"]))
    total = info["duration_s"] or 0
    if prev_end < total:
        gaps.append((prev_end, float(total)))

    for g0, g1 in gaps:
        if g1 - g0 < 2.0:            # 夹在活跃段之间的碎片不算一段
            continue
        inside = [f for f in info["frames_detail"]
                  if g0 <= f["t"] < g1 and f["type"] == "I"]
        if not inside:
            mid = (g0 + g1) / 2
            pick.append(min(info["frames_detail"], key=lambda f: abs(f["t"] - mid)))
            continue
        # 从段首开始每 gap_step_s 秒取一个 I 帧。不从中间取 —— 新内容
        # （换页、弹图）最可能就出现在活跃段刚结束的那一刻，取中间会正好跳过。
        t = g0
        while t < g1:
            pick.append(min(inside, key=lambda f: abs(f["t"] - t)))
            t += gap_step_s

    seen = set()
    out = []
    # 去重 + 抑制挨太近的：硬切优先留下，其余按时间
    def prio(f):
        return 0 if f.get("cut") else (1 if f["n"] == 1 else 2)

    for f in sorted(pick, key=lambda f: (prio(f), f["t"])):
        if f["n"] in seen:
            continue
        if any(abs(f["t"] - g["t"]) < NMS_SEC for g in out):
            continue
        seen.add(f["n"])
        out.append(f)
    return sorted(out, key=lambda f: f["n"])


def dump_frames(path, want, outdir):
    import cv2

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    want = set(want)
    c = av.open(str(path))
    s = c.streams.video[0]
    got = []
    for n, f in enumerate(c.decode(s), 1):
        if n not in want:
            continue
        img = f.to_ndarray(format="rgb24")[:, :, ::-1]   # BGR，写出来颜色才对
        ok, buf = cv2.imencode(".png", img)
        if not ok:
            print(f"  帧{n} 编码失败", file=sys.stderr)
            continue
        p = outdir / f"f{n:06d}.png"
        buf.tofile(str(p))        # imwrite 不认中文路径，走 imencode + tofile
        got.append(str(p))
    c.close()
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--json", default=None)
    ap.add_argument("--timeline", action="store_true")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--dump", default=None, help="要落盘的帧号，逗号分隔")
    ap.add_argument("--dump-dir", default=None)
    a = ap.parse_args()

    info = scan(a.video)
    segs = active_segments(info)
    rec = recommend(info, segs)

    b = info["baseline_bytes"]
    print(f"文件     {info['file']}")
    print(f"编码     {info['codec']}  {info['width']}x{info['height']}  {info['fps']}fps  "
          f"{info['frames']} 帧  {info['duration_s']} 秒")
    print(f"基线     I {b.get('I', 0)} 字节   P {b.get('P', 0)}   B {b.get('B', 0)}（各类型中位数）")
    kf = [f["n"] for f in info["frames_detail"] if f["type"] == "I"]
    cuts = [f for f in info["frames_detail"] if f.get("cut")]
    print(f"关键帧   {len(kf)} 个（GOP {info['gop'] or '判不出'}）；"
          f"硬切 {len(cuts)} 处{[(c['n'], c['t'], c['mad']) for c in cuts] if cuts else ''}")
    if info["no_mv_frames"]:
        print(f"读不到运动向量 {len(info['no_mv_frames'])} 帧（如实记，不当 0 用）")

    print(f"\n活跃段（这一秒的 P/B 中位字节数 ≥ 基线的 {ACTIVE_RATIO:g} 倍）：")
    if not segs:
        print("  没有 —— 整段画面基本没变")
    else:
        print(f"  {'起':>7} {'止':>7} {'时长':>7} {'中位倍数':>9}  峰值帧")
        for sg in segs:
            print(f"  {sg['start_s']:>6.0f}s {sg['end_s']:>6.0f}s {sg['duration_s']:>6.0f}s "
                  f"{sg['median_ratio']:>8.1f}×  帧{sg['peak_frame']} "
                  f"({sg['peak_t']:.2f}s, {sg['peak_ratio']:.1f}×)")
        covered = sum(sg["duration_s"] for sg in segs)
        total = info["duration_s"] or 0
        print(f"  合计活跃 {covered:.0f} / {total:.0f} 秒 = {covered/total*100:.0f}%"
              if total else "")

    print(f"\n推荐真看 {len(rec)} 帧（占 {info['frames']} 帧的 {len(rec)/info['frames']*100:.2f}%）：")
    print(f"  {'帧':>6} {'时间':>8} {'类型':>4} {'字节':>7} {'倍数':>7}  说明")
    for f in rec[: a.top]:
        why = []
        if f.get("cut"):
            why.append(f"硬切（缩略图差 {f['mad']:.0f}）")
        if f["n"] == 1:
            why.append("片头")
        if (f["ratio"] or 0) >= 5 and f["type"] != "I":
            why.append("信息量爆炸")
        if f["motion"] and f["motion"] > 20:
            why.append(f"运动 {f['motion']:.0f}px")
        print(f"  {f['n']:>6} {f['t']:>7.2f}s {f['type']:>4} {f['size'] or 0:>7} "
              f"{(f['ratio'] or 0):>6.1f}×  {'、'.join(why) or '—'}")
    if len(rec) > a.top:
        print(f"  …… 还有 {len(rec) - a.top} 帧（--top 调大或看 --json）")

    if a.timeline:
        print(f"\n{'秒':>6} {'P/B中位':>8} {'倍数':>7}")
        per = {}
        for f in info["frames_detail"]:
            if f["type"] == "I" or not f["ratio"]:
                continue
            per.setdefault(int(f["t"]), []).append(f["ratio"])
        for k in sorted(per):
            print(f"{k:>6} {np.median(per[k]):>8.1f}×")

    if a.dump:
        want = [int(x) for x in a.dump.split(",") if x.strip()]
        outdir = a.dump_dir or (Path(a.video).parent / "frames")
        got = dump_frames(a.video, want, outdir)
        print(f"\n落盘 {len(got)} 帧 → {outdir}")

    if a.json:
        info["active_segments"] = segs
        info["recommended"] = [
            {k: f.get(k) for k in ("n", "t", "type", "size", "ratio", "motion",
                                   "mv_blocks", "mad", "cut")}
            | {"score": round(score(f), 1)} for f in rec
        ]
        Path(a.json).write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nJSON → {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
