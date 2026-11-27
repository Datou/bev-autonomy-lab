# check-occ-serve.py — 量"占据输出里地面格还算不算 occupied"：服务真跑出来的数字 + 目标侧的精确对照。
#
# 背景：旧判据"有回波即 occupied"把地面也算成占据，自车周围被画成一大片白。新判据要求
# 回波最高点高出同格最低回波超过 OCC_MIN_HEIGHT(0.30 m) 才算 occupied。
# 这个脚本对同一批帧同时给出四组数：
#   served      服务返回的占据图里 ==2 的格数（面板看到的东西）
#   served_ring served 里自车 10 m 内 ==2 的格数（用户看到的"车周围一大片白"）
#   geo_new     新判据几何目标里 ==2 的格数
#   geo_old     旧判据几何目标里 ==2 的格数（= 有回波的格数）
#
# 用法：
#   python check-occ-serve.py --ckpt model/smoke-v2b.pt --port 8796          # 自己起服务
#   python check-occ-serve.py --url http://127.0.0.1:8765 --label before     # 打已经在跑的服务
import argparse, json, os, subprocess, sys, time, urllib.request
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bev_common import (CLS_NAMES, N, OCC_UNKNOWN, OCC_FREE, OCC_OCCUPIED, OCC_MIN_HEIGHT, G,
                        load_shard, direction_table, occupancy_from_range)

RANGE_BYTES, PAS_BYTES = 128 * 1024 * 2, N * N
HEAD_BYTES = RANGE_BYTES + PAS_BYTES


def post(url, body):
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/octet-stream"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def ring(radius_m):
    r = int(round(radius_m / G))
    yy, xx = np.mgrid[0:N, 0:N]
    return (yy - N // 2) ** 2 + (xx - N // 2) ** 2 <= r * r


def old_rule(rng, tab, lidar):
    nch, az = tab.shape[0], tab.shape[1]
    r = np.asarray(rng).reshape(nch, az)
    d = r.astype(np.float64) * (float(lidar["range"]) / 65535.0)
    hit = r > 0
    ma = float(lidar["mountAhead"])
    cc = np.floor(((tab[..., 0] * d)[hit] + 32.0) / G).astype(np.int64)
    ww = np.floor((32.0 - (tab[..., 1] * d + ma)[hit]) / G).astype(np.int64)
    ok = (cc >= 0) & (cc < N) & (ww >= 0) & (ww < N)
    m = np.zeros(N * N, bool); m[ww[ok] * N + cc[ok]] = True
    return m.reshape(N, N)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="model/smoke-v2b.pt")
    ap.add_argument("--port", type=int, default=8796)
    ap.add_argument("--url", default="")
    ap.add_argument("--dir", default="data/v3/te-9401-city")
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    url = a.url or f"http://127.0.0.1:{a.port}"
    ringm = ring(10.0)
    d = a.dir if os.path.isabs(a.dir) else os.path.join(HERE, a.dir)
    ckpt = os.path.abspath(os.path.join(HERE, a.ckpt))
    proc, logf = None, None
    if not a.url:
        log_path = os.path.join(HERE, "_smoke", f"occ-serve-{a.port}.log")
        logf = open(log_path, "w", encoding="utf-8")
        env = dict(os.environ, BEV_CKPT=ckpt, BEV_PORT=str(a.port), PYTHONIOENCODING="utf-8")
        proc = subprocess.Popen([sys.executable, "bev-serve.py"], cwd=HERE, env=env,
                                stdout=logf, stderr=subprocess.STDOUT)
        print(f"起服务 BEV_CKPT={a.ckpt} port {a.port}（日志 {log_path}）")
        try:
            for _ in range(120):
                try:
                    h = json.loads(urllib.request.urlopen(url + "/health", timeout=5).read()); break
                except Exception:
                    if proc.poll() is not None:
                        raise SystemExit("服务起不来：" + open(log_path, encoding="utf-8", errors="replace").read()[-800:])
                    time.sleep(1)
            print(f"/health {json.dumps(h, ensure_ascii=False)}")
        except SystemExit:
            raise
    idx, mm = load_shard(d)
    if idx.get("classes") != CLS_NAMES:
        raise SystemExit("分片类别表与代码不一致：" + str(idx.get("classes")))
    # 服务端只用 ckpt 里的 lidar 参数解算（协议里没有配置字段），对拍也必须用 ckpt 的配置，
    # 否则配置不一致时会把"几何本来就不同"误报成门控错误。
    import torch
    ck_lidar = torch.load(ckpt if not a.url else os.path.abspath(os.path.join(HERE, a.ckpt)),
                          map_location="cpu", weights_only=False)["lidar"]
    keys = ("channels", "azimuths", "range", "mountAhead", "mountHeight")
    same_cfg = all(ck_lidar.get(k) == idx["lidar"].get(k) for k in keys)
    lidar = ck_lidar if same_cfg else ck_lidar      # 服务端口径 = ckpt 口径
    if not same_cfg:
        print(f"警告：分片 lidar 配置与 ckpt 不一致，对拍按 ckpt 配置算 ——\n"
              f"  ckpt { {k: ck_lidar.get(k) for k in keys} }\n  分片 { {k: idx['lidar'].get(k) for k in keys} }")
    nch, az = lidar["channels"], lidar["azimuths"]
    tab = direction_table(lidar)
    n = min(a.frames, len(idx["frames"]))
    print(f"{a.label or a.ckpt} | 分片 {os.path.basename(d)} | 帧数 {n} | 阈值 {OCC_MIN_HEIGHT} m\n")
    tot = dict(served=0, served_ring=0, geo_new=0, geo_new_ring=0, geo_old=0, geo_old_ring=0, gate_bad=0)
    print(" 帧 | served occ (ring) | geo_new occ (ring) | geo_old occ (ring)")
    for f in idx["frames"][:n]:
        rng = np.frombuffer(mm[f["off"]:f["off"] + nch * az * 2].tobytes(), dtype=np.uint16).reshape(nch, az)
        pas = mm[f["off"] + nch * az * 2 + N * N: f["off"] + nch * az * 2 + 2 * N * N].tobytes()
        out = post(url + "/bev2", rng.tobytes() + pas)
        occ = np.frombuffer(out[N * N:], dtype=np.uint8).reshape(N, N)
        new = occupancy_from_range(rng, tab, lidar)
        old = old_rule(rng, tab, lidar)
        s = int((occ == OCC_OCCUPIED).sum()); sr = int(((occ == OCC_OCCUPIED) & ringm).sum())
        gn = int((new == OCC_OCCUPIED).sum()); gnr = int(((new == OCC_OCCUPIED) & ringm).sum())
        go = int(old.sum()); gor = int((old & ringm).sum())
        tot["served"] += s; tot["served_ring"] += sr; tot["geo_new"] += gn
        tot["geo_new_ring"] += gnr; tot["geo_old"] += go; tot["geo_old_ring"] += gor
        tot["gate_bad"] += int(((occ == OCC_UNKNOWN) != (new == OCC_UNKNOWN)).sum())
        print(f" {f['off']//393216:3d} | {s:6d} ({sr:5d}) | {gn:6d} ({gnr:5d}) | {go:6d} ({gor:5d})")
    print(f"\n合计 {n} 帧：")
    print(f"  served   occupied {tot['served']:>7d} 格（10m 内 {tot['served_ring']}）")
    print(f"  geo_new  occupied {tot['geo_new']:>7d} 格（10m 内 {tot['geo_new_ring']}）"
          f"  <- 新判据（max-min > {OCC_MIN_HEIGHT} m）")
    print(f"  geo_old  occupied {tot['geo_old']:>7d} 格（10m 内 {tot['geo_old_ring']}）  <- 旧判据（有回波即占据）")
    print(f"  地面格降级 geo_old -> geo_new：{tot['geo_old'] - tot['geo_new']} 格；"
          f"10 m 内 {tot['geo_old_ring'] - tot['geo_new_ring']} 格")
    print(f"  门控一致性（served==0 <=> 几何 unknown）不一致格 {tot['gate_bad']}")
    if proc:
        proc.terminate()
        try: proc.wait(timeout=15)
        except subprocess.TimeoutExpired: proc.kill()
        logf.close()
        print("服务已停。")
    return 0 if tot["gate_bad"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
