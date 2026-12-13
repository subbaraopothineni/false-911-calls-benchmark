"""Download the BIG IDEAs wrist BVP and accelerometer streams from PhysioNet's
official AWS open-data mirror and convert each to compact NumPy arrays.
Raw CSVs are deleted after conversion to save disk.
Usage: python fetch_bigideas.py OUTDIR SUBJECT_ID [SUBJECT_ID ...]"""
import sys, os, subprocess, json, numpy as np
import pyarrow.csv as pv, pyarrow.compute as pc, pyarrow as pa

BASE = "https://physionet-open.s3.amazonaws.com/big-ideas-glycemic-wearable/1.1.2"

def fetch(url, dest):
    subprocess.run(["curl", "-sS", "--retry", "5", "-o", dest, url], check=True)

def load(path, fs):
    tbl = pv.read_csv(path, parse_options=pv.ParseOptions(),
                      convert_options=pv.ConvertOptions(timestamp_parsers=["%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"]))
    names = tbl.column_names
    t = tbl.column(names[0]).cast(pa.timestamp("ns")).to_numpy().astype("datetime64[ns]").astype(np.int64)
    vals = np.stack([tbl.column(n).to_numpy(zero_copy_only=False) for n in names[1:]], axis=1)
    return t, vals

def segments(t, fs):
    gap = np.where(np.diff(t) > 1.5e9 / fs)[0]
    starts = np.r_[0, gap + 1]; ends = np.r_[gap + 1, len(t)]
    return np.stack([starts, ends], 1)

KINDS = [(k, {"BVP":64,"ACC":32,"TEMP":4,"EDA":4}[k]) for k in os.environ.get("KINDS","BVP,ACC").split(",")]
TAG = os.environ.get("TAG", "done")

def main():
    out = sys.argv[1]
    for sid in sys.argv[2:]:
        d = os.path.join(out, sid); os.makedirs(d, exist_ok=True)
        if os.path.exists(os.path.join(d, TAG + ".json")):
            continue
        meta = {}
        for kind, fs in KINDS:
            csv = os.path.join(d, f"{kind}.csv")
            fetch(f"{BASE}/{sid}/{kind}_{sid}.csv", csv)
            t, v = load(csv, fs)
            seg = segments(t, fs)
            np.save(os.path.join(d, f"{kind}_t0.npy"), t[seg[:, 0]])
            np.save(os.path.join(d, f"{kind}_seg.npy"), seg)
            np.save(os.path.join(d, f"{kind}.npy"), v.astype(np.int8 if kind == "ACC" else np.float32))
            meta[kind] = {"n": int(len(t)), "segments": int(len(seg)), "hours": float(len(t) / fs / 3600)}
            os.remove(csv)
            del t, v
        json.dump(meta, open(os.path.join(d, TAG + ".json"), "w"))
        print(sid, meta, flush=True)

if __name__ == "__main__":
    main()
