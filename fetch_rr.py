"""Download beat and rhythm annotations (no ECG signals) for the four Arm B databases
from PhysioNet's AWS open-data mirror and check them against the published SHA256 sums."""
import os, re, hashlib, urllib.request, urllib.parse
OUT = os.path.join(os.environ.get("BENCH_DATA", "/home/user/data"), "rr"); MIRROR = "https://physionet-open.s3.amazonaws.com/"
for db in ["ltafdb", "afdb", "nsr2db", "chf2db"]:
    p = f"{db}/1.0.0/"; tok = None; keys = []
    while True:
        u = MIRROR + "?list-type=2&prefix=" + p + ("&continuation-token=" + urllib.parse.quote(tok) if tok else "")
        x = urllib.request.urlopen(u).read().decode()
        keys += re.findall(r"<Key>(.*?)</Key>", x)
        m = re.search(r"<NextContinuationToken>(.*?)</NextContinuationToken>", x)
        if not m: break
        tok = m.group(1)
    os.makedirs(os.path.join(OUT, db), exist_ok=True)
    want = [k for k in keys if k.rsplit(".", 1)[-1] in ("hea", "atr", "qrs", "ecg", "qrsc") or k.endswith("RECORDS") or k.endswith("SHA256SUMS.txt")]
    want = [k for k in want if k.count("/") == 2]
    for k in want:
        dest = os.path.join(OUT, db, k.split("/")[-1])
        if not os.path.exists(dest):
            urllib.request.urlretrieve(MIRROR + k, dest)
    sums = dict(reversed(l.split()) for l in open(os.path.join(OUT, db, "SHA256SUMS.txt")) if l.strip())
    bad = [f for f in os.listdir(os.path.join(OUT, db)) if f in sums and hashlib.sha256(open(os.path.join(OUT, db, f), "rb").read()).hexdigest() != sums[f]]
    print(db, len(want), "files;", "checksum failures:", bad)
