from __future__ import annotations

import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "01_eda.ipynb"

CELLS: list[tuple[str, str]] = [
    (
        "md",
        """# S03 · EDA: SoccerNet Jersey 2023 & Hockey

Data roots: `SN_JERSEY_ROOT`, `HOCKEY_ROOT` (default `E:\\datasets\\SN-Jersey-2023`, `E:\\datasets\\Hockey`).""",
    ),
    (
        "code",
        """import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

%matplotlib inline
from PIL import Image

REPO = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(REPO))""",
    ),
    (
        "code",
        """from data.soccernet_jersey import (
    DEFAULT_ROOT,
    assert_disjoint,
    list_tracklets,
    load_gt,
    load_split,
    make_block_val_split,
    sample_evenly,
)

SN = DEFAULT_ROOT
HK = Path(os.environ.get("HOCKEY_ROOT", r"E:\\datasets\\Hockey"))
FIG = REPO / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
PRIV = REPO / "outputs" / "eda"
PRIV.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "font.size": 9})
random.seed(0)
np.random.seed(0)
print(SN, HK)""",
    ),
    ("md", "## 1. SoccerNet: tracklets, frames, labels"),
    (
        "code",
        """T = {s: list_tracklets(SN, s) for s in ("train", "test", "challenge")}
GT = {s: load_gt(SN, s) for s in ("train", "test")}


def pct(a, b):
    return f"{100 * a / b:.1f}%"


rows = []
for s, tl in T.items():
    lens = np.array([len(t) for t in tl])
    r = {
        "split": s,
        "tracklet": len(tl),
        "frame": int(lens.sum()),
        "min": int(lens.min()),
        "p10": int(np.percentile(lens, 10)),
        "median": int(np.median(lens)),
        "mean": round(float(lens.mean()), 1),
        "p90": int(np.percentile(lens, 90)),
        "max": int(lens.max()),
        "len<=10": int((lens <= 10).sum()),
    }
    if s in GT:
        labs = np.array([t.label for t in tl])
        r["-1"] = f"{int((labs == -1).sum())} ({pct((labs == -1).sum(), len(labs))})"
        r["1-digit"] = int(((labs >= 0) & (labs <= 9)).sum())
        r["2-digit"] = int((labs >= 10).sum())
        r["classes"] = len(set(labs[labs >= 0].tolist()))
    rows.append(r)
for r in rows:
    print(r)""",
    ),
    (
        "code",
        """fig, ax = plt.subplots(1, 2, figsize=(9, 3))
bins = np.logspace(0, np.log10(max(len(t) for tl in T.values() for t in tl) + 1), 40)
for s, tl in T.items():
    ax[0].hist([len(t) for t in tl], bins=bins, histtype="step", label=s)
ax[0].set_xscale("log")
ax[0].set_xlabel("frames / tracklet")
ax[0].set_ylabel("tracklets")
ax[0].legend()
for s in ("train", "test"):
    leg = [len(t) for t in T[s] if t.label != -1]
    ill = [len(t) for t in T[s] if t.label == -1]
    ax[1].boxplot(
        [leg, ill],
        positions=[0 if s == "train" else 3, 1 if s == "train" else 4],
        widths=0.8,
    )
ax[1].set_xticks([0, 1, 3, 4])
ax[1].set_xticklabels(["train\\nreadable", "train\\n-1", "test\\nreadable", "test\\n-1"])
ax[1].set_yscale("log")
ax[1].set_ylabel("frames / tracklet")
fig.tight_layout()
fig.savefig(FIG / "S03_tracklet_length.png")
plt.show()
for s in ("train", "test"):
    leg = np.median([len(t) for t in T[s] if t.label != -1])
    ill = np.median([len(t) for t in T[s] if t.label == -1])
    print(s, "median frames: readable", leg, "| -1", ill)""",
    ),
    ("md", "## 2. Jersey number distribution"),
    (
        "code",
        """ctr = {s: Counter(v for v in GT[s].values() if v != -1) for s in GT}
only_test = sorted(set(ctr["test"]) - set(ctr["train"]))
only_train = sorted(set(ctr["train"]) - set(ctr["test"]))
n_only_test = sum(ctr["test"][k] for k in only_test)
print(
    "test-only:",
    only_test,
    "->",
    n_only_test,
    "test tracklets",
    pct(n_only_test, len(GT["test"])),
)
print("train-only:", only_train)
print("top-10 train:", ctr["train"].most_common(10))
print("top-10 test:", ctr["test"].most_common(10))
for s in GT:
    c = np.array(sorted(ctr[s].values(), reverse=True))
    print(
        s,
        "classes ≤2 tracklets:",
        int((c <= 2).sum()),
        "/",
        len(c),
        "| top-10 share",
        pct(c[:10].sum(), c.sum()),
    )

fig, ax = plt.subplots(figsize=(10, 2.8))
nums = np.arange(0, 100)
w = 0.4
ax.bar(nums - w / 2, [ctr["train"][n] for n in nums], w, label="train")
ax.bar(nums + w / 2, [ctr["test"][n] for n in nums], w, label="test")
ax.set_xlim(-1, 100)
ax.set_xlabel("jersey number")
ax.set_ylabel("tracklets")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "S03_label_distribution.png")
plt.show()""",
    ),
    (
        "code",
        """for s in GT:
    first, second, single = Counter(), Counter(), Counter()
    for v in GT[s].values():
        if v < 0:
            continue
        if v < 10:
            single[v] += 1
        else:
            first[v // 10] += 1
            second[v % 10] += 1
    print(s, "1-digit:", dict(sorted(single.items())))
    print(s, "tens:", dict(sorted(first.items())))
    print(s, "units (2-digit):", dict(sorted(second.items())))""",
    ),
    ("md", "## 3. Crop size (8 evenly spaced frames per tracklet)"),
    (
        "code",
        """K = 8
size = {}
for s, tl in T.items():
    out = []
    for t in tl:
        whs = [Image.open(p).size for p in sample_evenly(t.frames, K)]
        w, h = np.median([a for a, _ in whs]), np.median([b for _, b in whs])
        out.append((t.tid, t.label, w, h))
    size[s] = out
for s, out in size.items():
    w = np.array([o[2] for o in out])
    h = np.array([o[3] for o in out])
    d = np.hypot(w, h)
    print(
        f"{s}: w median {np.median(w):.0f} (p10 {np.percentile(w, 10):.0f}, p90 {np.percentile(w, 90):.0f}); "
        f"h median {np.median(h):.0f} (p10 {np.percentile(h, 10):.0f}, p90 {np.percentile(h, 90):.0f}); "
        f"diag <40px: {int((d < 40).sum())}; h <50px: {int((h < 50).sum())}"
    )
for s in ("train", "test"):
    h_leg = [o[3] for o in size[s] if o[1] != -1]
    h_ill = [o[3] for o in size[s] if o[1] == -1]
    print(s, "median h: readable", np.median(h_leg), "| -1", np.median(h_ill))
small = [
    (o[0], o[1], o[2], o[3])
    for o in size["train"] + size["test"]
    if np.hypot(o[2], o[3]) < 40
]
print("diag <40px (train+test):", len(small), "| labels:", Counter(o[1] for o in small))""",
    ),
    (
        "code",
        """for s in ("train", "test", "challenge"):
    sm = [o for o in size[s] if np.hypot(o[2], o[3]) < 40]
    print(
        s,
        "small:",
        len(sm),
        pct(len(sm), len(size[s])),
        "| labels:",
        dict(Counter(o[1] for o in sm)),
    )
    if s in GT:
        n1 = sum(1 for v in GT[s].values() if v == 1)
        n1s = sum(1 for o in sm if o[1] == 1)
        print(f"   label 1: {n1}, small: {n1s} ({pct(n1s, n1)})")
BALL_LIKE = {
    s: sorted((o[0] for o in size[s] if np.hypot(o[2], o[3]) < 40), key=int)
    for s in size
}
(REPO / "data" / "splits" / "soccernet_small_tracklets.json").write_text(
    json.dumps(
        {"rule": "median(w,h) over 8 evenly spaced frames, hypot < 40 px", **BALL_LIKE},
        indent=1,
    )
    + "\\n",
    encoding="utf-8",
    newline="\\n",
)
rng = random.Random(2)
sm_tl = [t for t in T["train"] if t.tid in set(BALL_LIKE["train"])]
fig, ax = plt.subplots(3, 6, figsize=(6, 3))
for r, t in enumerate(rng.sample(sm_tl, 3)):
    for c, p in enumerate(sample_evenly(t.frames, 6)):
        ax[r, c].imshow(Image.open(p).resize((48, 48)))
        ax[r, c].axis("off")
    ax[r, 0].set_title(f"tid {t.tid}, label {t.label}", loc="left", fontsize=7)
fig.tight_layout()
fig.savefig(PRIV / "S03_small_tracklets.png")
plt.close(fig)""",
    ),
    (
        "code",
        """fig, ax = plt.subplots(1, 2, figsize=(9, 3))
for s, out in size.items():
    ax[0].hist(
        [o[3] for o in out], bins=np.arange(0, 400, 10), histtype="step", label=s
    )
ax[0].set_xlabel("crop height (px, tracklet median)")
ax[0].set_ylabel("tracklets")
ax[0].legend()
for s in ("train", "test"):
    out = size[s]
    ax[1].scatter(
        [o[2] for o in out if o[1] != -1],
        [o[3] for o in out if o[1] != -1],
        s=3,
        alpha=0.4,
        label=f"{s} readable",
    )
    ax[1].scatter(
        [o[2] for o in out if o[1] == -1],
        [o[3] for o in out if o[1] == -1],
        s=3,
        alpha=0.4,
        label=f"{s} -1",
    )
ax[1].set_xlabel("width (px)")
ax[1].set_ylabel("height (px)")
ax[1].legend(markerscale=3)
fig.tight_layout()
fig.savefig(FIG / "S03_crop_size.png")
plt.show()""",
    ),
    (
        "code",
        """# 40 px rule: checked on train only (test is only counted, never used to choose it)
d_tr = np.array([np.hypot(o[2], o[3]) for o in size["train"]])
y_tr = np.array([o[1] for o in size["train"]])
for lo, hi in ((0, 20), (20, 30), (30, 35), (35, 40), (40, 45), (45, 50), (50, 60)):
    m = (d_tr >= lo) & (d_tr < hi)
    print(
        f"train diag [{lo}, {hi}) px: {m.sum():3d} tracklets, "
        f"label 1/2: {np.isin(y_tr[m], (1, 2)).sum()}, -1: {(y_tr[m] == -1).sum()}"
    )

# Height groups: quartiles of the full train folder, then fixed and applied to test
H_EDGES = np.percentile([o[3] for o in size["train"]], [25, 50, 75])
print("height quartiles from train:", H_EDGES)
for s in ("train", "test"):
    h = np.array([o[3] for o in size[s]])
    y = np.array([o[1] for o in size[s]])
    g = np.digitize(h, H_EDGES)  # group k: edge[k-1] <= h < edge[k]
    for k, name in enumerate(("smallest", "small", "large", "largest")):
        m = g == k
        print(
            f"{s} {name:8s} h {h[m].min():.1f}-{h[m].max():.1f}px: {m.sum():4d}, "
            f"-1 = {pct((y[m] == -1).sum(), m.sum())}"
        )""",
    ),
    (
        "code",
        """rng = random.Random(1)
pick = rng.sample([t for t in T["train"] if t.label != -1], 4) + rng.sample(
    [t for t in T["train"] if t.label == -1], 2
)
fig, ax = plt.subplots(len(pick), 8, figsize=(10, 1.9 * len(pick)))
for r, t in enumerate(pick):
    for c, p in enumerate(sample_evenly(t.frames, 8)):
        ax[r, c].imshow(Image.open(p))
        ax[r, c].axis("off")
    ax[r, 0].set_title(
        f"tid {t.tid}, label {t.label}, {len(t)} frames", loc="left", fontsize=8
    )
fig.tight_layout()
fig.savefig(PRIV / "S03_samples_train.png")
plt.close(fig)
print("saved", PRIV / "S03_samples_train.png")""",
    ),
    (
        "md",
        """## 4. Are tracklet ids ordered by clip / match?

SoccerNet gives no match id. If ids follow clip order, a random tracklet-level val split puts
tracklets of the same clip (same players, same camera) in both train and val. Two checks:
(a) spacing between ball tracklets (each tracking clip has one ball), (b) colour-histogram
similarity between tracklets as a function of id gap.""",
    ),
    (
        "code",
        """ball = {
    s: [int(i) for i in BALL_LIKE[s] if GT[s][i] in (1, 2)] for s in ("train", "test")
}
for s, b in ball.items():
    d = np.diff(b)
    print(
        f"{s}: {len(b)} ball tracklets, id gap median {np.median(d):.0f} "
        f"(p10 {np.percentile(d, 10):.0f}, p90 {np.percentile(d, 90):.0f})"
    )


def colour_hist(t, k=4):
    h = np.zeros(512)
    for p in sample_evenly(t.frames, k):
        a = (np.asarray(Image.open(p).convert("RGB")) // 32).reshape(-1, 3)
        h += np.bincount(a[:, 0] * 64 + a[:, 1] * 8 + a[:, 2], minlength=512)
    return np.sqrt(h / h.sum())  # Hellinger: dot product = Bhattacharyya coefficient


HIST, SIM = {}, {}
for s in ("train", "test"):
    tl = sorted(T[s], key=lambda t: int(t.tid))
    HIST[s] = (np.array([colour_hist(t) for t in tl]), [t.tid for t in tl])
    F = HIST[s][0]
    SIM[s] = F @ F.T
    n = len(F)
    rng = np.random.default_rng(0)
    r = rng.integers(0, n, (20000, 2))
    r = r[r[:, 0] != r[:, 1]]
    gaps = (1, 2, 5, 10, 50, 200)
    row = {g: SIM[s][np.arange(n - g), np.arange(g, n)].mean() for g in gaps}
    print(
        s,
        "mean similarity by id gap:",
        {g: round(float(v), 3) for g, v in row.items()},
        "| random pairs:",
        round(float(SIM[s][r[:, 0], r[:, 1]].mean()), 3),
    )""",
    ),
    (
        "md",
        """## 5. Val split (`data/splits/`)

v0.1 used a label-stratified split at tracklet level. Since ids follow clip order (section 4),
v0.2 uses contiguous blocks of 100 ids (`make_block_val_split`, seed 0). Leakage proxy: for each
val tracklet, the highest colour similarity to any train tracklet, and the share above 0.95
(near-duplicate: same kit, same pitch, same camera).""",
    ),
    (
        "code",
        """F, ids = HIST["train"]
pos = {t: i for i, t in enumerate(ids)}
lens = {t.tid: len(t) for t in T["train"]}
for name in ("soccernet_val_seed0.json", "soccernet_val_block100_seed0.json"):
    sp = load_split(REPO / "data" / "splits" / name)
    assert_disjoint(sp["train"], sp["val"])
    assert set(sp["train"]) | set(sp["val"]) == set(GT["train"]), "split must cover train"
    print(name)
    for part in ("train", "val"):
        labs = [GT["train"][i] for i in sp[part]]
        print(
            "  ",
            part,
            len(labs),
            "tracklets,",
            sum(lens[i] for i in sp[part]),
            "frames, -1 =",
            pct(sum(y == -1 for y in labs), len(labs)),
            ", classes =",
            len({y for y in labs if y != -1}),
        )
    val_cls = {GT["train"][i] for i in sp["val"]} - {-1}
    tr_cls = {GT["train"][i] for i in sp["train"]} - {-1}
    v = [pos[i] for i in sp["val"]]
    tr = [pos[i] for i in sp["train"]]
    nn = SIM["train"][np.ix_(v, tr)].max(1)
    print(
        "   val-only classes:",
        sorted(val_cls - tr_cls),
        "| train-only classes:",
        sorted(tr_cls - val_cls),
    )
    print(
        f"   val->train nearest similarity: mean {nn.mean():.3f}, "
        f"share > 0.95: {pct((nn > 0.95).sum(), len(nn))}"
    )""",
    ),
    (
        "md",
        """Choice of block size (fixed before any model run; uses only labels and colour similarity).
Larger blocks lower the near-duplicate share but val loses classes.""",
    ),
    (
        "code",
        """for b in (25, 50, 100, 143, 285):
    for seed in (0, 1, 2):
        tr_ids, va_ids = make_block_val_split(GT["train"], block_size=b, seed=seed)
        v = [pos[i] for i in va_ids]
        tr = [pos[i] for i in tr_ids]
        nn = SIM["train"][np.ix_(v, tr)].max(1)
        va_cls = {GT["train"][i] for i in va_ids} - {-1}
        tr_cls = {GT["train"][i] for i in tr_ids} - {-1}
        print(
            f"block {b:3d} seed {seed}: val {len(va_ids)}, share > 0.95 "
            f"{pct((nn > 0.95).sum(), len(nn))}, val classes {len(va_cls)}, "
            f"train-only classes {len(tr_cls - va_cls)}"
        )""",
    ),
    (
        "md",
        """Label distribution of the default split (block 100, seed 0) against test. The split is no
longer stratified by label, so check which test classes val cannot measure.""",
    ),
    (
        "code",
        """sp = load_split(REPO / "data" / "splits" / "soccernet_val_block100_seed0.json")
print("val id blocks:", sorted({int(i) // 100 * 100 for i in sp["val"]}), "(each block = 100 ids)")
C = {
    "train": Counter(GT["train"][i] for i in sp["train"]),
    "val": Counter(GT["train"][i] for i in sp["val"]),
    "test": Counter(GT["test"].values()),
}
for name, c in C.items():
    n = sum(c.values())
    one = sum(v for k, v in c.items() if 0 <= k < 10)
    two = sum(v for k, v in c.items() if k >= 10)
    top = [(k, v) for k, v in c.most_common() if k != -1][:10]
    print(
        f"{name}: {n} tracklets, -1 {c[-1]} ({pct(c[-1], n)}), 1-digit {one} ({pct(one, n)}), "
        f"2-digit {two} ({pct(two, n)}), classes {len(set(c) - {-1})}, "
        f"top-10 share of numbered {pct(sum(v for _, v in top), n - c[-1])}"
    )
cls = {k: set(c) - {-1} for k, c in C.items()}
miss = sorted(cls["test"] - cls["val"])
print(
    f"test classes absent from val: {len(miss)} classes, "
    f"{sum(C['test'][k] for k in miss)} test tracklets ({pct(sum(C['test'][k] for k in miss), len(GT['test']))})"
)
print("   ", {k: C["test"][k] for k in miss})
nt = sorted(cls["test"] - cls["train"] - cls["val"])
print(f"   of which absent from the whole train folder: {len(nt)} classes, {sum(C['test'][k] for k in nt)} tracklets")
print("class: train / val / test")
for k in sorted(cls["train"] | cls["val"] | cls["test"]):
    print(f"  {k:3d}: {C['train'][k]:3d} / {C['val'][k]:3d} / {C['test'][k]:3d}")""",
    ),
    ("md", "## 6. Hockey (Koshkina & Elder)"),
    (
        "code",
        """def read_gt_txt(p):
    rows, bad = [], []
    for i, line in enumerate(Path(p).read_text(encoding="utf-8").splitlines(), 1):
        parts = line.strip().split(",")
        if len(parts) != 2 or parts[1] == "":
            bad.append((i, line))
            continue
        rows.append((parts[0], int(parts[1])))
    return rows, bad


def game_of(name):
    return name.split("_")[0]


HKL, HKJ = {}, {}
for s in ("train", "val", "test"):
    rows, bad = read_gt_txt(HK / "legibility_dataset" / s / f"{s}_gt.txt")
    HKL[s] = rows
    n1 = sum(v == 1 for _, v in rows)
    print(
        f"legibility {s}: {len(rows)} imgs, readable {n1} ({pct(n1, len(rows))}), bad lines {bad}, games {sorted({game_of(n) for n, _ in rows})}"
    )
for s in ("train", "val", "test"):
    rows, bad = read_gt_txt(HK / "jersey_number_dataset" / s / f"{s}_gt.txt")
    HKJ[s] = rows
    c = Counter(v for _, v in rows)
    on_disk = {
        p.name
        for p in (HK / "jersey_number_dataset" / s / "imgs").iterdir()
        if p.is_file()
    }
    print(
        f"jersey {s}: {len(rows)} imgs, {len(c)} classes, 1-digit {pct(sum(v < 10 for _, v in rows), len(rows))}, "
        f"unlabeled {len(on_disk - {n for n, _ in rows})}, bad lines {len(bad)}, "
        f"games {sorted({game_of(n) for n, _ in rows})}"
    )
print(
    "test-only jersey classes:",
    sorted({v for _, v in HKJ["test"]} - {v for _, v in HKJ["train"]}),
)""",
    ),
    (
        "code",
        """for name, D in (("legibility", HKL), ("jersey", HKJ)):
    g = {s: {game_of(n) for n, _ in D[s]} for s in D}
    print(
        name,
        "shared games train∩val:",
        sorted(g["train"] & g["val"]),
        "| train∩test:",
        sorted(g["train"] & g["test"]),
        "| val∩test:",
        sorted(g["val"] & g["test"]),
    )
for s in ("train", "val", "test"):
    names = [n for n, _ in HKJ[s]]
    random.Random(0).shuffle(names)
    whs = np.array(
        [
            Image.open(HK / "jersey_number_dataset" / s / "imgs" / n).size
            for n in names[:500]
        ]
    )
    print(
        f"jersey {s} crop: w median {np.median(whs[:, 0]):.0f}, h median {np.median(whs[:, 1]):.0f}"
    )
for s in ("train", "test"):
    names = [n for n, _ in HKL[s]]
    random.Random(0).shuffle(names)
    whs = np.array(
        [
            Image.open(HK / "legibility_dataset" / s / "images" / n).size
            for n in names[:500]
        ]
    )
    print(
        f"legibility {s} player: w median {np.median(whs[:, 0]):.0f}, h median {np.median(whs[:, 1]):.0f}"
    )""",
    ),
    (
        "md",
        """## 7. Notes

Findings: `reports/S03_eda.md`. Protocol: `docs/protocol.md`.""",
    ),
]


def build() -> nbformat.NotebookNode:
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "name": "python3",
        "display_name": "Python 3",
        "language": "python",
    }
    for kind, src in CELLS:
        nb.cells.append(
            nbformat.v4.new_markdown_cell(src) if kind == "md" else nbformat.v4.new_code_cell(src)
        )
    return nb


def run(nb: nbformat.NotebookNode, cwd: Path, timeout: int = 1800) -> None:
    from queue import Empty

    from jupyter_client.manager import start_new_kernel

    km, kc = start_new_kernel(kernel_name="python3", cwd=str(cwd))
    try:
        count = 0
        for cell in nb.cells:
            if cell.cell_type != "code":
                continue
            count += 1
            msg_id = kc.execute(cell.source)
            outputs = []
            while True:
                try:
                    msg = kc.get_iopub_msg(timeout=timeout)
                except Empty as e:
                    raise TimeoutError(f"cell {count} timed out ({timeout}s)") from e
                if msg["parent_header"].get("msg_id") != msg_id:
                    continue
                t, c = msg["msg_type"], msg["content"]
                if t == "status" and c["execution_state"] == "idle":
                    break
                if t == "stream":
                    if (
                        outputs
                        and outputs[-1].output_type == "stream"
                        and outputs[-1].name == c["name"]
                    ):
                        outputs[-1].text += c["text"]
                    else:
                        outputs.append(
                            nbformat.v4.new_output("stream", name=c["name"], text=c["text"])
                        )
                elif t in ("display_data", "execute_result"):
                    outputs.append(
                        nbformat.v4.new_output(
                            "display_data", data=c["data"], metadata=c.get("metadata", {})
                        )
                    )
                elif t == "error":
                    outputs.append(
                        nbformat.v4.new_output(
                            "error", ename=c["ename"], evalue=c["evalue"], traceback=c["traceback"]
                        )
                    )
                    cell.outputs = outputs
                    raise RuntimeError(f"cell {count} failed: {c['ename']}: {c['evalue']}")
            cell.outputs = outputs
            cell.execution_count = count
            print(f"cell {count} done", flush=True)
    finally:
        kc.stop_channels()
        km.shutdown_kernel(now=True)


if __name__ == "__main__":
    nb = build()
    if "--no-run" not in sys.argv:
        try:
            run(nb, cwd=ROOT / "notebooks")
        finally:
            nbformat.write(nb, NB)
    else:
        nbformat.write(nb, NB)
    print("wrote", NB)
