#!/usr/bin/env python3
"""Generate architecture.txt — every border character sits at a precise column.

Run:  python3 gen_arch.py
View: cat architecture.txt
"""

from __future__ import annotations
import io, unicodedata, pathlib

OUT = pathlib.Path(__file__).resolve().parent / "architecture.txt"
W = 72                # usable inner width of every outer box
CW = W + 2            # total width with corners (╔══╗ style)

# Stage boxes in the main pipeline
PW = 27               # pipeline-box inner width
PCW = PW + 2          # total with corners
PCX = (W - PCW) // 2  # left-pad to centre boxes within the 72-col outer frame

# ── character-width helpers ────────────────────────────────────────────

def cw(c: str) -> int:
    """Terminal column width of a single character."""
    ea = unicodedata.east_asian_width(c)
    # 'F' (Fullwidth) and 'W' (Wide) → 2; everything else → 1
    return 2 if ea in ("F", "W") else 1

def sw(s: str) -> int:
    """Terminal column width of a string."""
    return sum(cw(c) for c in s)

def pad(s: str, n: int) -> str:
    """Right-pad *s* to exactly *n* visual columns."""
    cur = sw(s)
    return s if cur >= n else s + " " * (n - cur)

# ── box primitives ─────────────────────────────────────────────────────

def dbox(body: list[str]) -> str:
    """Double-line outer box: ╔═...═╗  (used for section headers)."""
    buf = io.StringIO()
    buf.write("╔" + "═" * W + "╗\n")
    for line in body:
        buf.write("║" + pad(line, W) + "║\n")
    buf.write("╚" + "═" * W + "╝\n")
    return buf.getvalue()

def sbox(title: str, body: list[str]) -> str:
    """Single-line outer box: ┌─...─┐  with a title in the top border."""
    top = "┌─ " + title + " " + "─" * (W - sw(title) - 3) + "┐"
    buf = io.StringIO()
    buf.write(top + "\n")
    for line in body:
        buf.write("│" + pad(line, W) + "│\n")
    buf.write("└" + "─" * W + "┘\n")
    return buf.getvalue()

def sbox_split(left: list[str], right: list[str], lw: int = 35) -> str:
    """Single-line outer box split by ┬ with equal-height left/right columns."""
    rw = W - lw - 1
    while len(left) < len(right):
        left.append("")
    while len(right) < len(left):
        right.append("")
    buf = io.StringIO()
    buf.write("┌" + "─" * lw + "┬" + "─" * rw + "┐\n")
    for ll, rl in zip(left, right):
        buf.write("│" + pad(ll, lw) + "│" + pad(rl, rw) + "│\n")
    buf.write("└" + "─" * lw + "┴" + "─" * rw + "┘\n")
    return buf.getvalue()

def tbl(headers: list[str], rows: list[list[str]], cws: list[int]) -> list[str]:
    """Render a compact table (each cell already padded to its column width)."""
    def sep(cells: list[str], ch: str) -> str:
        return ch.join(cells)
    dash = ["─" * c for c in cws]
    lines: list[str] = []
    lines.append("┌" + sep(dash, "┬") + "┐")
    lines.append("│" + sep(headers, "│") + "│")
    lines.append("├" + sep(dash, "┼") + "┤")
    for row in rows:
        lines.append("│" + sep(row, "│") + "│")
    lines.append("└" + sep(dash, "┴") + "┘")
    return lines

def tbl_w(cws: list[int]) -> int:
    """Total visual width of a table (borders + separators)."""
    return sum(cws) + len(cws) + 1

# ── pipeline helpers ───────────────────────────────────────────────────

def pbox(lines: list[str], bottom_arrow: bool = False, last: bool = False) -> list[str]:
    """A pipeline-stage box.  If *bottom_arrow*, put a ┬ in the bottom border."""
    top = "┌" + "─" * PW + "┐"
    mid = ["│" + pad(ln, PW) + "│" for ln in lines]
    if last:
        bot = "└" + "─" * PW + "┘"
    elif bottom_arrow:
        half = PW // 2
        bot = "└" + "─" * half + "┬" + "─" * (PW - half - 1) + "┘"
    else:
        half = PW // 2
        bot = "└" + "─" * half + "┬" + "─" * (PW - half - 1) + "┘"
    return [top] + mid + [bot]

def vconn() -> str:
    """Vertical line connecting two pipeline stages."""
    return " " * (PCX + PW // 2) + "│"

def vnote(text: str) -> str:
    """Annotation line right of the vertical connector."""
    col = PCX + PW // 2 + 2
    return " " * col + text

def vnote2(line1: str, line2: str) -> str:
    """Two-line annotation."""
    col = PCX + PW // 2 + 2
    return " " * col + line1 + "\n" + " " * col + line2

def stage_box(title: str, subtitle: str, label: str) -> list[str]:
    """A pipeline stage: title + subtitle inside the box, label as right-note below."""
    return pbox([title, subtitle], bottom_arrow=True)

def ind(lines: list[str], n: int = PCX) -> list[str]:
    return [" " * n + l for l in lines]

# ═══════════════════════════════════════════════════════════════════════
#  BUILD
# ═══════════════════════════════════════════════════════════════════════

parts: list[str] = []

# ── TITLE ──
parts.append(dbox(["VOICE-DRIVEN MUSIC RECOMMENDER",
                    "System Architecture"]))
parts.append("")

# ── PIPELINE ──
p: list[str] = []

# User
p += ind(pbox(["", "🎤  User Input", '"推荐5首跑步的歌"', ""], last=True))
p.append(vnote(""))
# ASR
p += ind(pbox(["", "ASR  Speech → Text", ""], bottom_arrow=True))
p.append(vnote("Whisper (tiny/medium) + Mock mode"))
# Arrow label
p.append(vnote('"推荐5首适合跑步的歌"'))
# NLU
p += ind(pbox(["", "NLU  Text → Slots", ""], bottom_arrow=True))
p.append(vnote("Rule Engine (<0.1ms)  /  TF-IDF + LR"))
# Arrow labels
p.append(vnote('{ scene: "running", mood: null,'))
p.append(vnote('  genre: null,   num: 5 }'))
# Recall
p += ind(pbox(["", "Recall  5000 → 200", "", ""], bottom_arrow=True))
p.append(vnote("Tag Match  /  FAISS ANN (cosine via IP)"))
p.append(vnote("64-dim shared embedding space"))
p.append(vnote(""))
p.append(vnote("200 candidates"))
# Ranking
p += ind(pbox(["", "Ranking  200 → Top-K", "", ""], bottom_arrow=True))
p.append(vnote("LR (liblinear)  /  FM (pure NumPy SGD)"))
p.append(vnote("66-dim feature vector"))
p.append(vnote(""))
p.append(vnote("Top-10 songs"))
# Results
p += ind(pbox(["", "🎵 Results + Spotify 🔊", "", "", ""], last=True))

parts.append("\n".join(p))
parts.append("")
parts.append("")

# ── DATA FLOW DETAIL header ──
parts.append(dbox(["DATA FLOW DETAIL"]))
parts.append("")

# ── FEATURE ENGINEERING ──
feat = [
    "",
    " User (26d)             Item (35d)           Cross (3d)    Num (2d)",
    " ┌─────────────────┐   ┌──────────────────┐  ┌──────────┐  ┌────┐",
    " │ scene  onehot(8) │   │ genre  onehot(10) │  │scene match│  │pop │",
    " │ mood   onehot(8) │   │ mood   onehot(8)  │  │mood match │  │dur │",
    " │ genre onehot(10) │   │ tempo  onehot(3)  │  │genre match│  └────┘",
    " └─────────────────┘   │ scene  onehot(8)  │  └──────────┘",
    "                       │ age    onehot(6)  │",
    "                       └──────────────────┘",
    "",
]
parts.append(sbox("FEATURE ENGINEERING (66 dims)", feat))

# ── VECTOR RECALL ──
vec = [
    "",
    " NLU Slots                      12-d Audio Profile      64-d Embedding",
    " ┌──────────────┐              ┌──────────────────┐    ┌──────────────┐",
    ' │ "跑步"       │              │ energy:     0.9  │    │  0.12, -0.34 │',
    " │ scene =      │─scene→feat──▶│ tempo:      160  │───▶│  0.67,  0.21 │",
    " │ running      │   lookup     │ acoustic: 0.05   │    │ -0.45,  0.89 │",
    " └──────────────┘              │ valence:   0.6   │    │  ...  (64d)  │",
    "                               └──────────────────┘    └──────┬───────┘",
    "                                                              │",
    "                  Same Projection Matrix (seed=42)            │",
    "                                                              │",
    " Spotify Audio                 12-d Audio Features   ┌───────▼──────┐",
    " ┌──────────────┐             ┌──────────────────┐   │    FAISS      │",
    " │ danceability │             │ 0.75, 0.90, ...  │   │ IndexFlatIP   │",
    " │ energy       │────────────▶│ 12 real features  │──▶│ 5000 songs    │",
    " │ tempo        │             │ normalized        │   │cosine→inner   │",
    " │ ... (12dims) │             └──────────────────┘   └───────────────┘",
    " └──────────────┘",
    "",
]
parts.append(sbox("VECTOR RECALL — Query Embedding", vec))

# ── FM ──
fm = [
    "",
    " y = w0  +  Σ wi·xi  +  ½ Σ_f [ (Σ vi,f·xi)² - Σ vi,f²·xi² ]",
    "     ──     ────────     ───────────────────────────────────",
    "    bias    linear term           2nd-order interactions",
    "",
    " Complexity:  O(kn²) → O(kn)   via the math identity above",
    " V ∈ R^(66×16):  66 features, each with a 16-dim latent vector",
    " Trained with pure NumPy SGD  (50 epochs, lr=0.005)",
    "",
]
parts.append(sbox("FM — Factorization Machines", fm))
parts.append("")

# ── CONFIG ──
parts.append(dbox(["CONFIGURATION SWITCHES"]))
parts.append("")
parts.append("  ASR_MODEL     = \"medium\"     # tiny / base / small / medium")
parts.append("  NLU_MODE      = \"rule\"       # rule / tfidf")
parts.append("  RECALL_MODE   = \"vec\"        # tag  / vec")
parts.append("  RANKING_MODE  = \"lr\"         # lr   / fm")
parts.append("  EMBEDDING_DIM = 64           # 32 / 64 / 128 / 256")
parts.append("")

# ── BENCHMARK (split layout) ──
B_LW = 36   # left-column width
B_RW = W - B_LW - 1

# -- All left-column tables share the same total width --
L_TBL_W = 29  # uniform inner-table width for left column

# Left: Latency
lat_cws = [8, 8, 8]  # sum=24 + 3 seps + 2 borders = 29
lat = tbl(
    ["Stage   ", " Mean   ", "  P99   "],
    [["NLU     ", " 0.0ms  ", " 0.1ms  "],
     ["Recall  ", " 0.7ms  ", " 2.2ms  "],
     ["Rank    ", " 4.2ms  ", " 4.4ms  "],
     ["Total   ", "~5.0ms  ", "   —    "]],
    lat_cws,
)
lat = [pad(ln, L_TBL_W) for ln in lat]

# Left: Embedding dim
emb_cws = [6, 8, 10]
emb = tbl(
    ["Dim   ", "Search  ", "Index Size"],
    [[" 32   ", "0.02ms  ", "  0.6 MB  "],
     [" 64   ", "0.03ms  ", "  1.2 MB  "],
     ["128   ", "0.06ms  ", "  2.4 MB  "],
     ["256   ", "0.09ms  ", "  4.9 MB  "]],
    emb_cws,
)
emb = [pad(ln, L_TBL_W) for ln in emb]

left_col = [pad("   Latency Breakdown", B_LW)] + [pad(ln, B_LW) for ln in lat] + \
           [pad("", B_LW)] + \
           [pad(" Embedding Dim Comparison", B_LW)] + [pad(ln, B_LW) for ln in emb]

# -- All right-column tables share the same total width --
R_TBL_W = 30

qps_cws = [9, 7, 9]
qps = tbl(
    ["Workers  ", " QPS   ", " Latency "],
    [["    1    ", "  68   ", " 14.7ms "],
     ["    5    ", " 170   ", " 16.5ms "],
     ["   10    ", " 215   ", " 18.8ms "],
     ["   20    ", " 225   ", " 20.1ms "]],
    qps_cws,
)
qps = [pad(ln, R_TBL_W) for ln in qps]

mdl_cws = [7, 8, 10]
mdl = tbl(
    ["Model  ", "Train   ", "Inference "],
    [[" LR    ", "  7ms   ", "  3.5ms  "],
     [" FM    ", "185ms   ", "  3.5ms  "]],
    mdl_cws,
)
mdl = [pad(ln, R_TBL_W) for ln in mdl]

rec_cws = [6, 9, 10]
rec = tbl(
    ["Mode  ", "Latency  ", "Candidates"],
    [["Tag   ", "~1.0ms   ", "   200    "],
     ["Vec   ", "~5.0ms   ", "   200    "]],
    rec_cws,
)
rec = [pad(ln, R_TBL_W) for ln in rec]

right_col = [pad("       QPS Stress Test", B_RW)] + [pad(ln, B_RW) for ln in qps] + \
            [pad("", B_RW)] + \
            [pad("     Model Comparison", B_RW)] + [pad(ln, B_RW) for ln in mdl] + \
            [pad("", B_RW)] + \
            [pad("  Recall: Tag vs Vector", B_RW)] + [pad(ln, B_RW) for ln in rec]

parts.append(dbox(["PERFORMANCE BENCHMARK"]))
parts.append("")
parts.append(sbox_split(left_col, right_col, lw=B_LW))
parts.append("")

# ── PROJECT STRUCTURE ──
parts.append(dbox(["PROJECT STRUCTURE"]))
parts.append("")
parts.append("  src/")
parts.append("  ├── config.py               Global config (strategy switches)")
parts.append("  ├── asr/")
parts.append("  │   └── recognizer.py       Whisper ASR + mock mode")
parts.append("  ├── nlu/")
parts.append("  │   └── parser.py           Rule engine + TF-IDF classifier")
parts.append("  ├── recall/")
parts.append("  │   └── retriever.py        Tag recall + FAISS vector recall")
parts.append("  ├── ranking/")
parts.append("  │   └── ranker.py           LR baseline + FM (NumPy SGD)")
parts.append("  ├── pipeline/")
parts.append("  │   └── engine.py           Main flow + latency tracking")
parts.append("  ├── utils/")
parts.append("  │   ├── demo.py             Interactive demo (voice/text)")
parts.append("  │   ├── fetch_real_data.py  Spotify dataset download")
parts.append("  │   ├── benchmark.py        Performance benchmark suite")
parts.append("  │   └── generate_data.py    Synthetic data generator")
parts.append("  └── data/")
parts.append("      ├── music_db/           Music library CSV")
parts.append("      ├── audio/              User recordings")
parts.append("      └── query_samples.json  NLU labeled samples")
parts.append("")

# ── TECH STACK ──
parts.append(dbox(["TECH STACK"]))
parts.append("")
parts.append("  ┌──────────────┬──────────────────────────────────────┐")
parts.append("  │ ASR          │ OpenAI Whisper                       │")
parts.append("  │ NLU          │ jieba + scikit-learn (TF-IDF, LR)    │")
parts.append("  │ Recall       │ FAISS (IndexFlatIP) + NumPy + pandas │")
parts.append("  │ Ranking      │ scikit-learn (LR) + NumPy SGD (FM)   │")
parts.append("  │ Data         │ TidyTuesday Spotify (~5000 tracks)   │")
parts.append("  │ Benchmark    │ ThreadPoolExecutor, 5-dim analysis   │")
parts.append("  │ Demo         │ sounddevice + soundfile              │")
parts.append("  └──────────────┴──────────────────────────────────────┘")

# ── WRITE & VERIFY ─────────────────────────────────────────────────────

final = "\n".join(parts) + "\n"
OUT.write_text(final, encoding="utf-8")

# Verify every outer-box border sits at the expected column
lines = final.split("\n")

def verify_section(name: str, start: int, end: int, border_chars: str,
                   expected_w: int):
    """Check that every line in [start, end) ending with one of *border_chars*
    has visual width *expected_w*."""
    ok = True
    for i in range(start, min(end, len(lines))):
        ln = lines[i]
        if not ln:
            continue
        # Does this line end with a border char we care about?
        last = ln[-1]
        if last in border_chars:
            actual = sw(ln)
            if actual != expected_w:
                print(f"  MISALIGN line {i+1}: width={actual} expected={expected_w}  "
                      f"→ {ln[:60]}...")
                ok = False
    if ok:
        print(f"  [{name}] all OK (width={expected_w})")

print("Verifying borders …\n")

# Find sections by scanning for ╔ / ┌ top borders
i = 0
while i < len(lines):
    ln = lines[i]
    if ln.startswith("╔"):
        # scan to matching ╚
        j = i + 1
        while j < len(lines) and not lines[j].startswith("╚"):
            j += 1
        verify_section(f"dbox L{i+1}-{j+1}", i, j + 1, "║╗╝", CW)
        i = j
    elif ln.startswith("┌─ ") or (ln.startswith("┌") and "─" in ln and "┬" not in ln):
        j = i + 1
        while j < len(lines) and not lines[j].startswith("└"):
            j += 1
        verify_section(f"sbox L{i+1}-{j+1}", i, j + 1, "│┐┘", CW)
        i = j
    elif ln.startswith("┌") and "┬" in ln:
        j = i + 1
        while j < len(lines) and not lines[j].startswith("└"):
            j += 1
        verify_section(f"split L{i+1}-{j+1}", i, j + 1, "│┐┘", CW)
        i = j
    i += 1

print("\nDone.")
