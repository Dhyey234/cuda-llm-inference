"""Render implementation diagrams as self-contained SVGs."""
from html import escape
from pathlib import Path
from shutil import copyfile

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
ASSETS.mkdir(exist_ok=True)

PALE = "#d4dff0"
WHITE = "#f5f8fb"
BLUE = "#7ab6ff"
TEAL = "#6af0ce"
GOLD = "#f0bc6a"


class Figure:
    def __init__(self, title, subtitle, height):
        self.height = height
        self.title = title
        self.parts = ['<rect width="920" height="100%" fill="#101a2b"/>']
        self.text(36, 52, title, 29, WHITE)
        self.text(36, 84, subtitle, 16)

    def text(self, x, y, text, size=16, color=PALE, anchor="start"):
        self.parts.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                          f'text-anchor="{anchor}">{escape(text)}</text>')

    def box(self, x, y, w, h, name, detail="", stroke=BLUE):
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="9" '
                          f'fill="#1b2a40" stroke="{stroke}" stroke-width="1.5"/>')
        self.text(x + w / 2, y + (h / 2 - 4 if detail else h / 2 + 6), name, 16, WHITE, "middle")
        if detail:
            self.text(x + w / 2, y + h / 2 + 17, detail, 13, PALE, "middle")

    def arrow(self, x, y, nx, ny, color=BLUE):
        self.parts.append(f'<path d="M {x} {y} L {nx} {ny}" fill="none" stroke="{color}" '
                          'stroke-width="2" marker-end="url(#arrow)"/>')

    def cell(self, x, y, w, h, color, opacity=0.55):
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" '
                          f'fill="{color}" fill-opacity="{opacity}"/>')

    def save(self, file):
        prefix = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 {self.height}"
 role="img" aria-label="{escape(self.title)}" font-family="system-ui, sans-serif">
 <defs><marker id="arrow" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto">
 <path d="M0 0 L7 3.5 L0 7Z" fill="#7ab6ff"/></marker></defs>
'''
        (ASSETS / file).write_text(prefix + "\n".join(self.parts) + "\n</svg>\n")


def architecture():
    f = Figure("Transformer decoder architecture", "Batch-one causal decoder • Qwen2.5-0.5B path", 510)
    f.box(36, 135, 139, 64, "Embedding", "tokens → 896")
    f.box(220, 135, 139, 64, "RMSNorm", "attention input")
    f.box(404, 135, 145, 64, "Q / K / V", "biased projections")
    f.box(596, 135, 286, 64, "RoPE, K/V append, causal GQA", "14 query heads share 2 KV heads", TEAL)
    for left, right in [(175, 218), (359, 402), (549, 594)]:
        f.arrow(left, 167, right, 167)
    f.arrow(738, 199, 738, 235)
    f.box(596, 237, 286, 64, "Attention output and residual", "896 channels")
    f.arrow(596, 269, 550, 269)
    f.box(404, 237, 145, 64, "RMSNorm", "MLP input")
    f.arrow(404, 269, 360, 269)
    f.box(220, 237, 139, 64, "SwiGLU MLP", "896 → 4864 → 896")
    f.arrow(220, 269, 177, 269)
    f.box(36, 237, 139, 64, "Residual add", "next layer")
    f.arrow(106, 301, 106, 356, TEAL)
    f.box(36, 358, 319, 67, "Final RMSNorm and vocabulary projection", "151,936 logits from one token row")
    f.arrow(355, 390, 400, 390)
    f.box(403, 358, 290, 67, "Select next token", "host sampling or CUDA argmax", GOLD)
    f.text(37, 470, "Repeat the attention and MLP block 24 times before the vocabulary projection.")
    f.save("architecture.svg")
    copyfile(ASSETS / "architecture.svg", ROOT / "portfolio" / "architecture.svg")


def pipeline():
    f = Figure("Inference pipeline", "Checkpoint preparation, prompt ingestion and autoregressive decode", 415)
    items = [(36, "Safetensors", "pinned checkpoint"), (251, "NANOv001", "mmap weights"),
             (466, "Device load", "optional weight packing"), (681, "Prefill", "chunked GEMM + KV append")]
    for x, name, detail in items:
        f.box(x, 131, 199, 74, name, detail)
    for i in range(3):
        f.arrow(items[i][0] + 199, 168, items[i + 1][0] - 2, 168)
    f.arrow(780, 205, 780, 269)
    f.box(681, 271, 199, 76, "Select token", "greedy or sampled", GOLD)
    f.arrow(681, 309, 632, 309)
    f.box(404, 271, 226, 76, "Decode", "GEMV + one KV append")
    f.arrow(518, 271, 518, 237)
    f.arrow(518, 237, 778, 237)
    f.text(40, 385, "The host repeats decode until EOS or the requested token count.")
    f.save("pipeline.svg")


def memory():
    f = Figure("Where inference data lives", "One CUDA stream orders all dependencies within a sequence", 478)
    rows = [("Per thread", "Registers", "accumulators, rotary pairs, online attention numerator"),
            ("Per block", "Shared memory", "GEMM tiles, warp partials, online softmax tile"),
            ("Per SM / GPU", "L1 and L2 caches", "hardware-managed cache of recent global reads"),
            ("GPU-wide", "GDDR6 device memory", "weights, FP32 KV cache, persistent activations"),
            ("Host", "CPU RAM / mapped file", "tokenizer, checkpoint pages, optional sampling and logits")]
    for i, (scope, level, data) in enumerate(rows):
        y = 124 + 59 * i
        f.text(43, y + 30, scope, 15, TEAL)
        f.box(169, y, 236, 47, level)
        f.text(429, y + 30, data, 15)
    f.text(43, 448, "Device memory holds the live model. Kernel scratch is reused across all steps.")
    f.save("gpu-memory.svg")


def tiling():
    f = Figure("Shared memory GEMM tile", "One CUDA block computes 16 prompt rows × 16 output rows", 423)
    tiles = [(95, "A • activations", BLUE), (385, "B • weights (transposed)", TEAL), (670, "C • output", GOLD)]
    for x, title, color in tiles:
        f.text(x + 80, 138, title, 17, WHITE, "middle")
        for row in range(8):
            for col in range(8):
                f.cell(x + col * 20, 160 + row * 20, 17, 17, color,
                       0.92 if (title.startswith("A") and row == 3
                                or title.startswith("B") and col == 4
                                or title.startswith("C") and (row, col) == (3, 4)) else 0.35)
    f.arrow(260, 240, 361, 240)
    f.arrow(554, 240, 647, 240)
    f.text(43, 361, "A row and a B column feed an output accumulator over successive K tiles.")
    f.text(43, 393, "C tiles mask partial rows and columns. The shared B tile has a 17-element pitch.")
    f.save("cuda-tiling.svg")


def attention():
    f = Figure("Causal attention", "Scaled query–key scores within the visible prefix", 476)
    for t in range(7):
        for pos in range(7):
            f.cell(105 + 35 * pos, 140 + 35 * t, 29, 29, TEAL if t >= pos else "#51657f",
                   0.93 if t == 4 and pos <= t else 0.52 if pos <= t else 0.23)
    f.text(109, 410, "key position →")
    f.text(36, 291, "query ↓", 13)
    f.arrow(354, 298, 422, 298)
    f.box(425, 217, 445, 80, "Stable softmax over the visible keys", "subtract the visible maximum, then normalize")
    f.arrow(649, 297, 649, 330)
    f.box(425, 333, 445, 77, "Weighted sum of visible values", "grouped queries read the same K/V head", TEAL)
    f.text(36, 446, "Online attention combines these stages in a block while iterating over short time tiles.")
    f.save("attention.svg")


def kv():
    f = Figure("Contiguous KV cache", "Per layer and per stream, K and V each use [position][KV head][channel]", 425)
    for j, name in enumerate(("Keys", "Values")):
        f.text(41, 175 + j * 91, name, 18, WHITE)
        for i in range(9):
            color = TEAL if i < 5 else GOLD if i == 5 else "#62758c"
            f.cell(147 + i * 79, 150 + j * 91, 67, 36, color, 0.28 if i > 5 else 0.8)
            f.text(181 + i * 79, 174 + j * 91, str(i), 15, WHITE, "middle")
    f.text(147, 329, "Cached prefix", 17, TEAL)
    f.text(534, 329, "Append", 17, GOLD)
    f.text(653, 329, "Unwritten positions", 17)
    f.text(41, 380, "The next query at position 5 reads slots 0–5. Reset moves the cursor back to position 0.")
    f.save("kv-cache.svg")


for draw in (architecture, pipeline, memory, tiling, attention, kv):
    draw()
