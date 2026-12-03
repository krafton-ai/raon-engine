"""Writes the README figures docs/{memory,decode,prompt}-{light,dark}.svg (plain SVG, no dependencies).
  python docs/make_figures.py"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"

THEMES = {
    "light": dict(text="#1f2328", muted="#59636e", line="#8c959f", box="#f6f8fa", box_line="#d0d7de",
                  expert="#e8590c", cache="#1a7f37", other="#0969da", extra="#8250df", ssd="#6e7781",
                  drop="#cf222e", accent_bg="#dafbe1", miss_bg="#ffebe9", ssd_bg="#eaeef2", opt_bg="#fbefff"),
    "dark": dict(text="#e6edf3", muted="#9198a1", line="#6e7681", box="#161b22", box_line="#3d444d",
                 expert="#f0883e", cache="#3fb950", other="#4493f8", extra="#ab7df8", ssd="#9198a1",
                 drop="#f85149", accent_bg="#12261e", miss_bg="#2d1517", ssd_bg="#21262d", opt_bg="#231a33"),
}


class Svg:
    def __init__(self, w, h, t):
        self.w, self.h, self.t, self.items = w, h, t, []

    def rect(self, x, y, w, h, fill, stroke=None, r=6, dash=None):
        s = f' stroke="{stroke}" stroke-width="1.2"' if stroke else ""
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.items.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}"{s}{d}/>')

    def text(self, x, y, s, size=13, color=None, weight="normal", anchor="start"):
        color = color or self.t["text"]
        s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        self.items.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" '
                          f'text-anchor="{anchor}">{s}</text>')

    def arrow(self, x1, y1, x2, y2, color=None, dash=None, label=None, lx=None, ly=None):
        color = color or self.t["line"]
        d = f' stroke-dasharray="{dash}"' if dash else ""
        mid = "m" + color.lstrip("#")  # stable id per color
        self.items.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="1.6"{d} '
                          f'marker-end="url(#{mid})"/>')
        self.markers = getattr(self, "markers", {})
        self.markers[mid] = color
        if label:
            self.text(lx if lx is not None else (x1 + x2) / 2 + 6, ly if ly is not None else (y1 + y2) / 2 - 4,
                      label, 11, self.t["muted"])

    def box(self, x, y, w, h, title, lines=(), fill=None, stroke=None, title_color=None, size=13):
        self.rect(x, y, w, h, fill or self.t["box"], stroke or self.t["box_line"])
        self.text(x + w / 2, y + 20, title, size, title_color, "600", "middle")
        for i, line in enumerate(lines):
            self.text(x + w / 2, y + 38 + 15 * i, line, 11, self.t["muted"], anchor="middle")

    def save(self, path):
        markers = "".join(
            f'<marker id="{k}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{v}"/></marker>'
            for k, v in getattr(self, "markers", {}).items())
        body = "\n".join(self.items)
        path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" '
                        f'height="{self.h}" font-family="{FONT}">\n<defs>{markers}</defs>\n{body}\n</svg>\n')


def memory(t):
    """Process peak footprint, 32 short prompts, M4 Max (runs measured for the README table)."""
    s = Svg(900, 300, t)
    s.text(20, 28, "Memory while answering short prompts (process peak, M4 Max)", 15, weight="600")
    scale = 30  # px per GB
    x0, bar_h = 190, 34
    rows = [
        ("Original model", 19.0, [("routed experts 14.4", 14.4, t["expert"]), ("other 3.1", 3.1, t["other"]),
                                  ("1.5", 1.5, t["extra"])]),
        ("Raon Engine, 8 GiB cache", 12.0, [("expert cache 8.6", 8.6, t["cache"]), ("1.8", 1.8, t["other"]),
                                           ("1.6", 1.6, t["extra"])]),
        ("Raon Engine, 6 GiB cache", 9.9, [("expert cache 6.4", 6.4, t["cache"]), ("1.8", 1.8, t["other"]),
                                          ("1.7", 1.7, t["extra"])]),
        ("Raon Engine, 4 GiB cache", 7.8, [("cache 4.3", 4.3, t["cache"]), ("1.8", 1.8, t["other"]),
                                          ("1.7", 1.7, t["extra"])]),
    ]
    for i, (name, total, parts) in enumerate(rows):
        y = 52 + i * 50
        s.text(x0 - 12, y + 22, name, 13, anchor="end")
        x = x0
        for label, gb, color in parts:
            w = gb * scale
            s.rect(x, y, w, bar_h, color, r=3)
            s.text(x + w / 2, y + 22, label, 11, "#ffffff", "600", "middle")
            x += w
        s.text(x + 8, y + 22, f"{total:.1f} GB", 13, weight="600")
    lx = x0
    for label, color in (("routed experts in memory", t["expert"]), ("expert cache", t["cache"]),
                         ("other weights (embedding on disk)", t["other"]),
                         ("KV cache, runtime", t["extra"])):
        s.rect(lx, 256, 12, 12, color, r=2)
        s.text(lx + 18, 266, label, 11, t["muted"])
        lx += 32 + 5.6 * len(label)
    s.text(x0, 290, "Process peak footprint (/usr/bin/time -l), loading included, generate.py's engine. The experts stay in a 14.4 GB file on the SSD.",
           11, t["muted"])
    return s


def decode(t):
    s = Svg(900, 470, t)
    s.text(20, 28, "Generating one token", 15, weight="600")
    # model pipeline with the optional features
    s.box(20, 46, 120, 50, "token", ["last generated"])
    s.box(180, 46, 300, 50, "24 layers", ["attention + mixture of experts (below)"])
    s.box(520, 46, 180, 50, "output head", ["scores every vocabulary token"])
    s.box(740, 46, 140, 50, "next token", ["greedy or sampled"])
    s.arrow(140, 71, 178, 71)
    s.arrow(480, 71, 518, 71)
    s.arrow(700, 71, 738, 71)
    s.rect(520, 106, 180, 40, t["opt_bg"], t["extra"], dash="4,3")
    s.text(610, 122, "--two-stage-head", 11, t["extra"], "600", "middle")
    s.text(610, 138, "2-bit head picks candidates", 11, t["extra"], anchor="middle")
    s.rect(180, 106, 300, 40, t["opt_bg"], t["extra"], dash="4,3")
    s.text(330, 122, "--draft", 11, t["extra"], "600", "middle")
    s.text(330, 138, "a draft proposes ~6 tokens, one pass checks them", 11, t["extra"], anchor="middle")
    # inside one MoE layer
    s.rect(20, 166, 860, 290, "none", t["box_line"], dash="3,3")
    s.text(36, 188, "inside one mixture-of-experts layer (turbo, the default)", 12, t["muted"], "600")
    s.box(40, 206, 170, 56, "router", ["top 6 of 128 experts;", "cached ones get +beta"])
    s.box(270, 196, 270, 56, "expert in the cache", ["computed from memory (98% at 8 GiB)"],
          fill=t["accent_bg"], stroke=t["cache"], title_color=t["cache"])
    s.box(270, 276, 270, 56, "expert not in the cache", ["dropped for this token", "(other weights rescaled)"],
          fill=t["miss_bg"], stroke=t["drop"], title_color=t["drop"])
    s.arrow(210, 226, 268, 222, t["cache"], label="hit", lx=226, ly=214)
    s.arrow(210, 246, 268, 296, t["drop"], label="miss", lx=212, ly=284)
    s.box(600, 196, 260, 56, "expert cache, per layer", ["fixed slots, least recently used out"],
          fill=t["accent_bg"], stroke=t["cache"], title_color=t["cache"])
    s.box(600, 356, 260, 64, "model files on the SSD", ["experts read from the safetensors,", "bypassing the OS file cache"],
          fill=t["ssd_bg"], stroke=t["ssd"])
    s.arrow(598, 224, 542, 224, t["cache"])
    s.arrow(540, 318, 640, 354, t["drop"], dash="5,4", label="read in the background", lx=420, ly=356)
    s.arrow(760, 354, 760, 254, t["ssd"], dash="5,4")
    s.text(752, 310, "usable from the next token", 11, t["muted"], anchor="end")
    s.text(40, 446, "The token never waits for the SSD. exact mode: a missing expert is read before the layer runs (same output as the original).",
           11, t["muted"])
    return s


def prompt(t):
    s = Svg(860, 250, t)
    s.text(20, 28, "Processing a prompt (exact experts, pieces of 8192 tokens)", 15, weight="600")
    s.box(20, 60, 170, 60, "prompt tokens", ["all tokens of a layer", "routed together"])
    s.box(240, 46, 270, 60, "experts in the cache", ["computed in place on the cache slots"],
          fill=t["accent_bg"], stroke=t["cache"], title_color=t["cache"])
    s.box(240, 124, 270, 60, "experts not in the cache", ["read from the SSD into small buffers;", "the next layer's likely ones read ahead"],
          fill=t["ssd_bg"], stroke=t["ssd"])
    s.box(560, 84, 280, 64, "layer output", ["the same bits as computing", "all experts at once"])
    s.arrow(190, 82, 238, 76, t["cache"])
    s.arrow(190, 98, 238, 154, t["ssd"])
    s.arrow(510, 76, 558, 104, t["cache"])
    s.arrow(510, 154, 558, 130, t["ssd"])
    s.text(20, 212, "On a cold start the prompt's most used experts fill the free cache slots.", 12, t["muted"])
    s.text(20, 230, "--prompt-mode scratch: copy into a buffer of all 128 experts instead (about 0.74 GB more memory, faster long prompts).",
           12, t["muted"])
    return s


for name, fn in (("memory", memory), ("decode", decode), ("prompt", prompt)):
    for theme, t in THEMES.items():
        fn(t).save(HERE / f"{name}-{theme}.svg")
print("wrote", sorted(p.name for p in HERE.glob("*.svg")))
