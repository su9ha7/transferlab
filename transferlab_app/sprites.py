"""8-bit club shirts, seen from the back with the player's name and number. Drawn from facts only."""
from __future__ import annotations

from functools import lru_cache

# 2026/27 home shirts, from club launch notes and kit reviews. Badges, sponsors and maker logos are left off.
# base, second (stripe/pattern colour), sleeves, collar, cuffs, pattern, collar style
KITS = {
    "Arsenal": ("#D4001F", "#B0001A", "#FFFFFF", "#7A1430", "#7A1430", "twotone", "crew"),
    "Aston Villa": ("#5E0F32", "#5E0F32", "#5E0F32", "#95BFE5", "#95BFE5", "solid", "polo"),
    "Bournemouth": ("#DA291C", "#111111", None, "#C9A227", "#C9A227", "stripes3", "crew"),
    "Brentford": ("#E30613", "#FFFFFF", "#E30613", "#F2B632", "#F2B632", "stripes2", "crew"),
    "Brighton": ("#0057B8", "#FFFFFF", "#0057B8", "#FFFFFF", "#FFFFFF", "pinstripes", "crew"),
    "Chelsea": ("#034694", "#034694", "#034694", "#C9A227", "#C9A227", "solid", "polo"),
    "Coventry City": ("#3E8FD0", "#FFFFFF", None, "#1F4E8C", "#1F4E8C", "stripes2", "crew"),
    "Crystal Palace": ("#FFFFFF", "#C4122E", "#FFFFFF", "#1B458F", "#1B458F", "sash", "crew"),
    "Everton": ("#0033A0", "#0033A0", "#0033A0", "#FFD100", "#FFD100", "solid", "crew"),
    "Fulham": ("#FFFFFF", "#F2F2F2", "#FFFFFF", "#D0102A", "#111111", "solid", "crew"),
    "Hull City": ("#F5A12D", "#111111", None, "#FFFFFF", "#FFFFFF", "stripes3", "polo"),
    "Ipswich Town": ("#0044A9", "#FFFFFF", "#0044A9", "#13265C", "#FFFFFF", "sidestripe", "crew"),
    "Leeds": ("#FFFFFF", "#1D428A", "#FFFFFF", "#1D428A", "#1D428A", "bands", "crew"),
    "Liverpool": ("#A4122A", "#C8102E", "#A4122A", "#A4122A", "#A4122A", "flecks", "crew"),
    "Man City": ("#6CABDD", "#FFFFFF", "#6CABDD", "#1C2C5B", "#6CABDD", "fade", "crew"),
    "Man Utd": ("#DA291C", "#DA291C", "#DA291C", "#111111", "#111111", "solid", "polo"),
    "Newcastle": ("#111111", "#FFFFFF", None, "#2A9FD8", "#111111", "barcode", "crew"),
    "Nott'm Forest": ("#DD0000", "#B30000", "#DD0000", "#DD0000", "#FFFFFF", "flecks", "crew"),
    "Spurs": ("#FFFFFF", "#ECEEF3", "#FFFFFF", "#132257", "#132257", "diagonal", "crew"),
    "Sunderland": ("#EB172B", "#FFFFFF", None, "#FFFFFF", "#FFFFFF", "stripes2", "polo"),
}
DEFAULT_KIT = ("#8C8AA8", "#8C8AA8", "#8C8AA8", "#FFFFFF", "#FFFFFF", "solid", "crew")
KEEPER_KITS = ["#C6F432", "#FFB000", "#9B59FF", "#2ED3B7", "#FF6FB5"]
WHITE = "#FFFFFF"

SHIRT = [
    ".......CCCCCCCC.......",
    ".....PPPPPPPPPPPP.....",
    "...QQPPPPPPPPPPPPQQ...",
    "..QQQPPPPPPPPPPPPQQQ..",
    ".QQQQPPPPPPPPPPPPQQQQ.",
    "QQQQQPPPPPPPPPPPPQQQQQ",
    "QQQQ.PPPPPPPPPPPP.QQQQ",
    "TTTT.PPPPPPPPPPPP.TTTT",
    *[".....PPPPPPPPPPPP....."] * 12,
]
POLO = ".....CCCCCCCCCCCC....."      # a fold-over collar shows as a wide band across the back
BARCODE = [3, 1, 1, 2, 1, 3, 2, 1, 1, 2]   # Newcastle: bars of varying widths, black first


def _body(pattern: str, base: str, second: str, x: int, y: int) -> str:
    """Colour of torso pixel (x, y); x runs 0-11 across the back, y 1-19 down it."""
    if pattern in ("stripes2", "stripes3"):
        width = int(pattern[-1])
        return second if (x // width) % 2 else base
    if pattern == "pinstripes":
        return second if x % 3 == 1 else base
    if pattern == "bands":
        return {6: second, 12: second, 7: "#FFCD00", 13: "#FFCD00"}.get(y, base)
    if pattern == "sash":
        d = x - (y - 1)
        return "#C4122E" if d in (0, 1) else "#1B458F" if d in (2, 3) else base
    if pattern == "barcode":
        edge, colour = 0, base
        for i, w in enumerate(BARCODE * 2):
            edge += w
            if x < edge:
                return base if i % 2 == 0 else second
        return colour
    if pattern == "fade":
        t = max(0.0, min(1.0, (y - 4) / 15))
        mix = [round(int(base[i:i + 2], 16) * (1 - t) + 255 * t) for i in (1, 3, 5)]
        return "#" + "".join(f"{c:02X}" for c in mix)
    if pattern == "twotone":
        return second if (x + y) % 4 == 0 else base
    if pattern == "flecks":
        return second if (x * 7 + y * 3) % 11 == 0 else base
    if pattern == "diagonal":
        return second if (x + y) % 5 == 0 else base
    if pattern == "sidestripe":
        return second if x in (0, 11) else base
    return base


def _contrast(hex_colour: str) -> str:
    r, g, b = (int(hex_colour[i:i + 2], 16) for i in (1, 3, 5))
    return "#111111" if 0.299 * r + 0.587 * g + 0.114 * b > 150 else WHITE


@lru_cache(maxsize=2048)
def shirt_svg(team: str, role: str, name: str, number: int | None = None, size: int = 8) -> str:
    """The back of his club shirt, with his surname and, when known, his squad number."""
    base, second, sleeves, collar, cuffs, pattern, style = KITS.get(team, DEFAULT_KIT)
    if role == "Goalkeeper":
        base = second = sleeves = KEEPER_KITS[sum(map(ord, team)) % len(KEEPER_KITS)]
        collar = cuffs = "#111111"
        pattern = "solid"
    rows = [POLO if style == "polo" and y == 1 else row for y, row in enumerate(SHIRT)]
    rects = []
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            if ch == ".":
                continue
            if ch == "P":
                colour = _body(pattern, base, second, x - 5, y)
            elif ch == "Q":
                # Striped shirts carry the stripes onto the sleeves when no sleeve colour is set.
                colour = sleeves or (second if (x // 2) % 2 else base)
            else:
                colour = {"C": collar, "T": cuffs}[ch]
            rects.append(f'<rect x="{x}" y="{y}" width="1" height="1" fill="{colour}"/>')
    striped = pattern in ("stripes2", "stripes3", "barcode", "pinstripes", "sash", "bands")
    shirt = base
    ink = _contrast(shirt)
    edge = (WHITE if ink != WHITE else "#111111") if striped else shirt
    surname = name.split()[-1].upper()
    squeeze = f' textLength="{min(11, len(surname) * 1.25):.2f}" lengthAdjust="spacingAndGlyphs"' if len(surname) > 7 else ""
    text = (f'<text x="11" y="4.4" font-size="1.25" text-anchor="middle"{squeeze} fill="{ink}" stroke="{edge}" '
            f'stroke-width="0.25" paint-order="stroke" font-family="\'Press Start 2P\', monospace">{surname}</text>')
    if number is not None:
        text += (f'<text x="11" y="15" font-size="{6 if number < 10 else 5.2}" text-anchor="middle" fill="{ink}" '
                 f'stroke="{edge}" stroke-width="0.5" paint-order="stroke" '
                 f'font-family="\'Press Start 2P\', monospace">{number}</text>')
    w, h = len(SHIRT[0]), len(SHIRT)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w * size}" height="{h * size}" '
            f'shape-rendering="crispEdges" role="img" aria-label="{team} shirt">{"".join(rects)}{text}</svg>')
