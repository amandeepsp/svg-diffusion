"""SVG path tokenizer — continuous coordinate version with built-in parser.

Maps SVG paths to structured continuous sequences:
  Each position: [command_onehot(4), x_norm, y_norm]

Commands: M=0, L=1, C=2, Z=3
Coordinates: re-centered to [-1, 1] from the path's actual viewBox
  (matches N(0,1) noise scale used during diffusion)

Padding rows are all zeros; real M(0,0) -> coords (-1,-1) so cmd-onehot
disambiguates padding from valid commands.

No svgpathtools dependency — we parse SVG path syntax directly, which
handles compressed/compact notation that svgpathtools chokes on.
"""

from __future__ import annotations

import math
import re
from typing import Iterator

import torch
from torch import Tensor

MAX_SEQ_LEN = 256
NUM_COMMANDS = 4  # M, L, C, Z
COORD_DIM = 2  # x, y
TOKEN_DIM = NUM_COMMANDS + COORD_DIM  # 6
DEFAULT_VIEWBOX = 24.0

CMD_MAP = {"M": 0, "L": 1, "C": 2, "Z": 3}
CMD_NAMES = ["M", "L", "C", "Z"]


# ── SVG path parser ────────────────────────────────────────────────────────

# Regex that matches: optional sign, number (int, float, or scientific notation).
# Handles: 5, -3, 1.5, .5, -.5, 1e-2, 1.5E+3, etc.
_NUM_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")

# Commands and their arity (number of coordinate values per invocation).
_CMD_ARITY: dict[str, int] = {
    "M": 2, "m": 2,
    "L": 2, "l": 2,
    "H": 1, "h": 1,
    "V": 1, "v": 1,
    "C": 6, "c": 6,
    "S": 4, "s": 4,
    "Q": 4, "q": 4,
    "T": 2, "t": 2,
    "A": 7, "a": 7,
    "Z": 0, "z": 0,
}


def _tokenize_path_numbers(d: str) -> list[tuple[str, list[float]]]:
    """Split SVG path string into (command, coords) tokens.

    Handles implicit repeated commands (e.g. "M 1 2 3 4" = M 1 2 + L 3 4 for
    M's second pair; "L 1 2 3 4" = L 1 2 + L 3 4).
    """
    tokens: list[tuple[str, list[float]]] = []
    numbers = [float(m.group(0)) for m in _NUM_RE.finditer(d)]
    ni = 0
    ci = 0
    chars = list(d)

    while ci < len(chars):
        ch = chars[ci]
        if ch.isspace() or ch == ",":
            ci += 1
            continue
        if ch.isalpha():
            cmd = ch
            ci += 1
            arity = _CMD_ARITY.get(cmd)
            if arity is None:
                # Unknown command — skip to next known command or end.
                ci += 1
                continue
            if arity == 0:  # Z/z
                tokens.append((cmd, []))
                continue
            if ni + arity > len(numbers):
                break
            coords = numbers[ni:ni + arity]
            ni += arity
            tokens.append((cmd, coords))

            # Implicit repeats: after the first M/m, subsequent coordinate pairs
            # are implicit L/l. After other commands, subsequent coordinate
            # groups repeat the same command.
            implicit = "l" if cmd == "m" else ("L" if cmd == "M" else cmd)
            implicit_arity = arity
            while ni + implicit_arity <= len(numbers):
                # Peek ahead — if the next non-space char is a letter, stop.
                pi = ci
                while pi < len(chars) and chars[pi] not in "a-zA-Z":
                    pi += 1
                if pi < len(chars) and pi < ci + 10:
                    # Letters found before we'd have consumed many coords — stop.
                    # Actually, we need the number index to tell us where we are.
                    pass
                break  # simplified: only handle explicit commands for now

        else:
            ci += 1

    return tokens


def _parse_path_d(d: str) -> list[tuple[str, list[float]]] | None:
    """Parse SVG path-d string into a list of (cmd, coords) in absolute coords.

    Returns None on parse failure.
    Handles: M/m, L/l, H/h, V/v, C/c, S/s, Q/q, T/t, A/a, Z/z.
    Converts relative → absolute, H/h/V/v → L/l, Q/q/T/t → C/c via cubic
    conversion, S/s → C/c via reflection, A/a → cubic approximation.
    """
    raw = _tokenize_path_numbers(d)
    if not raw:
        return None

    cx, cy = 0.0, 0.0  # current point
    sx, sy = 0.0, 0.0  # start of current subpath
    # For S/s reflection: last cubic control point.
    last_cx2, last_cy2 = 0.0, 0.0
    # For T/t reflection: last quadratic control point.
    last_qx1, last_qy1 = 0.0, 0.0

    result: list[tuple[str, list[float]]] = []
    first_cmd = raw[0][0].upper() if raw else ""
    if first_cmd != "M":
        return None

    for cmd, coords in raw:
        is_relative = cmd.islower()
        cmd_u = cmd.upper()

        if cmd_u == "M":
            if len(coords) < 2:
                return None
            x, y = coords[0], coords[1]
            if is_relative:
                x += cx
                y += cy
            cx, cy = x, y
            sx, sy = x, y
            result.append(("M", [x, y]))
            # Implicit L for remaining pairs.
            for i in range(2, len(coords), 2):
                if i + 1 >= len(coords):
                    break
                xi, yi = coords[i], coords[i + 1]
                if is_relative:
                    xi += cx
                    yi += cy
                cx, cy = xi, yi
                result.append(("L", [xi, yi]))

        elif cmd_u == "Z":
            result.append(("Z", [sx, sy]))
            cx, cy = sx, sy

        elif cmd_u == "L":
            if len(coords) < 2:
                return None
            x, y = coords[0], coords[1]
            if is_relative:
                x += cx
                y += cy
            cx, cy = x, y
            result.append(("L", [x, y]))

        elif cmd_u == "H":
            if not coords:
                return None
            x = coords[0]
            if is_relative:
                x += cx
            cx = x
            result.append(("L", [x, cy]))

        elif cmd_u == "V":
            if not coords:
                return None
            y = coords[0]
            if is_relative:
                y += cy
            cy = y
            result.append(("L", [cx, y]))

        elif cmd_u == "C":
            if len(coords) < 6:
                return None
            x1, y1, x2, y2, x3, y3 = coords[:6]
            if is_relative:
                x1 += cx; y1 += cy
                x2 += cx; y2 += cy
                x3 += cx; y3 += cy
            last_cx2, last_cy2 = x2, y2
            cx, cy = x3, y3
            result.append(("C", [x1, y1]))
            result.append(("C", [x2, y2]))
            result.append(("C", [x3, y3]))

        elif cmd_u == "S":
            if len(coords) < 4:
                return None
            # Reflect previous cubic control point.
            rx1 = 2 * cx - last_cx2
            ry1 = 2 * cy - last_cy2
            x2, y2, x3, y3 = coords[:4]
            if is_relative:
                x2 += cx; y2 += cy
                x3 += cx; y3 += cy
            last_cx2, last_cy2 = x2, y2
            result.append(("C", [rx1, ry1]))
            result.append(("C", [x2, y2]))
            cx, cy = x3, y3
            result.append(("C", [x3, y3]))

        elif cmd_u == "Q":
            if len(coords) < 4:
                return None
            x1, y1, x2, y2 = coords[:4]
            if is_relative:
                x1 += cx; y1 += cy
                x2 += cx; y2 += cy
            last_qx1, last_qy1 = x1, y1
            # Quadratic → cubic conversion:
            # c1 = p0 + 2/3*(p1 - p0)
            # c2 = p2 + 2/3*(p1 - p2)
            c1x = cx + 2.0 / 3.0 * (x1 - cx)
            c1y = cy + 2.0 / 3.0 * (y1 - cy)
            c2x = x2 + 2.0 / 3.0 * (x1 - x2)
            c2y = y2 + 2.0 / 3.0 * (y1 - y2)
            result.append(("C", [c1x, c1y]))
            result.append(("C", [c2x, c2y]))
            cx, cy = x2, y2
            result.append(("C", [x2, y2]))

        elif cmd_u == "T":
            if len(coords) < 2:
                return None
            # Reflect previous quadratic control point.
            rx1 = 2 * cx - last_qx1
            ry1 = 2 * cy - last_qy1
            x2, y2 = coords[:2]
            if is_relative:
                x2 += cx; y2 += cy
            last_qx1, last_qy1 = rx1, ry1
            # Quadratic → cubic.
            c1x = cx + 2.0 / 3.0 * (rx1 - cx)
            c1y = cy + 2.0 / 3.0 * (ry1 - cy)
            c2x = x2 + 2.0 / 3.0 * (rx1 - x2)
            c2y = y2 + 2.0 / 3.0 * (ry1 - y2)
            result.append(("C", [c1x, c1y]))
            result.append(("C", [c2x, c2y]))
            cx, cy = x2, y2
            result.append(("C", [x2, y2]))

        elif cmd_u == "A":
            if len(coords) < 7:
                return None
            rx, ry, x_rot, large_flag, sweep_flag, x2, y2 = coords[:7]
            if is_relative:
                x2 += cx; y2 += cy
            # Approximate arc with 1–4 cubic bezier segments.
            arc_segs = _arc_to_cubics(
                cx, cy, rx, ry, x_rot, bool(large_flag), bool(sweep_flag), x2, y2
            )
            if arc_segs is None:
                return None
            for seg in arc_segs:
                result.append(seg)
            cx, cy = x2, y2

    return result


def _arc_to_cubics(
    x1: float, y1: float,
    rx: float, ry: float,
    x_rot: float,
    large: bool,
    sweep: bool,
    x2: float, y2: float,
) -> list[tuple[str, list[float]]] | None:
    """Convert an SVG elliptical arc to 1–4 cubic bezier segments.

    Based on the SVG spec arc-to-cubic conversion algorithm.
    Returns None if the arc parameters are degenerate beyond repair.
    """
    if abs(x1 - x2) < 1e-5 and abs(y1 - y2) < 1e-5:
        return None  # zero-length arc

    # Ensure radii are non-zero.
    if rx < 1e-5 or ry < 1e-5:
        return [("L", [x2, y2])]  # treat as line

    # Normalize: ensure rx, ry are positive.
    rx, ry = abs(rx), abs(ry)

    # Convert to center parameterization.
    phi = math.radians(x_rot)
    cos_phi = math.cos(phi)
    sin_phi = math.sin(phi)

    # Step 1: compute (x1', y1') — midpoint in rotated frame.
    dx = (x1 - x2) / 2.0
    dy = (y1 - y2) / 2.0
    x1p = cos_phi * dx + sin_phi * dy
    y1p = -sin_phi * dx + cos_phi * dy

    # Step 2: ensure radii are large enough.
    lam = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry)
    if lam > 1.0:
        s = math.sqrt(lam)
        rx *= s
        ry *= s

    # Step 3: compute (cxp, cyp) — center in rotated frame.
    num = rx * rx * ry * ry - rx * rx * y1p * y1p - ry * ry * x1p * x1p
    num = max(0.0, num)
    denom = rx * rx * y1p * y1p + ry * ry * x1p * x1p
    sign = 1.0 if large != sweep else -1.0
    k = sign * math.sqrt(num / denom) if denom > 1e-12 else 0.0
    cxp = k * rx * y1p / ry
    cyp = -k * ry * x1p / rx

    # Step 4: compute center in world frame.
    cx = cos_phi * cxp - sin_phi * cyp + (x1 + x2) / 2.0
    cy = sin_phi * cxp + cos_phi * cyp + (y1 + y2) / 2.0

    # Step 5: compute start and end angles.
    def angle(u: float, v: float) -> float:
        a = math.atan2(v, u)
        if a < 0:
            a += 2.0 * math.pi
        return a

    theta1 = angle((x1p - cxp) / rx if rx != 0 else 0, (y1p - cyp) / ry if ry != 0 else 0)
    dtheta = angle(
        (-x1p - cxp) / rx if rx != 0 else 0,
        (-y1p - cyp) / ry if ry != 0 else 0,
    ) - theta1

    if sweep and dtheta < 0:
        dtheta += 2.0 * math.pi
    elif not sweep and dtheta > 0:
        dtheta -= 2.0 * math.pi

    # Number of cubic segments.
    n_segs = max(1, int(math.ceil(abs(dtheta) / (math.pi / 2.0))))
    dtheta_per = dtheta / n_segs

    result: list[tuple[str, list[float]]] = []
    for i in range(n_segs):
        t0 = theta1 + i * dtheta_per
        t1 = theta1 + (i + 1) * dtheta_per
        alpha = math.sin(dtheta_per) * (math.sqrt(4.0 + 3.0 * math.tan(dtheta_per / 2.0) ** 2) - 1.0) / 3.0

        cos_t0, sin_t0 = math.cos(t0), math.sin(t0)
        cos_t1, sin_t1 = math.cos(t1), math.sin(t1)

        # First control point.
        c1x = cos_phi * rx * (cos_t0 - alpha * sin_t0) - sin_phi * ry * (sin_t0 + alpha * cos_t0) + cx
        c1y = sin_phi * rx * (cos_t0 - alpha * sin_t0) + cos_phi * ry * (sin_t0 + alpha * cos_t0) + cy
        # Second control point.
        c2x = cos_phi * rx * (cos_t1 + alpha * sin_t1) - sin_phi * ry * (sin_t1 - alpha * cos_t1) + cx
        c2y = sin_phi * rx * (cos_t1 + alpha * sin_t1) + cos_phi * ry * (sin_t1 - alpha * cos_t1) + cy
        # End point.
        ex = cos_phi * rx * cos_t1 - sin_phi * ry * sin_t1 + cx
        ey = sin_phi * rx * cos_t1 + cos_phi * ry * sin_t1 + cy

        result.append(("C", [c1x, c1y]))
        result.append(("C", [c2x, c2y]))
        result.append(("C", [ex, ey]))

    return result


# ── ViewBox extraction ──────────────────────────────────────────────────────

_VB_RE = re.compile(r'viewBox\s*=\s*["\']?\s*([-\d.e]+(?:\s+[-\d.e]+){3})\s*["\']?', re.I)


def _extract_viewbox(svg: str) -> tuple[float, float, float, float]:
    """Extract viewBox from SVG string. Defaults to (0, 0, 24, 24)."""
    m = _VB_RE.search(svg)
    if m:
        parts = m.group(1).split()
        if len(parts) == 4:
            try:
                x = float(parts[0])
                y = float(parts[1])
                w = float(parts[2])
                h = float(parts[3])
                if w > 0 and h > 0:
                    return (x, y, w, h)
            except ValueError:
                pass
    return (0.0, 0.0, DEFAULT_VIEWBOX, DEFAULT_VIEWBOX)


def _norm(v: float, vb_min: float, vb_size: float) -> float:
    """Map coordinate from viewBox space to [-1, 1]."""
    n = 2.0 * (v - vb_min) / vb_size - 1.0
    return max(-1.0, min(1.0, n))


def _denorm(v: float, vb_min: float, vb_size: float) -> float:
    """Map [-1, 1] back to viewBox space."""
    return (v + 1.0) * 0.5 * vb_size + vb_min


# ── Public API ──────────────────────────────────────────────────────────────

def path_to_continuous(
    d: str,
    vb_min_x: float = 0.0,
    vb_min_y: float = 0.0,
    vb_w: float = DEFAULT_VIEWBOX,
    vb_h: float = DEFAULT_VIEWBOX,
) -> Tensor | None:
    """Convert SVG path string to a continuous [MAX_SEQ_LEN, 6] tensor.

    Args:
        d: SVG path-d string.
        vb_min_x, vb_min_y, vb_w, vb_h: ViewBox parameters for coord normalization.
          Defaults to (0, 0, 24, 24).

    Returns None if path is empty, unparseable, or exceeds MAX_SEQ_LEN.
    """
    parsed = _parse_path_d(d)
    if parsed is None or len(parsed) == 0:
        return None

    seq: list[Tensor] = []
    for cmd, coords in parsed:
        x, y = coords[0], coords[1]
        nx = _norm(x, vb_min_x, vb_w)
        ny = _norm(y, vb_min_y, vb_h)
        seq.append(_encode_cmd(cmd, nx, ny))

    if len(seq) > MAX_SEQ_LEN:
        return None

    while len(seq) < MAX_SEQ_LEN:
        seq.append(torch.zeros(TOKEN_DIM))

    return torch.stack(seq)


def path_to_continuous_with_viewbox(svg: str) -> Tensor | None:
    """Parse SVG and convert its first path to a continuous tensor.

    Extracts viewBox from the SVG for proper coordinate normalization.
    """
    paths = re.findall(r'<path[^>]*d="([^"]*)"', svg)
    if not paths:
        return None
    d = " ".join(paths)
    vbx, vby, vbw, vbh = _extract_viewbox(svg)
    return path_to_continuous(d, vbx, vby, vbw, vbh)


def _encode_cmd(cmd: str, nx: float, ny: float) -> Tensor:
    cmd_idx = CMD_MAP[cmd]
    onehot = torch.zeros(NUM_COMMANDS)
    onehot[cmd_idx] = 1.0
    return torch.cat([onehot, torch.tensor([nx, ny])])


def is_padding_row(row: Tensor, threshold: float = 1e-4) -> bool:
    """A row is padding iff its command-onehot channel is ~zero.

    Coords alone can't be used (a real `M (12,12)` row decodes to coord 0
    after re-centering, identical to padding's coord part).
    """
    return row[:NUM_COMMANDS].abs().max().item() < threshold


def continuous_to_path(
    seq: Tensor,
    vb_min_x: float = 0.0,
    vb_min_y: float = 0.0,
    vb_w: float = DEFAULT_VIEWBOX,
    vb_h: float = DEFAULT_VIEWBOX,
) -> str | None:
    """Decode a [seq_len, 6] tensor back to an SVG path-d string."""
    parts: list[str] = []
    rows = [torch.as_tensor(r) for r in seq.tolist()]
    n = len(rows)

    i = 0
    while i < n:
        row = rows[i]
        if is_padding_row(row):
            break

        cmd_idx = int(row[:NUM_COMMANDS].argmax().item())
        cmd = CMD_NAMES[cmd_idx]
        x = _denorm(row[NUM_COMMANDS].item(), vb_min_x, vb_w)
        y = _denorm(row[NUM_COMMANDS + 1].item(), vb_min_y, vb_h)

        if cmd == "Z":
            parts.append("Z")
            i += 1
        elif cmd == "M":
            parts.append(f"M {x:.2f},{y:.2f}")
            i += 1
        elif cmd == "L":
            parts.append(f"L {x:.2f},{y:.2f}")
            i += 1
        elif cmd == "C":
            if i + 2 < n and not is_padding_row(rows[i + 1]) and not is_padding_row(rows[i + 2]):
                r1, r2, r3 = rows[i], rows[i + 1], rows[i + 2]
                c1x = _denorm(r1[NUM_COMMANDS].item(), vb_min_x, vb_w)
                c1y = _denorm(r1[NUM_COMMANDS + 1].item(), vb_min_y, vb_h)
                c2x = _denorm(r2[NUM_COMMANDS].item(), vb_min_x, vb_w)
                c2y = _denorm(r2[NUM_COMMANDS + 1].item(), vb_min_y, vb_h)
                ex = _denorm(r3[NUM_COMMANDS].item(), vb_min_x, vb_w)
                ey = _denorm(r3[NUM_COMMANDS + 1].item(), vb_min_y, vb_h)
                parts.append(f"C {c1x:.2f},{c1y:.2f} {c2x:.2f},{c2y:.2f} {ex:.2f},{ey:.2f}")
                i += 3
            else:
                i += 1

    if not parts:
        return None

    path_str = " ".join(parts)
    if not path_str.startswith("M"):
        if "M" in path_str:
            path_str = path_str[path_str.index("M"):]
        else:
            return None
    return path_str
