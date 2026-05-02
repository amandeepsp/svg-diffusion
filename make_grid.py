"""Generate self-contained HTML grid with inlined SVGs."""
from pathlib import Path

def make_grid(sample_dir: str, out: str, title: str) -> None:
    sample_path = Path(sample_dir)
    files = sorted(sample_path.glob("*.svg"))[:16]
    cells = []
    for f in files:
        svg = f.read_text().replace('<?xml version="1.0"?>', '')
        svg = svg.replace('<svg ', '<svg width="200" height="200" ')
        cells.append(f'<div class="cell">{svg}<div class="label">{f.name}</div></div>')
    html = f"""<!DOCTYPE html><html><head><style>
body{{font-family:sans-serif;padding:20px;background:#f5f5f5}}
h2{{text-align:center;margin-bottom:20px}}
.grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;max-width:900px;margin:0 auto}}
.cell{{background:white;border:1px solid #ddd;padding:10px;text-align:center}}
.cell svg{{width:100%;height:200px;display:block}}
.label{{font-size:12px;color:#666;margin-top:5px}}
</style></head><body><h2>{title}</h2><div class="grid">{chr(10).join(cells)}</div></body></html>"""
    Path(out).write_text(html)
    print(f"Generated {out}")

if __name__ == "__main__":
    make_grid("outputs/samples_eos_epoch10", "grid_eos.html", "EOS Epoch 10")
