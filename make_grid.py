"""Generate self-contained HTML grids with inlined SVGs."""

from __future__ import annotations

from pathlib import Path

from datasets import load_dataset


def make_generated_grid(sample_dir: str = "outputs/samples_v2", out: str = "grid.html") -> None:
    """Inline generated SVGs into a single HTML file."""
    sample_path = Path(sample_dir)
    files = sorted(sample_path.glob("ddim_*.svg"))[:16]
    
    cells = []
    for f in files:
        svg = f.read_text()
        # Remove XML declaration, keep just the svg tag
        svg = svg.replace('<?xml version="1.0"?>', '')
        # Add explicit width/height to svg tag
        svg = svg.replace('<svg ', '<svg width="200" height="200" ')
        cells.append(f'<div class="cell">{svg}<div class="label">{f.name}</div></div>')
    
    html = f"""<!DOCTYPE html>
<html>
<head>
<style>
  body {{ font-family: sans-serif; padding: 20px; background: #f5f5f5; }}
  h2 {{ text-align: center; margin-bottom: 20px; }}
  .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; max-width: 900px; margin: 0 auto; }}
  .cell {{ background: white; border: 1px solid #ddd; padding: 10px; text-align: center; }}
  .cell svg {{ width: 100%; height: 200px; display: block; }}
  .label {{ font-size: 12px; color: #666; margin-top: 5px; }}
</style>
</head>
<body>
<h2>Generated Samples (Epoch 30, Cosine Schedule, 80k data)</h2>
<div class="grid">
{chr(10).join(cells)}
</div>
</body>
</html>"""
    
    Path(out).write_text(html)
    print(f"Generated {out} with {len(cells)} samples")


def make_data_grid(n: int = 16, out: str = "data_grid.html") -> None:
    """Inline real dataset SVGs into a single HTML file."""
    ds = load_dataset("starvector/svg-icons-simple", split="train")
    
    cells = []
    for i, ex in enumerate(ds):
        if i >= n:
            break
        svg = ex["Svg"]
        fname = ex["Filename"]
        if 'viewBox' not in svg:
            svg = svg.replace('<svg', '<svg viewBox="0 0 24 24"')
        # Add explicit width/height
        svg = svg.replace('<svg ', '<svg width="200" height="200" ')
        cells.append(f'<div class="cell">{svg}<div class="label">{fname}</div></div>')
    
    html = f"""<!DOCTYPE html>
<html>
<head>
<style>
  body {{ font-family: sans-serif; padding: 20px; background: #f5f5f5; }}
  h2 {{ text-align: center; margin-bottom: 20px; }}
  .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; max-width: 900px; margin: 0 auto; }}
  .cell {{ background: white; border: 1px solid #ddd; padding: 10px; text-align: center; }}
  .cell svg {{ width: 100%; height: 200px; display: block; }}
  .label {{ font-size: 12px; color: #666; margin-top: 5px; }}
</style>
</head>
<body>
<h2>Real Dataset Samples (starvector/svg-icons-simple)</h2>
<div class="grid">
{chr(10).join(cells)}
</div>
</body>
</html>"""
    
    Path(out).write_text(html)
    print(f"Generated {out} with {len(cells)} real samples")


if __name__ == "__main__":
    make_generated_grid()
    make_data_grid()
