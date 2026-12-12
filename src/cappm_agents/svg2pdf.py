"""把手写的方案图 SVG（figures/M*.svg）转成纯矢量 PDF：内联进一页 HTML，页面尺寸等于 SVG 尺寸，用无界面 Chrome 打印。
可选 --png 同时出一张 2 倍预览图（放临时目录，用来目检，不进报告）。
用法：~/.local/bin/uv run --no-project python src/cappm_agents/svg2pdf.py figures/M1_方法主图.svg figures/M2_实验流程附图.svg [--png 目录]
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def convert(svg: Path, png_dir: Path | None):
    src = svg.read_text(encoding="utf-8")
    w, h = (float(v) for v in re.search(r'<svg[^>]*\swidth="([\d.]+)"[^>]*\sheight="([\d.]+)"', src).groups())
    html = (f"<!doctype html><html><head><meta charset='utf-8'><style>@page{{size:{w}px {h}px;margin:0}}"
            f"html,body{{margin:0;padding:0}}svg{{display:block}}</style></head><body>{src}</body></html>")
    with tempfile.TemporaryDirectory() as td:
        page = Path(td) / "page.html"
        page.write_text(html, encoding="utf-8")
        base = [CHROME, "--headless=new", "--disable-gpu", f"--user-data-dir={td}/profile", "--no-pdf-header-footer"]
        out = svg.with_suffix(".pdf")
        subprocess.run(base + [f"--print-to-pdf={out}", page.as_uri()], check=True, capture_output=True)
        print("written", out)
        if png_dir:
            png_dir.mkdir(parents=True, exist_ok=True)
            png = png_dir / (svg.stem + ".png")
            subprocess.run(base + ["--force-device-scale-factor=2", f"--window-size={int(w)},{int(h)}", "--hide-scrollbars",
                                   f"--screenshot={png}", page.as_uri()], check=True, capture_output=True)
            print("preview", png)


if __name__ == "__main__":
    args = sys.argv[1:]
    png_dir = None
    if "--png" in args:
        k = args.index("--png")
        png_dir = Path(args[k + 1])
        args = args[:k] + args[k + 2:]
    for a in args:
        convert(Path(a), png_dir)
