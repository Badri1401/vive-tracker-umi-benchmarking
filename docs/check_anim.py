"""Checks the moving pictures of GUIDE.html in a real browser (Chrome, without a window).

Draws every step of every scene, stops on any script error, and reads the drawn cube markers back with
the ArUco detector: right number on the right step, marked edge where the words say. With --sheets it
also writes contact sheets to look at.
  python docs/check_anim.py --sheets /tmp/sheets
"""
import argparse
import base64
import html
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vb import limits  # noqa: E402
PROBE = """
<script>
const flat = v => { const c = document.createElement('canvas'), x = c.getContext('2d'); c.width = v.width; c.height = v.height; x.fillStyle = '#f6f7f6'; x.fillRect(0, 0, c.width, c.height); x.drawImage(v, 0, 0); return c.toDataURL('image/jpeg', .85).split(',')[1]; };
const errors = window.__errors, out = {errors, pictures: [], scenes: window.GUIDE_ANIM ? GUIDE_ANIM.players.length : 0};
try { for (const p of GUIDE_ANIM.players) { p.on = false; const tabs = p.def.tabs || [''];
  tabs.forEach((name, k) => { p.tab = k; p.build(); let t0 = 0; p.steps.forEach(([s, words], i) => { for (const u of FRACTIONS) { p.t = t0 + u * s; p.paint();
    out.pictures.push({scene: p.el.dataset.stage, tab: k, step: i, u, words, note: '', jpg: flat(p.cv)}); } t0 += s; }); }); }
  out.facts = {pairs: GUIDE_ANIM.layoutPairs(), poses: GUIDE_ANIM.posesTwo(), board: GUIDE_ANIM.boardFull(), home: GUIDE_ANIM.homeSeen(), ruler: GUIDE_ANIM.ruler()}; }
catch (e) { errors.push(String(e.stack || e)); }
document.body.innerHTML = ''; const r = document.createElement('pre'); r.id = 'result'; r.textContent = JSON.stringify(out); document.body.append(r);
</script>"""


def run(fractions: list) -> dict:
    return in_chrome(PROBE.replace("FRACTIONS", str(fractions)))


def in_chrome(script: str) -> dict:
    """GUIDE.html with a script at its end, in Chrome without a window -> what the script wrote."""
    chrome = next((c for c in ("google-chrome", "chromium", "chromium-browser") if shutil.which(c)), None)
    if chrome is None:
        sys.exit("Chrome or Chromium is needed for this check.")
    page = (ROOT / "GUIDE.html").read_text()
    head = "<script>window.__errors=[];addEventListener('error',e=>__errors.push(e.message+' line '+e.lineno))</script>"
    page = page.replace("<head>", "<head>" + head, 1).replace("</body>", script + "</body>")
    with tempfile.TemporaryDirectory() as t:
        file = Path(t) / "guide.html"
        file.write_text(page)
        dom = subprocess.run([chrome, "--headless=new", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
                              "--window-size=1280,900", f"--user-data-dir={t}/profile", "--dump-dom", file.as_uri()],
                             capture_output=True, text=True, timeout=300).stdout
    found = re.search(r'<pre id="result">(.*?)</pre>', dom, re.S)
    if not found:
        sys.exit("the page did not finish: no result in it")
    return json.loads(html.unescape(found[1]))


GIF = """
<script>
const out = {errors: window.__errors, frames: []}, p = GUIDE_ANIM.players.find(q => q.el.dataset.stage === 'SCENE');
p.on = false; p.el.style.width = '620px'; p.build(); const c = document.createElement('canvas'), x = c.getContext('2d'); c.width = 600; c.height = 390;
for (let t = 0; t < p.total; t += 1 / RATE) { p.t = t; p.paint(); x.fillStyle = '#ffffff'; x.fillRect(0, 0, 600, 390); x.drawImage(p.cv, 0, 0, 600, 600 * p.cv.height / p.cv.width);
  x.fillStyle = '#17201f'; x.font = '15px Ubuntu,Arial,sans-serif'; let line = '', y = 600 * p.cv.height / p.cv.width + 21;
  for (const w of p.say.textContent.split(' ')) { if (x.measureText(line + w).width > 580) { x.fillText(line, 10, y); line = ''; y += 19; } line += w + ' '; } x.fillText(line, 10, y);
  out.frames.push(c.toDataURL('image/png').split(',')[1]); }
document.body.innerHTML = ''; const r = document.createElement('pre'); r.id = 'result'; r.textContent = JSON.stringify(out); document.body.append(r);
</script>"""


def gifs(folder: Path, rate: int = 6) -> None:
    """Moving pictures for README.md: GitHub shows a GIF, but does not run the guide."""
    for scene in ("idea", "bracket", "take", "poses"):
        frames = in_chrome(GIF.replace("SCENE", scene).replace("RATE", str(rate)))["frames"]
        with tempfile.TemporaryDirectory() as t:
            for k, f in enumerate(frames):
                (Path(t) / f"{k:04d}.png").write_bytes(base64.b64decode(f))
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", str(rate), "-i", f"{t}/%04d.png", "-vf",
                            "split[a][b];[a]palettegen=max_colors=64:stats_mode=diff[p];[b][p]paletteuse=dither=none:"
                            "diff_mode=rectangle", str(folder / f"{scene}.gif")], check=True)
        print(f"{folder / scene}.gif: {len(frames)} pictures, {(folder / f'{scene}.gif').stat().st_size / 1000:.0f} kB")


def picture(p: dict) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(base64.b64decode(p["jpg"]), np.uint8), cv2.IMREAD_COLOR)


def check_markers(pictures: list) -> list:
    """Scene `stickers`, end of each step: the announced marker is seen, its top edge up in the picture."""
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    bad = []
    for p in [p for p in pictures if p["scene"] == "stickers" and p["u"] > .9]:
        want = int(re.search(r"marker (\d+)", p["words"])[1])
        corners, ids, _ = detector.detectMarkers(cv2.cvtColor(picture(p), cv2.COLOR_BGR2GRAY))
        seen = {} if ids is None else {int(i): c[0] for i, c in zip(ids.ravel(), corners)}
        if want not in seen:
            bad.append(f"stickers, tab {p['tab']}, step {p['step'] + 1}: marker {want} not read, found {sorted(seen)}")
            continue
        up = seen[want][:2].mean(0) - seen[want][2:].mean(0)         # bottom edge -> top edge, in the picture
        print(f"  tab {p['tab']} step {p['step'] + 1}: marker {want} read, others {sorted(set(seen) - {want})}, "
              f"top edge points to ({up[0]:+.0f}, {-up[1]:+.0f}) right/up")
        if -up[1] < abs(up[0]):
            bad.append(f"stickers, step {p['step'] + 1}: the top edge of {want} is not up in the picture")
    return bad


def check_facts(f: dict) -> list:
    """The movements do what their words say."""
    if not f:
        return ["no facts: the page stopped early"]
    print(f"  layout shows the pairs {f['pairs']}\n  poses: {f['poses'][0]}, fewest markers {f['poses'][1]}, cube "
          f"{f['poses'][2]:.0f} to {f['poses'][3]:.0f} mm from the camera\n  board: {f['board'][0]} of 12 fields full at "
          f"the end, {f['board'][1]} after the corners\n  markers in view at home: {f['home']}\n  ruler to the viewing direction: across "
          f"{f['ruler'][0]:.0f} deg, away {f['ruler'][1]:.0f} deg")
    pairs = {"20-21", "21-22", "20-22", "22-26", "21-26", "21-29", "20-29", "26-29"}      # neighbouring sides, right cube
    return ([f"layout never shows {sorted(pairs - set(f['pairs']))}"] if pairs - set(f["pairs"]) else []) + \
        (["poses: not 30 poses with two markers"] if f["poses"][0] != 30 or f["poses"][1] < 2 else []) + \
        (["board: not all 12 fields full"] if f["board"][0] < 12 else []) + \
        (["home: fewer than two markers in view"] if len(f["home"]) < 2 else []) + \
        (["ruler: check_still.py would refuse this direction"] if f["ruler"][0] < limits.RULER_ACROSS_MIN_DEG
         or f["ruler"][1] > limits.RULER_AWAY_MAX_DEG else [])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheets", type=Path, help="folder for contact sheets")
    ap.add_argument("--gifs", action="store_true", help="make the moving pictures of README.md again, in docs/img")
    a = ap.parse_args()
    if a.gifs:
        gifs(ROOT / "docs" / "img")
        return 0
    result = run([0.5, 0.97] if a.sheets else [0.97])
    pictures, bad = result["pictures"], list(result["errors"])
    places = len(re.findall(r'class="anim" data-stage', (ROOT / "docs" / "guide_src.html").read_text()))
    if result["scenes"] != places:
        bad.append(f"{result['scenes']} of {places} scenes started")
    for p in pictures:
        if picture(p).std() < 5:
            bad.append(f"{p['scene']}, tab {p['tab']}, step {p['step'] + 1}: empty picture")
    print(f"{result['scenes']} scenes, {len(pictures)} pictures drawn")
    bad += check_markers(pictures)
    if a.sheets:
        a.sheets.mkdir(parents=True, exist_ok=True)
        for scene in dict.fromkeys(p["scene"] for p in pictures):
            tiles = [cv2.resize(picture(p), (640, 360), interpolation=cv2.INTER_AREA) for p in pictures if p["scene"] == scene]
            tiles += [np.full_like(tiles[0], 255)] * (-len(tiles) % 3)
            cv2.imwrite(str(a.sheets / f"{scene}.png"), np.vstack([np.hstack(tiles[k:k + 3]) for k in range(0, len(tiles), 3)]))
    bad += check_facts(result.get("facts") or {})
    print("\n".join(bad) if bad else "all scenes draw, all markers read back as the words say")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
