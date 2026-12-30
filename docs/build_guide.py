"""Builds GUIDE.html (one file, works offline) from guide_src.html, guide_anim.js (the moving pictures), model.json, img/, stop_codes.json and red_lines.json.
`--check` also compares every command in the guide and in the README with the `--help` of the real script, the stop codes with SPEC.md, and the red lines with the texts in the code.
Run: python docs/build_guide.py --check"""
import base64, datetime, html, json, re, subprocess, sys
from pathlib import Path
D = Path(__file__).resolve().parent; ROOT = D.parent; REPO = 'https://github.com/Badri1401/vive-tracker-umi-benchmarking.git'
TAKES = [('still_poses', '20 still poses, 2 s each, new places', 'accuracy'), ('slow', '1 minute slow movement', 'difference against speed'), ('medium', '1 minute normal hand speed', 'same'),
         ('fast', '1 minute fast; once with 1 ms and once with 10 ms exposure', 'blur'), ('hidden', 'cube partly hidden, only one marker, edge of the picture, 0.3 to 0.8 m', 'where the cube fails'),
         ('task_1 to task_3', 'three real tasks, 2 minutes each', 'what to expect in real use'), ('task_1_free to task_3_free', 'the same tasks with the tracker taken off; half of the repeats before the others', 'do the extra 110 g change how people move?')]

def build():
    s = (D / 'guide_src.html').read_text()
    s = re.sub(r'\{\{img:([\w.-]+)\}\}', lambda m: f"data:image/{'png' if m[1].endswith('png') else 'jpeg'};base64," + base64.b64encode((D / 'img' / m[1]).read_bytes()).decode(), s)
    s = s.replace('{{TAKES}}', '<div class="t"><table><tr><th>Take</th><th>Work part</th><th>Why</th></tr>' + ''.join(f'<tr><td><code>{a}</code></td><td>{b}</td><td>{c}</td></tr>' for a, b, c in TAKES) + '</table></div>')
    s = s.replace('{{MODEL}}', (D / 'model.json').read_text().strip()).replace('{{ANIM}}', (D / 'guide_anim.js').read_text().strip())
    codes = json.loads((D / 'stop_codes.json').read_text())
    s = s.replace('{{STOPS}}', '<table><tr><th>Word</th><th>What it means</th><th>What to do</th></tr>' + ''.join(f'<tr id="stop-{k}"><td><code>{k}</code></td><td>{html.escape(a)}</td><td>{html.escape(b)}</td></tr>' for k, (a, b) in sorted(codes.items())) + '</table>')
    keep = lambda t: re.sub(r'(--\w+(?: \d)?|\w+\.py)', r'<code>\1</code>', html.escape(t))      # options and scripts as code, never split over two lines
    s = s.replace('{{REDS}}', '<table><tr><th>Red line</th><th>What it means</th><th>What to do</th></tr>' + ''.join(f'<tr><td>{html.escape(a)}</td><td>{html.escape(b)}</td><td>{keep(c)}</td></tr>' for _, a, b, c in json.loads((D / 'red_lines.json').read_text())) + '</table>')
    s = s.replace('{{DATE}}', datetime.date.today().strftime('%-d %B %Y')).replace('{{REPO}}', REPO)
    assert '{{' not in s, re.findall(r'\{\{.*?\}\}', s)
    (ROOT / 'GUIDE.html').write_text(s); print('GUIDE.html', len(s) // 1024, 'KB'); return s

def commands(text):
    for block in re.findall(r'<pre><code>(.*?)</code></pre>|```(?:bash|sh)?\n(.*?)```', text, re.S):
        for line in html.unescape(''.join(block)).replace('\\\n', ' ').split('\n'):
            m = re.match(r'\s*(?:\S*python3?)\s+([\w/]+\.py)\s*(.*)', line)
            if m: yield m[1], re.findall(r'(?<!\S)(--[\w-]+)', m[2]), line.strip()

def check():
    bad = []; helps = {}
    for name in ('GUIDE.html', 'README.md'):
        if not (ROOT / name).exists(): bad.append(f'{name} missing'); continue
        for script, flags, line in commands((ROOT / name).read_text()):
            if script not in helps:
                p = ROOT / script; r = subprocess.run([sys.executable, str(p), '--help'], capture_output=True, text=True) if p.exists() else None
                helps[script] = r.stdout if r and r.returncode == 0 else None
            if helps[script] is None: bad.append(f'{name}: {script} is missing or --help fails'); continue
            bad += [f'{name}: {script} has no {f}: {line}' for f in flags if not re.search(re.escape(f) + r'(?![\w-])', helps[script])]
    spec = ''.join(p.read_text() for p in [ROOT / 'SPEC.md'] if p.exists()); codes = set(json.loads((D / 'stop_codes.json').read_text()))
    code = '\n'.join(p.read_text() for p in [*ROOT.glob('*.py'), *(ROOT / 'vb').glob('*.py')]); raised = set(re.findall(r"""[Ss]top\(\s*['"]([a-z0-9_]+)['"]""", code))
    bad += [f'stop code {c} is raised but not explained' for c in sorted(raised - codes)] + [f'stop code {c} is explained but not in SPEC.md' for c in sorted(codes) if spec and c not in spec] + [f'stop code {c} is explained but never raised' for c in sorted(codes - raised)]
    # red lines: every text the scripts can print in red must be explained, and every explanation must still have its text
    keys = [r[0] for r in json.loads((D / 'red_lines.json').read_text())]; joined = re.sub(r'"\s*\n\s*f?"', '', code)
    texts = re.findall(r'(?:red\.append|warnings\.append|[^_\w]red)\(\s*f?"((?:[^"\\]|\\.)*)"', joined) + re.findall(r'(?:red \+?= |red = )\[f?"((?:[^"\\]|\\.)*)"', joined)
    bad += [f'red line is not explained: {t}' for t in texts if not any(k in t for k in keys) and t != 'calibration: {line}'] + [f'red line is explained but not in the code: {k}' for k in keys if k not in joined]
    print('\n'.join(sorted(set(bad))) or f'every command, stop code and red line ({len(set(texts))} texts) agrees with the code'); return not bad

if __name__ == '__main__':
    build(); sys.exit(0 if '--check' not in sys.argv or check() else 1)
