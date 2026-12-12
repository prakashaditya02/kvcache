"""Local, dependency-free dashboard for the original Rust simulator."""
import csv, io, json, os, re, shutil, subprocess, tempfile, threading, time, webbrowser
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
EXE = ROOT / 'target' / 'release' / ('sim.exe' if os.name == 'nt' else 'sim')
LOCK = threading.Lock()
WORKLOADS = {'all','system_prompt','chat','rag','random','prefix_storm'}
WORKLOAD_LIST = ['system_prompt','chat','rag','random','prefix_storm']
SWEEP_BLOCKS = [32,64,128,256]


def integer(data, key, low, high):
    v = data.get(key)
    if type(v) is not int or not low <= v <= high:
        raise ValueError(f'{key} must be an integer between {low} and {high}.')
    return v


def executable():
    if EXE.is_file():
        return str(EXE)
    cargo = shutil.which('cargo')
    if not cargo:
        raise RuntimeError('Rust/Cargo not found. Install Rust from https://rustup.rs, close and reopen the terminal, then retry.')
    with LOCK:
        if not EXE.is_file():
            p = subprocess.run([cargo, 'build', '--release', '--bin', 'sim'], cwd=ROOT, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=180)
            if p.returncode:
                raise RuntimeError('Rust build failed:\n' + p.stderr[-4000:])
    return str(EXE)


def parse_csv(output):
    rows = []
    for r in csv.DictReader(io.StringIO(output)):
        if not r.get('strategy'):
            continue
        rows.append({k: (v if k in ('strategy','workload') else float(v) if k in ('hit_rate','elapsed_ms') else int(v)) for k,v in r.items()})
    if not rows:
        raise RuntimeError('No CSV rows returned by simulator.')
    return rows


def parse_text(output, blocks, block_size):
    rows, details, vocab = [], [], []
    for word, ident in re.findall(r'^  (.+) -> (\d+)$', output, re.M):
        vocab.append({'word':word,'id':int(ident)})
    for part in re.split(r'^Strategy: ', output, flags=re.M)[1:]:
        strategy = part.splitlines()[0].strip()
        reqs = []
        for i, total, hit, _ in re.findall(r'^\s*(\d+)\s+(\d+)\s+(\d+)\s+([\d.]+)%\s*$', part, re.M):
            total, hit = int(total), int(hit)
            reqs.append({'request':int(i),'tokens':total,'matched':hit,'new':total-hit})
        if not reqs:
            raise RuntimeError('No request details in simulator output.')
        m = re.search(r'evictions: (\d+)\s+peak blocks in use: (\d+)\s+cached blocks: (\d+)', part)
        if not m:
            raise RuntimeError('No cache summary in simulator output.')
        ev, peak, cached = map(int,m.groups())
        total = sum(r['tokens'] for r in reqs); hit = sum(r['matched'] for r in reqs)
        later_total = sum(r['tokens'] for r in reqs[1:]); later_hit = sum(r['matched'] for r in reqs[1:])
        rows.append(dict(workload='text_file',strategy=strategy,blocks=blocks,block_size=block_size,requests=len(reqs),prompt_tokens=total,cached_tokens=hit,prefill_tokens=total-hit,hit_rate=hit/total if total else 0,evictions=ev,peak_in_use=peak,cached_blocks=cached,final_free=blocks-cached,steady_rate=later_hit/later_total if later_total else None))
        details.extend(dict(r,strategy=strategy) for r in reqs)
    if not rows:
        raise RuntimeError('No text demo results returned by simulator.')
    return rows, details, vocab


def _sim(args, timeout=180):
    """Run the Rust simulator once; return (stdout, elapsed_ms)."""
    start = time.monotonic()
    p = subprocess.run([executable(), *args], cwd=ROOT, capture_output=True,
                       text=True, encoding='utf-8', errors='replace', timeout=timeout)
    ms = (time.monotonic() - start) * 1000
    if p.returncode:
        raise RuntimeError('Simulator failed. If memory is insufficient, increase capacity.\n' + p.stderr[-3500:])
    return p.stdout, ms


def _selected_workloads(data):
    """Workload multi-select: a list of benchmark names, or all of them."""
    wls = data.get('workloads')
    if isinstance(wls, list) and wls:
        if 'all' in wls:
            return WORKLOAD_LIST
        sel = [w for w in wls if w in WORKLOAD_LIST]
        if not sel:
            raise ValueError('Invalid workloads.')
        if len(sel) == len(WORKLOAD_LIST):
            return WORKLOAD_LIST
        return sel
    workload = data.get('workload', 'all')
    if workload not in WORKLOADS:
        raise ValueError('Invalid workload.')
    return WORKLOAD_LIST if workload == 'all' else [workload]


def _validate_prompts(s):
    if not isinstance(s, str) or not s.strip():
        raise ValueError('Enter custom token IDs like 1,2,3|4,5,6.')
    if len(s) > 100000:
        raise ValueError('Custom prompts too long (maximum 100,000 characters).')
    if re.search(r'[^0-9,\s|]', s):
        raise ValueError('Custom prompts may only contain digits, commas and | separators.')
    seqs = [x.strip() for x in s.split('|') if x.strip()]
    if not seqs or len(seqs) > 500:
        raise ValueError('Provide 1\u2013500 prompt sequences separated by |.')
    total = 0
    for x in seqs:
        toks = [t for t in x.split(',') if t.strip()]
        if not toks:
            raise ValueError('Empty sequence in custom prompts.')
        if len(toks) > 4096:
            raise ValueError('Each custom prompt must be at most 4096 tokens.')
        total += len(toks)
    if total > 100000:
        raise ValueError('Custom prompts exceed 100,000 tokens in total.')
    return s.strip()


def parse_prompts(output, blocks, bs, ms):
    found = {}
    for m in re.finditer(r'^workload=(\S+) strategy=(\S+) blocks=(\d+) block_size=(\d+) request=(\d+) prompt_tokens=(\d+) matched=(\d+) hit%=[\d.]+% evictions=(\d+)\s*$', output, re.M):
        st, req, total, hit, ev = m.group(2), int(m.group(5)), int(m.group(6)), int(m.group(7)), int(m.group(8))
        found.setdefault(st, []).append((req, total, hit, ev))
    if not found:
        raise RuntimeError('No custom-prompt results in simulator output.')
    rows, details = [], []
    for st, reqs in found.items():
        reqs.sort()
        total = sum(t for _, t, _, _ in reqs)
        hit = sum(h for _, _, h, _ in reqs)
        later_total = sum(t for _, t, _, _ in reqs[1:])
        later_hit = sum(h for _, _, h, _ in reqs[1:])
        rows.append(dict(workload='custom', strategy=st, blocks=blocks, block_size=bs,
                         requests=len(reqs), prompt_tokens=total, cached_tokens=hit,
                         prefill_tokens=total - hit, hit_rate=hit / total if total else 0,
                         evictions=reqs[-1][3], peak_in_use=None, cached_blocks=None,
                         final_free=None, elapsed_ms=ms,
                         steady_rate=later_hit / later_total if later_total else None))
        for req, t, h, _ in reqs:
            details.append({'request': req, 'tokens': t, 'matched': h, 'new': t - h, 'strategy': st})
    return rows, details


def execute(data, blocks):
    """Run one configuration at a given block capacity."""
    bs = integer(data, 'block_size', 1, 256)
    if blocks * bs > 65536:
        raise ValueError('Choose a cache capacity of at most 65,536 token slots.')
    strategy = data.get('strategy')
    mode = data.get('mode')
    if strategy not in ('hash', 'radix', 'hybrid', 'cost', 'both', 'all'):
        raise ValueError('Invalid strategy.')
    if mode not in ('text', 'workload', 'prompts'):
        raise ValueError('Invalid mode.')
    args = ['--strategy', strategy, '--blocks', str(blocks), '--block-size', str(bs)]
    if data.get('verify') is False:
        args.append('--no-verify')
    with tempfile.TemporaryDirectory(prefix='kv_dashboard_') as temp:
        if mode == 'text':
            repeat = integer(data, 'repeat', 1, 100)
            suffix = integer(data, 'suffix', 0, 64)
            text = data.get('text', '')
            if not isinstance(text, str) or not any(c.isalnum() for c in text):
                raise ValueError('Enter a paragraph containing words or numbers.')
            if len(text) > 30000:
                raise ValueError('Text is too long (maximum 30,000 characters).')
            # Same word splitting rule as Rust, for an early capacity check.
            words = [w for w in text.split() if any(c.isalnum() for c in w)]
            if len(words) + suffix > blocks * bs:
                raise ValueError('One request exceeds cache capacity. Increase blocks or shorten the text.')
            path = Path(temp) / 'input.txt'
            path.write_text(text, encoding='utf-8')
            args += ['--text-file', str(path), '--repeat', str(repeat),
                     '--suffix-words', str(suffix), '--show-tokens']
            out, ms = _sim(args)
            rows, details, vocab = parse_text(out, blocks, bs)
            for r in rows:
                r['elapsed_ms'] = ms
        elif mode == 'prompts':
            prompts = _validate_prompts(data.get('prompts', ''))
            args += ['--prompts', prompts]
            out, ms = _sim(args)
            rows, details = parse_prompts(out, blocks, bs, ms)
            vocab = []
        else:
            sel = _selected_workloads(data)
            args += ['--workload', 'all', '--seed', str(integer(data, 'seed', 0, 2147483647)), '--csv']
            out, ms = _sim(args)
            rows = [r for r in parse_csv(out) if r['workload'] in sel]
            if not rows:
                raise RuntimeError('No CSV rows returned by simulator.')
            details, vocab = [], []
    return dict(rows=rows, details=details, vocab=vocab, raw=out,
                command='sim ' + ' '.join('input.txt' if a.endswith('input.txt') else (a[:60] + '\u2026' if len(a) > 64 else a) for a in args),
                verified=data.get('verify') is not False)


def run(data):
    blocks = integer(data, 'blocks', 1, 1024)
    return execute(data, blocks)


def sweep(data):
    """Re-run the same config at 32/64/128/256 blocks plus the current value."""
    blocks = integer(data, 'blocks', 1, 1024)
    targets = sorted(set(SWEEP_BLOCKS + [blocks]))
    sweep_rows, base = [], None
    for b in targets:
        r = execute(data, b)
        sweep_rows.append({'blocks': b, 'rows': r['rows']})
        if b == blocks:
            base = r
    base['sweep'] = sweep_rows
    return base


class Handler(BaseHTTPRequestHandler):
    def send_data(self, data, kind, status=200):
        self.send_response(status); self.send_header('Content-Type',kind); self.send_header('Content-Length',str(len(data))); self.send_header('Cache-Control','no-store'); self.end_headers(); self.wfile.write(data)
    def do_GET(self):
        if self.path=='/': self.send_data((HERE/'index.html').read_bytes(),'text/html; charset=utf-8')
        elif self.path=='/example': self.send_data((ROOT/'examples'/'large_context.txt').read_bytes(),'text/plain; charset=utf-8')
        else: self.send_error(404)
    def do_POST(self):
        if self.path not in ('/run', '/sweep'):
            self.send_error(404)
            return
        try:
            size = int(self.headers.get('Content-Length', '0'))
            if not 0 < size <= 500000:
                raise ValueError('Invalid request size.')
            data = json.loads(self.rfile.read(size))
            result = run(data) if self.path == '/run' else sweep(data)
            self.send_data(json.dumps(result).encode(), 'application/json')
        except (ValueError, RuntimeError, OSError, subprocess.TimeoutExpired, TypeError, KeyError) as e:
            self.send_data(json.dumps({'error': str(e)}).encode(), 'application/json', 400)

if __name__=='__main__':
    server=ThreadingHTTPServer(('127.0.0.1',8765),Handler)
    print('KV Cache Lab: http://127.0.0.1:8765  (Ctrl+C to stop)',flush=True)
    if '--no-browser' not in __import__('sys').argv: webbrowser.open('http://127.0.0.1:8765')
    try: server.serve_forever()
    except KeyboardInterrupt: server.server_close()
