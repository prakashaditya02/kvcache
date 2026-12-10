"""Local, dependency-free dashboard for the original Rust simulator."""
import csv, io, json, os, re, shutil, subprocess, tempfile, threading, webbrowser
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
EXE = ROOT / 'target' / 'release' / ('sim.exe' if os.name == 'nt' else 'sim')
LOCK = threading.Lock()
WORKLOADS = {'all','system_prompt','chat','rag','random','prefix_storm'}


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


def run(data):
    blocks=integer(data,'blocks',1,1024); bs=integer(data,'block_size',1,256)
    if blocks*bs > 65536: raise ValueError('Choose a cache capacity of at most 65,536 token slots.')
    strategy=data.get('strategy'); mode=data.get('mode'); workload=data.get('workload')
    if strategy not in ('hash','radix','both'): raise ValueError('Invalid strategy.')
    if mode not in ('text','workload'): raise ValueError('Invalid mode.')
    args=['--strategy',strategy,'--blocks',str(blocks),'--block-size',str(bs)]
    if data.get('verify') is False: args.append('--no-verify')
    with tempfile.TemporaryDirectory(prefix='kv_dashboard_') as temp:
        if mode=='text':
            repeat=integer(data,'repeat',1,100); suffix=integer(data,'suffix',0,64)
            text=data.get('text','')
            if not isinstance(text,str) or not any(c.isalnum() for c in text): raise ValueError('Enter a paragraph containing words or numbers.')
            if len(text)>30000: raise ValueError('Text is too long (maximum 30,000 characters).')
            # Same word splitting rule as Rust, for an early capacity check.
            words=[w for w in text.split() if any(c.isalnum() for c in w)]
            if len(words)+suffix > blocks*bs: raise ValueError('One request exceeds cache capacity. Increase blocks or shorten the text.')
            path=Path(temp)/'input.txt'; path.write_text(text,encoding='utf-8')
            args+=['--text-file',str(path),'--repeat',str(repeat),'--suffix-words',str(suffix),'--show-tokens']
        else:
            if workload not in WORKLOADS: raise ValueError('Invalid workload.')
            args+=['--workload',workload,'--seed',str(integer(data,'seed',0,2147483647)),'--csv']
        p=subprocess.run([executable(),*args],cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=120)
    if p.returncode: raise RuntimeError('Simulator failed. If memory is insufficient, increase capacity.\n'+p.stderr[-3500:])
    if mode=='text': rows, details, vocab=parse_text(p.stdout,blocks,bs)
    else: rows, details, vocab=parse_csv(p.stdout),[],[]
    return dict(rows=rows,details=details,vocab=vocab,raw=p.stdout,command='sim '+' '.join('input.txt' if a.endswith('input.txt') else a for a in args),verified=data.get('verify') is not False)


class Handler(BaseHTTPRequestHandler):
    def send_data(self, data, kind, status=200):
        self.send_response(status); self.send_header('Content-Type',kind); self.send_header('Content-Length',str(len(data))); self.send_header('Cache-Control','no-store'); self.end_headers(); self.wfile.write(data)
    def do_GET(self):
        if self.path=='/': self.send_data((HERE/'index.html').read_bytes(),'text/html; charset=utf-8')
        elif self.path=='/example': self.send_data((ROOT/'examples'/'large_context.txt').read_bytes(),'text/plain; charset=utf-8')
        else: self.send_error(404)
    def do_POST(self):
        if self.path!='/run': self.send_error(404); return
        try:
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<=150000: raise ValueError('Invalid request size.')
            data=json.loads(self.rfile.read(size)); result=run(data)
            self.send_data(json.dumps(result).encode(),'application/json')
        except (ValueError, RuntimeError, OSError, subprocess.TimeoutExpired, TypeError, KeyError) as e:
            self.send_data(json.dumps({'error':str(e)}).encode(),'application/json',400)

if __name__=='__main__':
    server=ThreadingHTTPServer(('127.0.0.1',8765),Handler)
    print('KV Cache Lab: http://127.0.0.1:8765  (Ctrl+C to stop)',flush=True)
    if '--no-browser' not in __import__('sys').argv: webbrowser.open('http://127.0.0.1:8765')
    try: server.serve_forever()
    except KeyboardInterrupt: server.server_close()
