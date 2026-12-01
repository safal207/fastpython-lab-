"""Frozen synthetic cost sweep; no automatic route choice or timing gate."""
import argparse, gc, json, math, os, platform, random, statistics, subprocess, sys, time, tracemalloc
from pathlib import Path
from alexpy.causal_engine import Graph, Node
from alexpy.dynamic_causal import DynamicCausalEngine, ROUTES
from alexpy.causal_economics import RevisionCausalEngine
from test_dynamic_causal import oracle, validate
from test_causal_economics import verify

SEEDS=(73031,73032,73033)
STEPS=120
LIMIT=8
THRESHOLD=4096
CASES=(('stable16',16,'stable'),('stable512',512,'stable'),('stable4096',4096,'stable'),('stable32768',32768,'stable'),('stable65536',65536,'stable'),('stale32768',32768,'stale'),('layered32768',32768,'layered'),('dense4096',4096,'dense'),('cold32768',32768,'cold'))
NAMES=ROUTES+('stamp_all','stamp_bounded')

def fixture(bits,kind,seed):
    rng=random.Random(seed);width=12;inputs=width*2;nodes=[];tails=[]
    initial=[(1<<(bits-1))|rng.getrandbits(bits-1) for _ in range(width)]+[1]*width
    for i in range(width):
        parent=i
        if kind=='layered':
            nodes.append(Node('sum',(i,width+i)));parent=inputs+len(nodes)-1
        nodes.append(Node('square',(parent,)));sq=inputs+len(nodes)-1
        nodes.append(Node('sum',(sq,width+i)));tails.append(inputs+len(nodes)-1)
    graph=Graph(inputs,tuple(nodes),(tails[0],));ops=[]
    for i in range(STEPS):
        lane=(i//2)%(4 if kind in ('stable','layered') else width)
        patch={width+lane:rng.randrange(-20,21)}
        if kind=='stale':
            j=(lane+3)%width;patch[j]=(1<<(bits-1))|rng.getrandbits(bits-1)
        elif kind=='dense':
            patch.update({j:(1<<(bits-1))|rng.getrandbits(bits-1) for j in range(width)})
        elif kind=='cold':
            patch[lane]=(1<<(bits-1))|rng.getrandbits(bits-1)
        outputs=tuple(tails[(lane+j)%width] for j in range(9 if kind=='dense' else 1))
        ops.append((patch,outputs))
    return graph,initial,ops

def make(name,g,v):
    if name in ROUTES:return DynamicCausalEngine(g,v,name)
    return RevisionCausalEngine(g,v,dormant_limit=LIMIT if name=='stamp_bounded' else None,square_bits=THRESHOLD)

def step(e,op):
    p,o=op;a=e.apply(p);b=e.select(o);return a,b,e.read()

def stats(a):
    s=sorted(a);return dict(median_ns=statistics.median(s),p95_ns=s[math.ceil(.95*len(s))-1],p99_ns=s[math.ceil(.99*len(s))-1])

def worker(seed):
    cases={}
    for name,bits,kind in CASES:
        g,v,ops=fixture(bits,kind,seed);current=v.copy();expected=[];eng={m:make(m,g,v) for m in NAMES};counts={m:dict(evaluated=0,squares=0,reused=0,invalidated=0) for m in NAMES}
        for p,o in ops:
            for i,x in p.items():current[i]=x
            full=oracle(g,current);expected.append(tuple(full[i] for i in o))
            for m,e in eng.items():
                a,b,value=step(e,(p,o))
                if value!=expected[-1]:raise AssertionError((name,m,'oracle'))
                closure=set(o)
                for j in reversed(range(g.inputs,len(full))):
                    if j in closure:closure.update(g.nodes[j-g.inputs].parents)
                live=set(range(g.inputs,len(full))) if m=='eager' else closure-set(range(g.inputs))
                assert e.live==live and all(e._values[j]==full[j] for j in live)
                if m in ('causal','lazy_dirty'):
                    assert all(e._signatures[j]==tuple(full[p] for p in g.nodes[j-g.inputs].parents) for j in live)
                if m.startswith('stamp'):
                    assert all(e._seen[j]==max(e._revisions[p] for p in g.nodes[j-g.inputs].parents) for j in live)
                    assert m!='stamp_bounded' or e.dormant_nodes<=LIMIT
                for t in (a,b):
                    counts[m]['evaluated']+=len(t.evaluated);counts[m]['reused']+=len(t.reused);counts[m]['invalidated']+=t.invalidated
                    counts[m]['squares']+=sum(g.nodes[i-g.inputs].op=='square' for i in t.evaluated)
        for m in NAMES:
            e=make(m,g,v)
            for op in ops[:8]:step(e,op)
        builds={m:[] for m in NAMES}
        for i in range(6):
            for m in NAMES[i:]+NAMES[:i]:
                t=time.perf_counter_ns();e=make(m,g,v);e.read();builds[m].append(time.perf_counter_ns()-t)
        eng={m:make(m,g,v) for m in NAMES};samples={m:[] for m in NAMES};gc.collect()
        for i,op in enumerate(ops):
            off=i%len(NAMES)
            for m in NAMES[off:]+NAMES[:off]:
                t=time.perf_counter_ns();a,b,value=step(eng[m],op);samples[m].append(time.perf_counter_ns()-t)
                if value!=expected[i]:raise AssertionError('timed mismatch')
        rows={}
        for m in NAMES:
            gc.collect();tracemalloc.start()
            try:
                e=make(m,g,v)
                for i,op in enumerate(ops):
                    if step(e,op)[2]!=expected[i]:raise AssertionError('memory mismatch')
                peak=tracemalloc.get_traced_memory()[1]
            finally:tracemalloc.stop()
            rows[m]={**counts[m],**stats(samples[m]),'peak_traced_bytes':peak,'cached_nodes':e.cached_nodes,'build_median_ns':statistics.median(builds[m]),'build_plus_replay_ns':statistics.median(builds[m])+sum(samples[m]),'samples_ns':samples[m],'build_samples_ns':builds[m]}
        cases[name]={'bits':bits,'kind':kind,'nodes':len(g.nodes),'steps':len(ops),'routes':rows}
    return {'pid':os.getpid(),'seed':seed,'cases':cases}

def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int);p.add_argument('--output');a=p.parse_args()
    if a.worker is not None:print(json.dumps(worker(a.worker)));return
    runs=[json.loads(subprocess.run([sys.executable,__file__,'--worker',str(s)],capture_output=True,text=True,check=True,timeout=240).stdout) for s in SEEDS]
    try:cpu=next(line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name'))
    except (OSError,StopIteration):cpu=platform.processor()
    report={'schema':'causal003/1','environment':{'system':platform.platform(),'python':platform.python_version(),'processor':cpu},'protocol':{'timing':'apply + select + read + both traces, build separate; build_plus_replay is estimated from sampled build median + sum step timings, not continuous wall time','memory':'tracemalloc peak, shared graph and operations excluded, not RSS','synthetic':True,'dormant_limit':LIMIT,'square_threshold_bits':THRESHOLD,'default_promotion':False},'runs':runs}
    if a.output:Path(a.output).write_text(json.dumps(report,separators=(',',':')),encoding='utf-8')
    for name,_,_ in CASES:
        print(name,json.dumps({m:{'median_us':round(statistics.median(r['cases'][name]['routes'][m]['median_ns'] for r in runs)/1000,3),'p99_us':round(statistics.median(r['cases'][name]['routes'][m]['p99_ns'] for r in runs)/1000,3),'squares':sum(r['cases'][name]['routes'][m]['squares'] for r in runs),'peak_kib':round(statistics.median(r['cases'][name]['routes'][m]['peak_traced_bytes'] for r in runs)/1024,2),'build_replay_ms':round(statistics.median(r['cases'][name]['routes'][m]['build_plus_replay_ns'] for r in runs)/1e6,3)} for m in NAMES}))
if __name__=='__main__':main()
