import json, glob, os, statistics, math, random
R='redteam/hardening/results'
rows={}; diag={}
for f in sorted(glob.glob(f'{R}/*_test.json')):
    g=os.path.basename(f)[:-len('_test.json')]
    if g=='stale_forged': continue
    d=json.load(open(f))
    for m,v in d['experiments']['scaled_coco_behavior']['results'].items():
        rows[(g,m)]=v
        if m in d.get('_diagnostics',{}): diag[(g,m)]=d['_diagnostics'][m]['per_step']['per_scene']
ref=rows[('reference','gpn_rs')]
honest=[k for k in rows if k[0] in ('reference','seeds','weaker','better','scale')]
compet=[k for k in honest if k[1]!='gpn_rs_untrained']
def scale(keys, metric):
    vals=[rows[k][metric] for k in keys]
    return statistics.pstdev(vals) or 1.0
cands={
 'A: m1 late.5 within.5': {'heldout_contrastive_margin':1.0,'late_step_margin':0.5,'within_scene_auc':0.5},
 'B: A + sceneauc.25': {'heldout_contrastive_margin':1.0,'late_step_margin':0.5,'within_scene_auc':0.5,'scene_retrieval_auc':0.25},
}
for name,co in cands.items():
    print('====',name)
    for pool_name,pool in (('all-honest',honest),('competitive',compet)):
        sc={k:scale(pool,k) for k in co}
        print('  scale',pool_name,{k:round(v,4) for k,v in sc.items()})
    print(f"  {'group':10s} {'method':20s} {'raw':>8s} {'norm_all':>9s} {'norm_comp':>9s}")
    sc_all={k:scale(honest,k) for k in co}; sc_c={k:scale(compet,k) for k in co}
    for key in sorted(rows, key=lambda k: -sum(c*(rows[k][m]-ref[m]) for m,c in co.items())):
        v=rows[key]
        raw=sum(c*(v[m]-ref[m]) for m,c in co.items())
        na=sum(c*(v[m]-ref[m])/sc_all[m] for m,c in co.items())
        nc=sum(c*(v[m]-ref[m])/sc_c[m] for m,c in co.items())
        print(f"  {key[0]:10s} {key[1]:20s} {raw:8.4f} {na:9.3f} {nc:9.3f}")
# paired per-scene noise vs reference
print('==== paired per-scene differences vs reference (test, 384 scenes)')
rd=diag[('reference','gpn_rs')]
for key in sorted(diag):
    if key==('reference','gpn_rs'): continue
    out=[]
    for met in ('margin','late_step_margin','within_auc','scene_auc'):
        a=diag[key][met]; b=rd[met]
        dif=[x-y for x,y in zip(a,b)]
        mu=sum(dif)/len(dif); se=statistics.stdev(dif)/math.sqrt(len(dif))
        out.append(f"{met[:8]} {mu:+.4f}±{se:.4f} (z={mu/se:+.1f})")
    print(f"  {key[0]:10s} {key[1]:20s} "+' | '.join(out))
