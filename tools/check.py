"""Validate the public snapshot and every linked research artifact with Python 3."""
import csv, hashlib, json, re, zipfile
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import urlsplit,unquote
from collections import Counter

root=Path(__file__).resolve().parents[1]
docs=root/'docs'
def read(p):return p.read_text(encoding="utf-8")
class Links(HTMLParser):
    def __init__(self,path):
        super().__init__()
        self.ids=[];self.links=[];self.nheads=0;self.path=path
        self.feed(read(path))
        dupe=[key for key,v in Counter(self.ids).items() if v>1]
        assert not dupe,(path,dupe)
    def handle_starttag(self,tag,attrs):
        attrs=dict(attrs)
        if 'id' in attrs:self.ids.append(attrs['id'])
        if tag=='h1':self.nheads+=1
        for key in ['src','href']:
            if key in attrs:self.links.append(attrs[key])
pages={p:Links(p) for p in docs.glob('*.html')}
labs=sorted(int(p.stem.split('-')[1]) for p in docs.glob('phase-*.html'))
assert labs==list(range(1,1+len(labs))) and len(labs)>=9
assert len(pages)==5+2*len(labs)
assert all(docs/f'{name}.html' in pages for name in ('index','papers','roadmap','updates','downloads'))
n=0
for p,doc in pages.items():
    assert doc.nheads==1,(p,doc.nheads)
    assert not re.search(r'library-file:|visualize:|chatgpt\.com/space|/workspace/|WIDGETPLACEHOLDER|DOWNLOADPLACEHOLDER|CODEBLOCK\d+END',read(p)),p
    for target in doc.links:
        link=urlsplit(target)
        if link.scheme=='https' or target.startswith('data:image/png;base64,'):continue
        assert not link.scheme and not link.netloc and not link.path.startswith('/'),(p,target)
        f=(p.parent / unquote(link.path)).resolve() if link.path else p
        assert f.is_relative_to(docs) and f.is_file(),(p,target)
        if link.fragment:assert unquote(link.fragment) in pages[f].ids,(p,target)
        n+=1
print(len(pages),'pages and',n,'local links verified')
studies=json.loads(read(root/'research/studies.json'))
assert len(studies)==len(labs)
for i,study in enumerate(studies,1):
    page=docs/f'phase-{i}.html'
    anchors={'results','methods','discussion-and-limitations','references',
             'data-and-reproducibility','experiment'}
    assert anchors.issubset(pages[page].ids),page
    source=read(root/f'research/phase-{i}.md')
    assert not re.search(r'(?im)^- \[[ x]\]|first \d+ minutes|study sessions|research log',source)
    assert 'class="abstract"' in read(page) and 'class="summarychart' in read(page)
    assert f'notebook-{i}.html' in pages[page].links
    for f in (docs/f'files/phase-{i}').iterdir():
        assert f.relative_to(docs).as_posix() in pages[page].links
    assert len(study['bars'])>=2 and all(abs(v)<=study['scale'] for _,v in study['bars'])
print(len(studies),'research reports verified')
supplied={p for p in (docs/'files').rglob('*') if p.is_file()}
expected={}
for line in read(docs/'SHA256SUMS.txt').splitlines():
    digest,name=line.split('  ')
    expected[docs/name]=digest
assert set(expected)==supplied
for f,digest in expected.items():
    assert hashlib.sha256(f.read_bytes()).hexdigest()==digest,f
    if f.suffix=='.zip':
        with zipfile.ZipFile(f) as z:
            assert z.testzip() is None
            assert not any(n.startswith('/') or '..' in Path(n).parts for n in z.namelist())
    if f.suffix=='.ipynb':
        book=json.loads(read(f))
        assert not any(out.get('output_type')=='error' for c in book['cells'] for out in c.get('outputs',[])),f
    if f.suffix=='.csv':assert len(list(csv.reader(read(f).splitlines())))>1,f
sources=json.loads(read(root/'research/papers.json'))
assert len(sources)>=25 and len({d['url'] for d in sources})==len(sources)
assert all(d['url'] in pages[docs/'papers.html'].links for d in sources)
assert 'PHASE9DATA' not in read(docs/'phase-9.html')
for i in labs:
    assert docs/f'notebook-{i}.html' in pages
    assert 'experiment' in pages[docs/f'phase-{i}.html'].ids
    assert (root/'research'/f'experiment-{i}.html').is_file()
print(len(expected),'artifacts verified, including all notebook outputs and ZIP integrity checks')

# Compare every Phase 10 dashboard setting with the aggregate results. Recount
# the published case rows at the primary setting independently of the notebook.
folder=docs/'files/phase-10'
budget=folder/'Phase_10_Budget_Results.csv'
cases=folder/'Phase_10_Replay_Cases.csv'
with zipfile.ZipFile(folder/'Phase_10_Experiment.zip') as archive:
    for f in (budget,cases,root/'research/run_phase10.py'):
        assert archive.read(f.name)==f.read_bytes(),f
dashboard=json.loads(re.search(r'const table=(\{.*\});',read(docs/'phase-10.html'))[1])
rows=list(csv.DictReader(read(budget).splitlines()))
policies={'fixed','winner','joint'}
assert len(rows)==54
assert {(r['cap'],r['tol'],r['policy']) for r in rows}=={
    (cap,tol,p) for cap in ('8','16','32','64','96','128')
    for tol in ('0.1','0.01','0.0001') for p in policies}
for r in rows:
    a=dashboard[r['cap']][r['tol']][r['policy']]
    assert all(int(r[key])==value for key,value in a.items())
    assert a['joint_cert']+a['deferred']==a['n']==2040
    assert a['joint_cert']<=min(a['winner_cert'],a['strict'])
    assert all(int(r[key])==0 for key in ('false_joint','false_score','false_win'))
observed={key:Counter() for key in policies}
seen=set()
for r in csv.DictReader(read(cases).splitlines()):
    identity=tuple(r[k] for k in ('policy','split_seed','seed','a','b','heads'))
    assert identity not in seen and r['cap']=='64' and float(r['tol'])==0.0001
    seen.add(identity)
    win=float(r['slack'])>1e-9
    scores=float(r['radius'])+1e-9<=0.0001
    match=r['actual']==r['pred']
    strict=match and float(r['worst'])<=0.0001
    assert not win or match
    assert not scores or float(r['worst'])<=0.0001
    assert (r['joint_cert']=='True')==(win and scores)
    observed[r['policy']].update(dict(n=1,terms=int(r['used']),winner_cert=win,
        joint_cert=win and scores,strict=strict,deferred=not (win and scores)))
assert all(dict(v)==dashboard['64']['0.0001'][key] for key,v in observed.items())
print('Phase 10 verified across 54 settings and',len(seen),'primary case rows')

# Phase 11 checks. The group variable is determined by the edited model,
# independent of the order being tested. Recompute the primary rows from scratch.
folder=docs/'files/phase-11'
budget=folder/'Phase_11_Budget_Results.csv'
cases=folder/'Phase_11_Replay_Cases.csv'
with zipfile.ZipFile(folder/'Phase_11_Experiment.zip') as archive:
    for f in (budget,cases,root/'research/run_phase11.py',root/'research/phase-11-plan.md'):
        assert archive.read(f.name)==f.read_bytes(),f
    assert len([name for name in archive.namelist() if name.endswith('.pt')])==6
    support=list(csv.DictReader(archive.read('support.csv').decode().splitlines()))
    audit=list(csv.DictReader(archive.read('audit.csv').decode().splitlines()))
    assert sum(int(r['checks']) for r in audit)==110160
    assert max(float(r['max_difference']) for r in audit)<1e-9
dashboard=json.loads(re.search(r'const table=(\{.*\});',read(docs/'phase-11.html'))[1])
rows=list(csv.DictReader(read(budget).splitlines()))
policies={'edit','shared','random'}
strata={'all','changed','unchanged'}
assert len(rows)==162
assert {(r['cap'],r['tol'],r['stratum'],r['policy']) for r in rows}=={
    (cap,tol,g,m) for cap in ('8','16','32','64','96','128')
    for tol in ('0.1','0.01','0.0001') for g in strata for m in policies}
for r in rows:
    a=dashboard[r['cap']][r['tol']][r['stratum']][r['policy']]
    assert all(int(r[key])==value for key,value in a.items())
    assert a['joint_cert']+a['deferred']==a['n']
    assert a['joint_cert']<=a['strict']<=a['n']
    assert int(r['terms'])<=a['n']*int(r['cap'])
    assert all(int(r[key])==0 for key in ('false_joint','false_score','false_win'))
    if r['cap']=='128':assert a['joint_cert']==a['n']
for settings in dashboard.values():
    for by_group in settings.values():
        for policy in policies:
            for k,value in by_group['all'][policy].items():
                assert value==sum(by_group[g][policy][k] for g in strata-{'all'})
def edit_id(r):
    return tuple(r[k] for k in ('split_seed','seed','a','b','heads'))
observed={(g,m):Counter() for g in strata for m in policies}
pairs={}
for r in csv.DictReader(read(cases).splitlines()):
    identity=edit_id(r)
    arm=r['policy']
    pair=pairs.setdefault(identity,{})
    assert arm not in pair and r['cap']=='64' and float(r['tol'])==0.0001
    group='changed' if r['original']!=r['actual'] else 'unchanged'
    assert r['stratum']==group
    win=float(r['slack'])>1e-9
    scores=float(r['radius'])+1e-9<=0.0001
    match=r['actual']==r['pred']
    strict=match and float(r['worst'])<=0.0001
    assert not win or match
    assert not scores or float(r['worst'])<=0.0001
    assert float(r['worst'])<=float(r['radius'])+1e-9
    assert (r['joint_cert']=='True')==(win and scores)
    assert (r['strict']=='True')==strict
    assert int(r['used'])<=int(r['checked_at'])<=64
    pair[arm]=(win and scores,strict,r['original'],r['actual'])
    for g in (group,'all'):
        observed[g,arm].update(n=1,terms=int(r['used']),joint_cert=win and scores,
                               deferred=not (win and scores),strict=strict,false_joint=0)
assert len(pairs)==len(support)==2040 and {edit_id(r) for r in support}==pairs.keys()
assert all(set(p)==policies and len({v[2:] for v in p.values()})==1 for p in pairs.values())
assert all(dict(v)==dashboard['64']['0.0001'][g][m] for (g,m),v in observed.items())
assert all((int(r['possible'])<=64)==pairs[edit_id(r)]['edit'][0] for r in support)
assert Counter((p['shared'][0],p['edit'][0]) for p in pairs.values())=={
    (False,False):795,(False,True):352,(True,True):893}
assert sum(p['shared'][1] and not p['edit'][1] for p in pairs.values())==1
assert all(sum(p[m][0] for k,p in pairs.items() if k[-1]=='H0+H1+H2+H3')==171 for m in policies)
print('Phase 11 verified across 162 aggregate rows and 6,120 paired case rows')

# Phase 12. Recount both cap-64 endpoints and paired gains/losses.
folder=docs/'files/phase-12'
budget=folder/'Phase_12_Budget_Results.csv'
cases=folder/'Phase_12_Replay_Cases.csv'
pairs_csv=folder/'Phase_12_Paired_Results.csv'
with zipfile.ZipFile(folder/'Phase_12_Experiment.zip') as archive:
    for f in (budget,cases,pairs_csv,root/'research/run_phase12.py',root/'research/phase-12-plan.md'):
        assert archive.read(f.name)==f.read_bytes(),f
    assert len([name for name in archive.namelist() if name.endswith('.pt')])==6
    audit=list(csv.DictReader(archive.read('audit.csv').decode().splitlines()))
    assert len(audit)==48 and sum(int(r['checks']) for r in audit)==293760
    assert max(float(r['max_difference']) for r in audit)<1e-9
    shuffles=list(csv.DictReader(archive.read('shuffle_sensitivity.csv').decode().splitlines()))
    assert len(shuffles)==270 and all(int(r['false_joint'])==0 for r in shuffles)
    assert {int(r['joint_cert']) for r in shuffles if r['cap']=='64'
            and r['tol']=='0.0001' and r['stratum']=='all'}=={1093}
    fits=list(csv.DictReader(archive.read('models.csv').decode().splitlines()))
    assert len(fits)==6 and sum(int(r['correct']) for r in fits)==160
dashboard=json.loads(re.search(r'const table=(\{.*\});',read(docs/'phase-12.html'))[1])
policies={'shared','filtered','magnitude','shuffle'}
counts={'all':2040,'triples':1632,'four':408}
settings={(c,t,g) for c in ('8','16','32','64','96','128')
          for t in ('0.0001','0.01','0.1') for g in counts}
data={}
for r in csv.DictReader(read(budget).splitlines()):
    cap,tol,group,policy=(r[k] for k in ('cap','tol','stratum','policy'))
    key=(cap,tol,group,policy)
    assert key not in data
    data[key]=r
    a=dashboard[cap][tol][group][policy]
    assert all(int(r[k])==v for k,v in a.items())
    assert a['joint_cert']<=a['strict']<=a['n']==counts[group]
    assert a['terms']<=a['n']*int(cap)
    assert int(r['cert_over_cap'])<=int(r['over_cap'])
    assert all(int(r[k])==0 for k in ('false_joint','false_score','false_win'))
    if cap=='128':assert a['joint_cert']==a['n']
assert data.keys()=={(*s,p) for s in settings for p in policies}
paired={}
for r in csv.DictReader(read(cases).splitlines()):
    tol,order=r['tol'],r['policy']
    identity=edit_id(r)
    block=paired.setdefault((tol,identity),{})
    assert order in policies and order not in block
    assert int(r['possible'])<=int(r['common'])<=128
    size=int(r['common'] if order=='shared' else r['possible'])
    k=int(r['checked_at'])
    assert k in range(8,65,8) and int(r['used'])==min(k,size)
    scores=float(r['radius'])+1e-9<=float(tol)
    win=float(r['slack'])>1e-9
    match=r['actual']==r['pred']
    strict=match and float(r['worst'])<=float(tol)
    assert float(r['worst'])<=float(r['radius'])+1e-9
    assert not win or match
    assert not scores or float(r['worst'])<=float(tol)
    assert (r['joint_cert']=='True')==(win and scores)
    assert (r['strict']=='True')==strict
    assert k==64 or win and scores
    if tol=='0.0001' and order!='shared':
        assert (win and scores)==(size<=64)
    block[order]=r
assert len(paired)==4080
for block in paired.values():
    assert block.keys()==policies
    assert len({tuple(r[k] for k in ('actual','original','common','possible')) for r in block.values()})==1
def subset(tol,group):
    return [b for (t,k),b in paired.items() if t==tol and
            (group=='all' or (k[-1]=='H0+H1+H2+H3')==(group=='four'))]
for tol in ('0.0001','0.1'):
    for group,n in counts.items():
        blocks=subset(tol,group)
        assert len(blocks)==n
        for policy in policies:
            rows=[b[policy] for b in blocks]
            target=data['64',tol,group,policy]
            assert sum(int(r['used']) for r in rows)==int(target['terms'])
            assert sum(int(r['possible'])>64 and r['joint_cert']=='True' for r in rows)==int(target['cert_over_cap'])
            for metric in ('joint_cert','strict'):
                assert sum(r[metric]=='True' for r in rows)==int(target[metric])
seen=set()
for r in csv.DictReader(read(pairs_csv).splitlines()):
    cap,tol,group,metric,a,b=(r[k] for k in ('cap','tol','stratum','metric','method','control'))
    key=(cap,tol,group,metric,a,b)
    assert key not in seen
    seen.add(key)
    gains,losses,both,neither=(int(r[k]) for k in ('gains','losses','both','neither'))
    assert gains+losses+both+neither==counts[group]
    assert gains+both==int(data[cap,tol,group,a][metric])
    assert losses+both==int(data[cap,tol,group,b][metric])
    if metric=='joint_cert' and b=='filtered':
        assert [gains,losses]==dashboard[cap][tol][group]['pairs']
    if cap=='64' and tol in ('0.0001','0.1'):
        observed=Counter((p[a][metric]=='True',p[b][metric]=='True') for p in subset(tol,group))
        assert observed[True,False]==gains and observed[False,True]==losses
assert len(seen)==324
assert dashboard['64']['0.0001']['all']['pairs']==[0,0]
assert dashboard['64']['0.1']['all']['pairs']==[38,2]
print('Phase 12 verified across 216 aggregates, 324 comparisons and 16,320 case rows')

# Phase 13 tests. Recount paired gains and diagnoses from the archived forecasts.
from statistics import median
from math import comb, isclose
folder=docs/'files/phase-13'
results=folder/'Phase_13_Results.csv'
pairs_csv=folder/'Phase_13_Pairs.csv'
with zipfile.ZipFile(folder/'Phase_13_Experiment.zip') as archive:
    for f in (results,pairs_csv,folder/'Phase_13_Cancellation.ipynb',root/'research/run_phase13.py',root/'research/phase-13-plan.md'):
        assert archive.read(f.name)==f.read_bytes(),f
    assert len([p for p in archive.namelist() if p.endswith('.pt')])==6
    def records(name):
        return list(csv.DictReader(archive.read(name+'.csv').decode().splitlines()))
    cases13=records('cases')
    scores13=records('scores')
    audit=records('audit')
    assert len(audit)==42 and sum(int(r['rows']) for r in audit)==14280
    assert max(float(r['max_difference']) for r in audit)<1e-9
    assert sum(int(r['correct']) for r in records('models'))==98
    bands=records('exploratory')
dash=json.loads(re.search(r'const table=(\{.*\});',read(docs/'phase-13.html'))[1])
policies={'filtered','magnitude','shuffle','shuffle2','shuffle3','shuffle4','shuffle5'}
def case13(r):return tuple(r[k] for k in ('split_seed','seed','a','b','heads'))
def outcome(r,t):
    if r['actual']!=r['pred'] or float(r['E'])>t:return 'fail'
    if float(r['A'])<=1e-9:return 'silent'
    if float(r['A'])<=t:return 'small'
    if float(r['L'])<=t:return 'mixed'
    return 'large'
def cert13(r,t):return float(r['slack'])>1e-9 and float(r['radius'])+1e-9<=t
blocks={}
for r in cases13:
    table=blocks.setdefault(case13(r),{})
    assert r['policy'] not in table
    table[r['policy']]=r
    n,m=int(r['possible']),int(r['material'])
    assert 0<=m<=n<=128 and int(r['used'])==min(64,n)
    pr=1 if n<=64 else comb(n-m,64-m)/comb(n,64) if m<=64 else 0
    assert isclose(pr,float(r['probability']),abs_tol=1e-13)
    assert float(r['E'])<=min(float(r['A']),float(r['radius']))+1e-9
    assert float(r['L'])<=float(r['A'])+1e-9
    assert outcome(r,.0001)==r['diagnosis']
    assert (r['strict']=='True')==(r['diagnosis']!='fail')
    assert (r['cert']=='True')==cert13(r,.0001)
assert len(blocks)==2040 and all(b.keys()==policies for b in blocks.values())
groups={'all':list(blocks.values()),'difficult':[],'triples':[],'four':[]}
for k,b in blocks.items():
    assert len({(r['actual'],r['possible'],r['material']) for r in b.values()})==1
    if int(b['filtered']['possible'])>64:
        groups['difficult'].append(b)
        groups['four' if k[-1].count('+')==3 else 'triples'].append(b)
        groups.setdefault(k[0]+'-'+k[1],[]).append(b)
assert len(groups['difficult'])==498 and len(groups)==10
per_score={}
for r in scores13:
    key=case13(r),r['policy']
    sub=per_score.setdefault(key,{})
    i=int(r['score'])
    assert i not in sub and 0<=i<17
    sub[i]=tuple(float(r[c]) for c in ('abs_sum','sum_abs','largest'))
for b in groups['difficult']:
    for method,r in b.items():
        if outcome(r,.1)=='fail':continue
        sub=per_score.pop((case13(r),method))
        assert len(sub)==17
        for col,values in zip(('E','A','L'),zip(*sub.values())):
            assert abs(float(r[col])-max(values))<1e-9
assert not per_score
seen=set()
for r in csv.DictReader(read(results).splitlines()):
    g,t,p=r['group'],r['tol'],r['policy']
    assert (g,t,p) not in seen
    seen.add((g,t,p))
    rows=[b[p] for b in groups[g]]
    counts=Counter(outcome(row,float(t)) for row in rows)
    d=dash[g][t][p]
    assert len(rows)==int(r['n'])==d['n']
    assert all(int(r[c])==counts[c]==d[c] for c in ['silent','small','mixed','large'])
    assert int(r['strict'])==len(rows)-counts['fail']==d['strict']
    assert int(r['winner'])==sum(q['pred']==q['actual'] for q in rows)
    assert int(r['certified'])==sum(cert13(q,float(t)) for q in rows)==d['certified']
    assert int(r['false_cert'])==0 and not any(cert13(q,float(t)) and outcome(q,float(t))=='fail' for q in rows)
    assert int(r['complete'])==sum(int(q['missed'])==0 for q in rows)
    assert isclose(float(r['expected']),sum(float(q['probability']) for q in rows))
    errors=[float(q['E']) for q in rows]
    assert float(r['median_E'])==median(errors)==d['median'] and float(r['worst_E'])==max(errors)
assert seen=={(g,t,p) for g in groups for t in ('0.0001','0.01','0.1') for p in policies}
seen=set()
for r in csv.DictReader(read(pairs_csv).splitlines()):
    g,t,p,c=(r[k] for k in ('group','tol','method','control'))
    assert (g,t,p,c) not in seen
    seen.add((g,t,p,c))
    outcomes=[(outcome(b[p],float(t)),outcome(b[c],float(t))) for b in groups[g]]
    gains=Counter(a for a,b in outcomes if b=='fail' and a!='fail')
    lost=sum(a=='fail' and b!='fail' for a,b in outcomes)
    assert all(int(r[k])==gains[k] for k in ['silent','small','mixed','large'])
    assert int(r['gains'])==sum(gains.values()) and int(r['losses'])==lost
    assert int(r['net'])==int(r['gains'])-lost
    if c=='magnitude':assert dash[g][t][p]['pair']==[int(r['gains']),lost]
assert len(seen)==300
for r in bands:
    rows=[b[r['policy']] for b in groups['difficult'] if (int(b['filtered']['possible'])<=68)==(r['pool']=='65 to 68')]
    assert len(rows)==int(r['n']) and sum(q['strict']=='True' for q in rows)==int(r['matches'])
assert dash['difficult']['0.0001']['shuffle']['pair']==[18,2]
assert dash['difficult']['0.1']['shuffle']['pair']==[15,65]
print('Phase 13 verified across 14,280 forecasts, 210 aggregates and 300 paired comparisons')
