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
