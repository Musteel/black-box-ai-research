"""Rebuild the GitHub Pages snapshot from research notes and executed notebooks."""
import csv, hashlib, html, json, os, re, subprocess
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs'
SRC=ROOT/'research'
GH='https://github.com/Musteel/black-box-ai-research'
studies=json.loads((SRC/'studies.json').read_text())
notes=[(SRC/f'phase-{i}.md').read_text() for i in range(1,len(studies)+1)]
agenda=(SRC/'roadmap.md').read_text()
files={i:sorted((OUT/'files'/f'phase-{i}').iterdir(),key=lambda f:('.ipynb .zip .csv'.index(f.suffix),f.name)) for i in range(1,len(studies)+1)}
escape=html.escape
def write(name,s):
    (OUT/name).write_text(s,encoding='utf-8')
def fsize(n):
    return f'{n/1000000:.1f} MB' if n>=1000000 else f'{n/1000:.1f} KB'
def short(f):
    return f.relative_to(OUT).as_posix()
def banner(title,active,body,desc='',cls=''):
    nav=[('Studies','index.html#labs'),('Agenda','roadmap.html'),('Updates','updates.html'),('Papers','papers.html'),('Data','downloads.html')]
    entries=''.join(f'<a class="{"current" if label==active else ""}" href="{url}">{label}</a>' for label,url in nav)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)} · Black-Box AI Research</title>
<meta name="description" content="{escape(desc or 'Experiments on neural network transparency, from XOR to attention circuits and certified predictions.')}">
<link rel="icon" href="assets/mark.svg" type="image/svg+xml">
<link rel="stylesheet" href="assets/site.css?v=reports1"><script defer src="assets/xor.js"></script><script defer src="assets/site.js?v=reports1"></script>
</head><body class="{cls}"><a href="#main" class="skip">Skip to content</a>
<header><div class="wrap top">
<a class="brand" href="index.html"><img src="assets/mark.svg" alt="" width="31" height="34">Black-Box AI <span>Research</span></a>
<nav aria-label="Main">{entries}</nav><a class="github" href="{GH}">GitHub <span aria-hidden="true">↗</span></a>
</div></header>
<main id="main" class="wrap">{body}</main>
<footer><div class="wrap base"><a class="brand" href="index.html"><img src="assets/mark.svg" alt="" width="23" height="25">Black-Box AI Research</a><a href="roadmap.html#criteria-for-genuine-transparency">Evaluation criteria</a><a href="downloads.html">Research files</a><a href="#main">Back to top ↑</a></div></footer>
</body></html>"""
def head(k,title,sub):
    return f'<div class="pagehead"><div class="kicker">{k}</div><h1>{title}</h1><p>{sub}</p></div>'
def rows():
    rows=[]
    for i,study in enumerate(studies,1):
        category='basics' if i<=3 else 'attention' if i<=6 else 'verification'
        title,summary,value,metric=[escape(study[k]) for k in ('title','summary','value','metric')]
        rows.append(f"""<a class="labrow" href="phase-{i}.html" data-section="{category}">
<span class="num">{i:02}</span><span class="labname"><b>{title}</b><span>{summary}</span></span><span class="hit"><b>{value}</b><span>{metric}</span></span><span class="go" aria-hidden="true">↗</span></a>""")
    return ''.join(reversed(rows))

def omitted_results():
    folder=OUT/'files/phase-13'
    data={}
    with (folder/'Phase_13_Results.csv').open() as f:
        for r in csv.DictReader(f):
            view=data.setdefault(r['group'],{}).setdefault(r['tol'],{})
            row={k:int(r[k]) for k in ('n','strict','silent','small','mixed','large','certified')}
            row['median']=float(r['median_E'])
            view[r['policy']]=row
    with (folder/'Phase_13_Pairs.csv').open() as f:
        for r in csv.DictReader(f):
            if r['control']=='magnitude':
                data[r['group']][r['tol']][r['method']]['pair']=[int(r[k]) for k in ('gains','losses')]
    return data

def coverage():
    """Compare two orders at the same three tolerances on difficult edits."""
    data=omitted_results()['difficult']
    layers=[]
    for tick in (0,50,100,150,200,250):
        x=91+tick*1.41
        layers.append(f'<path class="grid" d="M{x} 8 V222"/><text x="{x}" y="245" text-anchor="middle">{tick}</text>')
    for i,tol in enumerate(('0.0001','0.01','0.1')):
        top=20+i*74
        layers.append(f'<text x="74" y="{top+25}" text-anchor="end">{tol}</text>')
        for method,color,offset in [('magnitude','teal',0),('shuffle','blue',23)]:
            n=data[tol][method]['strict']
            w=1.41*n
            y=top+offset
            layers.append(f'<rect class="{color}" x="91" y="{y}" width="{w}" height="16" rx="2" fill="currentColor"/><text class="{color}" x="{99+w}" y="{y+13}">{n}</text>')
    return f"""<figure class="coverage">
<figcaption><span>When the ranking changes</span><a href="phase-13.html#experiment">Phase 13 ↗</a></figcaption>
<div class="legend"><span>Magnitude</span><span>First shuffle</span></div>
<svg viewBox="0 0 488 258" role="img" aria-label="Strict matches by score tolerance. At 0.0001 magnitude has 14 and shuffle has 30. At 0.01 they have 84 and 83. At 0.1 they have 215 and 165.">{''.join(layers)}</svg>
<div class="axis">Strict matches among 498 difficult edits</div>
<div class="note">Rows show the allowed error per score · 64 corrections per edit</div></figure>"""


def overview():
    return f"""<section class="lead">
<div class="intro"><div class="kicker">Mechanistic interpretability</div>
<h1>Inside the<br><em>black box.</em></h1>
<p>Can an explanation predict what a neural network will do after we change it? We test this by editing individual neurons, attention heads and learned representations.</p>
<div class="actions"><a class="button" href="phase-{len(studies)}.html">Latest study <span>→</span></a><a class="plain" href="roadmap.html">Research agenda ↗</a></div></div>
{coverage()}</section>
<section class="index" id="labs"><div class="sectionbar"><h2>Research studies <sup>{len(studies):02}</sup></h2>
<div class="filter" role="group" aria-label="Filter studies"><button data-filter="all" aria-pressed="true">All studies</button><button data-filter="basics" aria-pressed="false">Attribution &amp; ablation</button><button data-filter="attention" aria-pressed="false">Transformers</button><button data-filter="verification" aria-pressed="false">Verification</button></div></div>
<div class="lablist">{rows()}</div></section>
<section class="hero secondary"><div class="intro"><div class="kicker">Model inspection</div><h2>A complete test on a small network</h2>
<p>Four binary inputs and sixteen neuron masks give 64 possible tests. Each hidden unit contributes directly to the score. Removing H3 reverses the prediction for input 00.</p>
<div class="actions"><a class="plain" href="phase-1.html">XOR reconstruction ↗</a><a class="plain" href="roadmap.html#criteria-for-genuine-transparency">Evaluation criteria ↗</a></div></div>
<div class="model" id="circuit">
<div class="caption"><span>Phase 01 &nbsp; / &nbsp; XOR network</span><button type="button" id="reset">Reset ↺</button></div>
<div class="network">
<svg viewBox="0 0 480 260" preserveAspectRatio="none" aria-hidden="true" focusable="false" class="links">
{''.join(f'<path class="wire g{j}" d="M58 {y} C135 {y} 152 {z} 234 {z}"/>' for j,z in enumerate([34,98,162,226]) for y in [78,182])}
{''.join(f'<path class="wire out g{j}" d="M234 {z} C320 {z} 342 130 423 130"/>' for j,z in enumerate([34,98,162,226]))}
</svg>
{''.join(f'<button type="button" class="node input" data-in="{i}" style="top:{y/260*100}%" aria-label="Input bit {i+1}" aria-pressed="false">0</button>' for i,y in enumerate([78,182]))}
{''.join(f'<button type="button" class="node hidden" style="top:{z/260*100}%" data-unit="{i}" aria-label="Keep hidden neuron {i+1}" aria-pressed="true">H{i+1}</button>' for i,z in enumerate([34,98,162,226]))}
<div class="node output" id="choice">0</div>
</div>
<div class="axes"><span>Input</span><span>Hidden layer</span><span>Class</span></div>
<div class="live"><span>Toggle a bit or neuron</span><output id="current" aria-live="polite">Logit −8.145</output></div>
</div></section>"""

def study_header(i, abstract):
    study=studies[i-1]
    title,topic,measure,caption=[escape(study[k]) for k in ('title','topic','measure','caption')]
    bars=study['bars']
    signed=any(value<0 for _,value in bars)
    scale=study['scale']
    rows=[]
    for label,value in bars:
        assert abs(value)<=scale
        span=abs(value)/scale*(50 if signed else 100)
        offset=(50-span if value<0 else 50) if signed else 0
        number=f'{value:,}'.replace('-','−')+study.get('unit','')
        rows.append(f"""<div class="comparison" data-tone="{'teal' if (signed and value>0) or (i==10 and label=='Winner') or (i==11 and label=='Shared across edits') or (i==12 and label=='Shared') or (i==13 and label=='Magnitude') else 'blue'}"><div><span>{escape(label)}</span><strong>{number}</strong></div>
<div class="track" aria-hidden="true"><i style="left:{offset}%;width:{span}%"></i></div></div>""")
    return f"""<div class="studyhead"><div class="titleblock">
<div class="kicker"><a href="index.html#labs">Studies</a> <span>/</span> Phase {i:02} <span>/</span> {topic}</div>
<h1>{title}</h1>
<div class="abstract"><h2>Abstract</h2>{md(abstract)}</div>
<div class="reportlinks"><a href="#experiment">Interactive figure ↓</a><a href="notebook-{i}.html">Notebook ↗</a><a href="#data-and-reproducibility">Data and code ↓</a></div></div>
<figure class="summarychart {'signed' if signed else ''}"><figcaption>{measure}</figcaption>{''.join(rows)}
<p>{caption}</p></figure></div>"""

def md(s,notebook=False):
    # Pandoc parses Markdown tables and TeX. MathML is readable without a third-party service.
    s=s.replace('](updates.md','](updates.html')
    s=s.replace('> [!CALLOUT]\n>\n','').replace('](../docs/','](')
    s=re.sub(r'\]\((roadmap|phase-\d+)\.md(#[a-zA-Z0-9-]+)?\)',r'](\1.html\2)',s)
    s=re.sub(r'^```math\n([\s\S]*?)\n```',lambda m:'$$\n'+m[1]+'\n$$',s,flags=re.M)
    s=re.sub(r'(?m)^\[Interactive figure .+$','WIDGETPLACEHOLDER',s)
    s=re.sub(r'(?m)^\[Phase_\d+_.+?\]\((files/[^)]+)\)$',lambda m:'DOWNLOADPLACEHOLDER'+m[1],s)
    if not notebook:s=re.sub(r'(?m)^(#+) ',r'#\1 ',s)
    r=subprocess.run(['pandoc','-f','gfm+tex_math_dollars-raw_html','--to=html5','--wrap=none','--mathml'],input=s,text=True,capture_output=True,check=True)
    if r.stderr:print(r.stderr[:200])
    return re.sub(r'<table[\s\S]*?</table>',lambda m:'<div class="tablewrap" tabindex="0">'+re.sub(r'<colgroup>[\s\S]*?</colgroup>','',m[0])+'</div>',r.stdout)
def filelink(path):
    f=OUT/path
    assert f.exists(),f
    return f'<a class="filelink" href="{path}" download><b>{f.suffix[1:].upper()}</b><span>{f.name}</span><small>{fsize(f.stat().st_size)}</small><span aria-hidden="true">↓</span></a>'
def experiment(i):
    fragment=(SRC/f'experiment-{i}.html').read_text()
    if i==9:
        with (OUT/'files/phase-9/Phase_9_Budget_Results.csv').open() as f:
            table=defaultdict(dict)
            for row in csv.DictReader(f):
                table[int(row['cap'])][row['policy']]={key:int(row[key]) for key in ('n','terms','certified','deferred','false_cert','strict')}
        results={}
        for cap,pair in sorted(table.items()):
            a,b=pair['adaptive'],pair['fixed']
            assert a['false_cert']==b['false_cert']==0 and a['certified']==b['certified']
            assert a['deferred']==b['deferred'] and a['n']==b['n']==2040
            results[cap]=[a,b]
        fragment=fragment.replace('PHASE9DATA',json.dumps(results))
    if i==10:
        table={}
        with (OUT/'files/phase-10/Phase_10_Budget_Results.csv').open() as f:
            for row in csv.DictReader(f):
                settings=table.setdefault(row['cap'],{}).setdefault(row['tol'],{})
                settings[row['policy']]={key:int(row[key]) for key in
                    ('n','terms','winner_cert','joint_cert','strict','deferred')}
        fragment=fragment.replace('PHASE10DATA',json.dumps(table))
    if i==11:
        table={}
        with (OUT/'files/phase-11/Phase_11_Budget_Results.csv').open() as f:
            for row in csv.DictReader(f):
                settings=table.setdefault(row['cap'],{}).setdefault(row['tol'],{}).setdefault(row['stratum'],{})
                settings[row['policy']]={key:int(row[key]) for key in
                    ('n','terms','joint_cert','strict','deferred','false_joint')}
        fragment=fragment.replace('PHASE11DATA',json.dumps(table,separators=(',',':')))
    if i==12:
        table={}
        folder=OUT/'files/phase-12'
        with (folder/'Phase_12_Budget_Results.csv').open() as f:
            for row in csv.DictReader(f):
                settings=table.setdefault(row['cap'],{}).setdefault(row['tol'],{}).setdefault(row['stratum'],{})
                settings[row['policy']]={key:int(row[key]) for key in ('n','terms','joint_cert','strict')}
        with (folder/'Phase_12_Paired_Results.csv').open() as f:
            for row in csv.DictReader(f):
                if row['metric']=='joint_cert' and row['control']=='filtered':
                    table[row['cap']][row['tol']][row['stratum']]['pairs']=[int(row[k]) for k in ('gains','losses')]
        fragment=fragment.replace('PHASE12DATA',json.dumps(table,separators=(',',':')))
    if i==13:
        fragment=fragment.replace('PHASE13DATA',json.dumps(omitted_results(),separators=(',',':')))
    return fragment
def widget(i):
    title=re.search(r'\[Interactive figure · (.*?)\]',notes[i-1])[1]
    return f'<section class="widget" id="experiment" aria-label="{escape(title)}"><div class="kicker">Interactive figure &nbsp; / &nbsp; Phase {i:02}</div><h3>{title}</h3>' + experiment(i) + '<noscript>Enable JavaScript to change the settings. The notebook and tables contain the recorded results.</noscript></section>'
def article(text,i):
    a=md(text)
    a=re.sub(r'<p>DOWNLOADPLACEHOLDER([^<]+)</p>',lambda m:filelink(m[1]),a)
    a=a.replace('<p>WIDGETPLACEHOLDER</p>',widget(i))
    a+=''.join(filelink(short(f)) for f in files[i])
    return a
def rail(i,article,notebook=False):
    heads=re.findall(r'<h2 id="([^"]+)">(.*?)</h2>',article)
    links=''.join(f'<a href="#{key}">{t}</a>' for key,t in heads)
    if i and not notebook:
        stuff=f'<div class="railbox"><a href="index.html#labs">← All studies</a><a href="{GH}/blob/main/research/phase-{i}.md">Source on GitHub ↗</a></div>'
    elif i:
        stuff=f'<div class="railbox"><a href="phase-{i}.html">← Phase {i:02} report</a><a download href="{short(files[i][0])}">Download .ipynb ↓</a><a href="downloads.html#phase-{i}">Data and code ↗</a></div>'
    else:
        stuff='<div class="railbox"><a href="index.html#labs">All studies ↗</a><a href="papers.html">Bibliography ↗</a></div>'
    toc=f'<div class="railnav"><div class="kicker">Contents</div>{links}</div>' if links else ''
    return f'<aside><div class="sticky">{toc}{stuff}</div></aside>'
def content(title,kicker,htmltext,i,nb=False):
    return f'<div class="pagehead"><div class="kicker">{kicker}</div><h1>{title}</h1></div><div class="reading">{rail(i,htmltext,nb)}<article class="prose">{htmltext}</article></div>'

def report(i):
    abstract,body=notes[i-1].split('\n\n',1)
    article_html=article(body,i)
    assert article_html.count('id="experiment"')==1
    prev=f'<a href="phase-{i-1}.html">← Phase {i-1:02}</a>' if i>1 else '<a href="index.html#labs">← Studies</a>'
    nxt=f'<a href="phase-{i+1}.html">Phase {i+1:02} →</a>' if i<len(studies) else '<a href="roadmap.html#open-questions">Open questions →</a>'
    return f"""{study_header(i,abstract)}<div class="reading">{rail(i,article_html)}
<article class="prose">{article_html}<div class="endnav">{prev}{nxt}</div></article></div>"""

def book(i):
    obj=json.loads(files[i][0].read_text())
    sections=[]; extras={}
    for j,c in enumerate(obj['cells']):
        src=''.join(c['source'])
        if c['cell_type']=='markdown':
            sections.append(src)
            continue
        execution=c.get('execution_count')
        cell=f'<div class="cellhead">Python &nbsp; [{execution or " "}]</div><pre class="source"><code>{escape(src)}</code></pre>'
        for o in c['outputs']:
            if 'image/png' in o.get('data',{}):
                png=''.join(o['data']['image/png']).replace(chr(10),'')
                cell+=f'<img class="figure" alt="Phase {i} experiment plot from cell {execution}" src="data:image/png;base64,{png}">'
            else:
                value=''.join(o.get('text',o.get('data',{}).get('text/plain',[])))
                value=re.sub(r'[ \t]+$', '', value, flags=re.M)
                if value.strip():cell+='<pre class="result">'+escape(value)+'</pre>'
        k='CODEBLOCK'+str(j)+'END'
        extras[k]=cell
        sections.append(k)
    a=md('\n\n'.join(sections),True)
    a=re.sub(r'<h1[^>]*>.*?</h1>',lambda m:'<h2>'+m[0].split('>',1)[1][:-5]+'</h2>',a)
    for k,v in extras.items():
        marker='<p>'+k+'</p>'
        assert marker in a,(i,marker)
        a=a.replace(marker,v)
    return a
def downloads():
    headtext=head('Research archive','Data and code','Executed notebooks, model checkpoints and results by study. Each report describes the reference run and its required files.')
    items=[]
    for i,group in reversed(list(files.items())):
        name=escape(studies[i-1]['title'])
        links=''.join(filelink(short(f)) for f in group)
        items.append(f'<section class="filegroup" id="phase-{i}"><h2><a href="phase-{i}.html">{i:02} &nbsp; {name}</a></h2><a class="plain" href="notebook-{i}.html">Read the executed notebook ↗</a><div class="downloads">{links}</div></section>')
    return headtext+f'<div class="actions"><a class="button" href="{GH}/archive/refs/heads/main.zip">Full repository ↓</a><a href="SHA256SUMS.txt" class="plain">File checksums ↗</a></div>'+''.join(items)
updates=(SRC/'updates.md').read_text()
def papers():
    sources=json.loads((SRC/'papers.json').read_text())
    rows=[]
    for j,d in enumerate(sources,1):
        links=[]
        for i,s in enumerate(notes,1):
            if d['url'] in s:
                target=f'phase-{i}'
                links.append(f'<a href="{target}.html">'+f'Phase {i:02}'+'</a>')
        if d['url'] in agenda:links.append('<a href="roadmap.html">Agenda</a>')
        if d['url'] in updates:
            links.append('<a href="updates.html">Reviews</a>')
        assert links
        title=escape(d['title'])
        rows.append(f"""<div class="paper"><span class="num">{j:02}</span><div><a class="pub" href="{d['url']}">{title} ↗</a><p>{escape(d['authors'])}</p></div><div class="paperlinks">{' '.join(links)}</div></div>""")
    return head('Bibliography','Research papers',f'{len(sources)} papers on explanation, causal interventions and verification. Follow the links to the studies and reviews that discuss each paper.')+"""<a class="plain" href="updates.html">Read the dated research updates ↗</a><label class="find">Filter papers<input id="search" type="search" placeholder="Search title, author or phase…" autocomplete="off"></label><p class="count" aria-live="polite"></p>"""+''.join(rows)
def build():
    write('index.html',banner('Inside the black box','',overview(),cls='home'))
    write('downloads.html',banner('Data and code','Data',downloads()))
    write('updates.html',banner('Research updates','Updates',content('Research updates','Literature reviews',md(updates),0)))
    write('papers.html',banner('Research papers','Papers',papers()))
    write('SHA256SUMS.txt',''.join(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {short(f)}\n' for group in files.values() for f in group))
    roadmap=content('Research agenda','Black-Box AI Research',md(agenda),0)
    write('roadmap.html',banner('Research agenda','Agenda',roadmap))
    for i,study in enumerate(studies,1):
        title=escape(study['title'])
        write(f'phase-{i}.html',banner(study['title'],'Studies',report(i),study['summary'],cls='report'))
        notebook=content(title,f'Executed notebook &nbsp; / &nbsp; Phase {i:02}',book(i),i,True)
        write(f'notebook-{i}.html',banner('Notebook · '+study['title'],'Studies',notebook,study['summary'],cls='book'))
    # Read the same exact seed-42 contributions as the first experiment.
    xor=(SRC/'experiment-1.html').read_text()
    weights={k:json.loads(re.search('const '+k+r'=(.*?);',xor)[1]) for k in ('data','bias')}
    write('assets/xor.js','window.xorModel = '+json.dumps(weights)+';\n')
    print('Built',len(list(OUT.glob('*.html'))),'pages and',sum(map(len,files.values())),'downloads.')
if __name__=='__main__':build()
