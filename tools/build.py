"""Rebuild the GitHub Pages snapshot from research notes and executed notebooks."""
import csv, hashlib, html, json, os, re, subprocess
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs'
SRC=ROOT/'research'
GH='https://github.com/Musteel/black-box-ai-research'
data=[
 ('Reconstructing XOR','Neural networks','Trace four neurons through every possible input and ablation.','64 / 64','scores reconstructed'),
 ('Explaining one prediction','Attribution','Compare SHAP, Integrated Gradients, LIME and single-bit edits.','4','explanation methods'),
 ('Transferring a decision','Mechanisms','Test whether four neurons can carry a parity decision between inputs.','18 / 40','decisions transferred'),
 ('Modular addition','Fourier analysis','Remove two waves and measure how much accuracy survives.','7.84%','accuracy after removal'),
 ('Steering the answer','Interventions','Advance two waves by one step and predict the resulting answer.','95 / 204','answers moved by one'),
 ('Attention circuits','Transformers','Reconstruct how four attention heads interact in a squaring layer.','19,992','replay tests passed'),
 ('When ReLU gates switch','Activation patterns','Follow the hidden switches that change the network’s scores.','8.7%','strict passes before correction'),
 ('How much can eight neurons explain?','Verification','Bound what omitted units can do to a predicted winner.','831 / 2,040','winners certified'),
 ('When can we stop correcting?','Adaptive stopping','Check the winner after every eight corrections and stop when no rival can catch up.','53.8%','fewer corrections'),
 ('Can we certify every score?','Score guarantees','Test whether a short explanation preserves the winner and all 17 scores.','787 / 2,040','joint certificates')]
notes=[(SRC/('roadmap.md' if i==1 else f'phase-{i}.md')).read_text() for i in range(1,len(data)+1)]
files={i:sorted((OUT/'files'/f'phase-{i}').iterdir(),key=lambda f:('.ipynb .zip .csv'.index(f.suffix),f.name)) for i in range(1,len(data)+1)}
escape=html.escape
def write(name,s):
    (OUT/name).write_text(s,encoding='utf-8')
def fsize(n):
    return f'{n/1000000:.1f} MB' if n>=1000000 else f'{n/1000:.1f} KB'
def short(f):
    return f.relative_to(OUT).as_posix()
def banner(title,active,body,desc='',cls=''):
    nav=[('Labs','index.html#labs'),('Roadmap','roadmap.html'),('Papers','papers.html'),('Downloads','downloads.html')]
    entries=''.join(f'<a class="{"current" if label==active else ""}" href="{url}">{label}</a>' for label,url in nav)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)} · Black-Box AI Research</title>
<meta name="description" content="{escape(desc or 'Experiments on neural network transparency, from XOR to attention circuits and certified predictions.')}">
<link rel="icon" href="assets/mark.svg" type="image/svg+xml">
<link rel="stylesheet" href="assets/site.css"><script defer src="assets/xor.js"></script><script defer src="assets/site.js"></script>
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
    return ''.join(f"""<a class="labrow" href="phase-{i}.html" data-section="{'basics' if i<=3 else 'attention' if i<=6 else 'verification'}">
<span class="num">{i:02}</span><span class="labname"><b>{t}</b><span>{desc}</span></span><span class="hit"><b>{value}</b><span>{metric}</span></span><span class="go" aria-hidden="true">↗</span></a>"""
        for i,(t,cat,desc,value,metric) in enumerate(data,1))
def overview():
    return f"""<section class="hero">
<div class="intro"><div class="kicker"><i></i>Mechanistic interpretability</div>
<h1>Inside the<br><em>black box.</em></h1>
<p>Can we explain a neural network well enough to predict what happens when we change it?</p>
<div class="actions"><a class="button" href="phase-1.html">Start with XOR <span>→</span></a><a class="plain" href="roadmap.html">Read the roadmap ↗</a></div></div>
<div class="model" id="circuit">
<div class="caption"><span>Fig. 01 &nbsp; / &nbsp; XOR network</span><button type="button" id="reset">Reset ↺</button></div>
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
</div></section>
<section class="index" id="labs"><div class="sectionbar"><h2>Research labs <sup>{len(data):02}</sup></h2>
<div class="filter" role="group" aria-label="Filter research labs"><button data-filter="all" aria-pressed="true">All labs</button><button data-filter="basics" aria-pressed="false">Foundations</button><button data-filter="attention" aria-pressed="false">Transformers</button><button data-filter="verification" aria-pressed="false">Verification</button></div></div>
<div class="lablist">{rows()}</div></section>
<section class="spot"><div><div class="kicker"><i></i>Phase 10 &nbsp; / &nbsp; Result</div><h2>How much do we know beyond the winner?</h2></div>
<div><p>With up to 64 corrections we certified 1,767 winners. Only 787 edits also had every score guaranteed within 0.0001. The models got just 38 of 408 original sums right.</p>
<a class="plain" href="phase-10.html#experiment">Compare score guarantees ↗</a> &nbsp; <a class="plain" href="updates.html">Research updates ↗</a></div></section>"""
def md(s,notebook=False):
    # Pandoc parses Markdown tables and TeX. MathML is readable without a third-party service.
    s=s.replace('](updates.md','](updates.html')
    s=s.replace('> [!CALLOUT]\n>\n','').replace('](../docs/','](')
    s=re.sub(r'\]\((roadmap|phase-\d+)\.md\)',r'](\1.html)',s)
    s=re.sub(r'^```math\n([\s\S]*?)\n```',lambda m:'$$\n'+m[1]+'\n$$',s,flags=re.M)
    s=re.sub(r'(?m)^\[Interactive experiment .+$','WIDGETPLACEHOLDER',s)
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
    return fragment
def widget(i):
    title=re.search(r'\[Interactive experiment · (.*?)\]',notes[i-1])[1]
    return f'<section class="widget" id="experiment" aria-label="{escape(title)}"><div class="kicker">Interactive lab &nbsp; / &nbsp; {i:02}</div><h3>{title}</h3>' + experiment(i) + '<noscript>Enable JavaScript to change the settings. The notebook and tables contain the recorded results.</noscript></section>'
def article(text,i):
    a=md(text)
    a=re.sub(r'<p>DOWNLOADPLACEHOLDER([^<]+)</p>',lambda m:filelink(m[1]),a)
    a=a.replace('<p>WIDGETPLACEHOLDER</p>',widget(i))
    a=a.replace('<input type="checkbox" disabled=""','<input type="checkbox"').replace('<input disabled="" type="checkbox"','<input type="checkbox"')
    return a
def rail(i,article,notebook=False):
    heads=re.findall(r'<h2 id="([^"]+)">(.*?)</h2>',article)
    links=''.join(f'<a href="#{key}">{t}</a>' for key,t in heads)
    if i:
        f=files[i][0]
        other=f'<a href="phase-{i}.html">← Phase {i} lab</a>' if notebook else f'<a href="notebook-{i}.html">View notebook ↗</a><a href="#experiment">Try the experiment ↓</a>'
        stuff=f'<div class="railbox">{other}<a download href="{short(f)}">Download .ipynb ↓</a><a href="downloads.html#phase-{i}">All phase files ↗</a></div>'
    else:stuff='<div class="railbox"><a href="index.html#labs">All labs ↗</a><a href="papers.html">Reading list ↗</a></div>'
    return f'<aside><div class="sticky">{stuff}<div class="railnav"><div class="kicker">On this page</div>{links}</div></div></aside>'
def content(title,kicker,htmltext,i,nb=False):
    bottom=''
    if i and not nb:
        before=f'<a href="phase-{i-1}.html">← Phase {i-1:02}</a>' if i>1 else '<a href="roadmap.html">← Roadmap</a>'
        after=f'<a href="phase-{i+1}.html">Phase {i+1:02} →</a>' if i<len(data) else '<a href="downloads.html">All downloads →</a>'
        bottom='<div class="endnav">'+before+after+'</div>'
    return f'<div class="pagehead"><div class="kicker">{kicker}</div><h1>{title}</h1></div><div class="reading">{rail(i,htmltext,nb)}<article class="prose">{htmltext}{bottom}</article></div>'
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
    headtext=head('Research archive','Downloads','Save a notebook and its matching ZIP in the same folder. Keep the ZIP closed. Each notebook includes its own setup instructions and the results of a reference run.')
    items=[]
    for i,group in files.items():
        name=data[i-1][0]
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
                target='roadmap' if i==1 else f'phase-{i}'
                links.append(f'<a href="{target}.html">'+('Roadmap' if i==1 else f'Lab {i:02}')+'</a>')
        if d['url'] in updates:
            links.append('<a href="updates.html">Reviews</a>')
        assert links
        title=escape(d['title'])
        rows.append(f"""<div class="paper"><span class="num">{j:02}</span><div><a class="pub" href="{d['url']}">{title} ↗</a><p>{escape(d['authors'])}</p></div><div class="paperlinks">{' '.join(links)}</div></div>""")
    return head('Reading list','Research papers',f'{len(sources)} papers on explanation, causal interventions and verification. Follow the links to the labs and reviews that discuss each paper.')+"""<a class="plain" href="updates.html">Read the dated research updates ↗</a><label class="find">Filter the reading list<input id="search" type="search" placeholder="Search title, author or lab…" autocomplete="off"></label><p class="count" aria-live="polite"></p>"""+''.join(rows)
def build():
    write('index.html',banner('Inside the black box','',overview(),cls='home'))
    write('downloads.html',banner('Downloads','Downloads',downloads()))
    write('updates.html',banner('Research updates','Papers',content('Research updates','Reading notes &nbsp; / &nbsp; Evidence and open questions',md(updates),0)))
    write('papers.html',banner('Reading list','Papers',papers()))
    write('SHA256SUMS.txt',''.join(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {short(f)}\n' for group in files.values() for f in group))
    raw=notes[0]
    # The first lab lives inside the roadmap in the original research notes.
    first,rest=raw.split('# Foundations and mathematical prerequisites',1)
    overviewtext=first.split('# Phase 1  ')[0].split('> [!CALLOUT]')[0]
    overviewtext+=first[first.index('**The research goal**'):first.index('# Phase 1  ')]
    overviewtext+='# Foundations and mathematical prerequisites'+rest.replace('# Phase 2  ','''# Phase 1  Reconstructing XOR

[Phase 1 XOR Lab](phase-1.md)

Reproduce the seed-42 model. Predict all four scores, then test the effects of turning off individual neurons and combinations of neurons.

**Milestone.** Use the unrounded weights to match all 64 scores within 0.00001. Record where a shorter explanation fails.

# Phase 2  ''').replace('## Established tools and open questions','# Established tools and open questions')
    roadmap=content('Black-Box AI Research Roadmap',f'Study plan &nbsp; / &nbsp; 01–{len(data):02}',article(overviewtext,1),0)
    write('roadmap.html',banner('Roadmap','Roadmap',roadmap))
    for i,(name,topic,sub,*_) in enumerate(data,1):
        lab=first.replace('# Phase 1  Reconstructing XOR\n','').replace('## The experiment','# The experiment').replace('## When to move on','# When to move on') if i==1 else notes[i-1]
        a=article(lab,i)
        assert a.count('id="experiment"')==1
        write(f'phase-{i}.html',banner(name,'Labs',content(name,f'Phase {i:02} &nbsp; / &nbsp; {topic}',a,i),sub))
        write(f'notebook-{i}.html',banner('Notebook · '+name,'Labs',content(name,f'Executed notebook &nbsp; / &nbsp; {i:02}',book(i),i,True),sub,cls='book'))
    # Read the same exact seed-42 contributions as the first experiment.
    xor=(SRC/'experiment-1.html').read_text()
    weights={k:json.loads(re.search('const '+k+r'=(.*?);',xor)[1]) for k in ('data','bias')}
    write('assets/xor.js','window.xorModel = '+json.dumps(weights)+';\n')
    print('Built',len(list(OUT.glob('*.html'))),'pages and',sum(map(len,files.values())),'downloads.')
if __name__=='__main__':build()
