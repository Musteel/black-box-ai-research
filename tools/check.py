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
