"""Preregister a 4:1 evidence-budget counterexample independent of the 60-question fixture."""
import hashlib,json
from pathlib import Path
d=Path(__file__).parent/'pair_control';d.mkdir(exist_ok=False)
names=['Cinder Lute','Cinder Flute'];groups=[]
for i,(key,amount) in enumerate([('Pollen','331.12'),('Talon','401.24'),('Shale','157.58'),('Otter','283.03'),('All divisions','972.10'),('Historical background','13.17'),('Forecast prospect','65.19')]):
    j=int(i>=4);who=names[j];file=f'note-{i}.html'
    text=f'<h1>{who}</h1>\n<p>Annual Report 2040</p>\n<p>FY2040 inspection expenditure. {key}: {amount} thousand euros.</p>'
    if i>=5:text=f'<h1>{who}</h1>\n<p>Annual Report 2040</p>\n<p>{key}: {amount} score units. No amount for inspections is recorded here.</p>'
    (d/file).write_text(text)
    if i<5:groups.append([file,amount])
q="Which company had higher inspection expenditure in FY2040: Cinder Lute or Cinder Flute?"
(d/'protocol.json').write_text(json.dumps(dict(question=q,groups=groups,answer=names[0],unit='EUR thousands',note='Only one necessary fact per file. All five can fit; assigning a second mandatory second-issuer position displaces one necessary first-issuer fact regardless of scoring.'),indent=2))
(d/'freeze.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.iterdir())},indent=2))
