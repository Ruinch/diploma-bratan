"""Pure grouping helpers versioned from the unchanged payload V7 builder.

Grouping canonical/template functions preserve that released fingerprint
contract. They do not transform the payload fed to a model or create labels.
"""
from functools import lru_cache
import hashlib,html,json,re,unicodedata
from pathlib import Path
from urllib.parse import unquote

ROOT=Path(__file__).resolve().parents[2]
HTTP=ROOT/'data/releases/http_v8_20261103_r2'
WEAK=ROOT/'data/releases/payload_v7_20261103_r2'
OUT=ROOT/'data/releases/http_v9_20261103'
AUDIT=ROOT/'audits/five_whys_v9_20261103/weak_data'
FEATURE=ROOT/'src/research_v9_20261103/features.py'
ROLES=('fit','selection','calibration','evaluation')
PRIOR_FLAGS=('prior_open_wcp_exact_overlap','prior_open_wcp_canonical_overlap','prior_open_wcp_compact_overlap')
LABELS={'cmdi':'command_injection','traversal':'path_traversal'}


def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as stream:
  for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
 return h.hexdigest()


def textsha(text):return hashlib.sha256(text.encode('utf8')).hexdigest()


def rows(path):
 with Path(path).open(encoding='utf8') as stream:
  for line in stream:
   if line.strip():yield json.loads(line)


def physical(path,create=False):
 path=Path(path).absolute()
 if not path.is_relative_to(ROOT):raise ValueError('Outside workspace')
 for parent in [path,*path.parents]:
  if parent==ROOT.parent:break
  if parent.is_symlink() or parent.is_junction():raise ValueError('Junction/symlink destination: '+str(parent))
 if path.resolve()!=path:raise ValueError('Unexpected physical path')
 if create:path.mkdir(parents=True,exist_ok=True)
 return path


def write(path,obj):
 with physical(path).open('x',encoding='utf8') as stream:
  json.dump(obj,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n')


def canonical(text):
 value=unicodedata.normalize('NFKC',text)
 for _ in range(3):
  nxt=html.unescape(unquote(value,errors='replace'))
  nxt=re.sub(r'\\x([0-9a-fA-F]{2})',lambda m:chr(int(m[1],16)),nxt)
  nxt=re.sub(r'\\u([0-9a-fA-F]{4})',lambda m:chr(int(m[1],16)),nxt)
  nxt=nxt.encode('utf-16',errors='surrogatepass').decode('utf-16',errors='replace')
  if nxt==value:break
  value=nxt
 return re.sub(r'\s+',' ',value).strip().casefold()


def template(value):
 value=re.sub(r'\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b','<uuid>',value)
 value=re.sub(r'\b(?:\d{1,3}\.){3}\d{1,3}\b','<ip>',value)
 value=re.sub(r'(?:(?<=://)|(?<=@))[a-z0-9.-]+','<host>',value)
 value=re.sub(r'\b[0-9a-f]{12,}\b','<hex>',value)
 value=re.sub(r'\b(?:alert|prompt|confirm)\s*\(','<js_sink>(',value)
 value=re.sub(r"'[^'\r\n]{0,100}'","'<literal>'",value)
 value=re.sub(r'"[^"\r\n]{0,100}"','"<literal>"',value)
 value=re.sub(r'\d+','<n>',value)
 return re.sub(r'\s+','',value)


@lru_cache(maxsize=200000)
def fingerprints(text):
 norm=canonical(text)
 return {'exact':textsha(text),'canonical':textsha(norm),'compact':textsha(re.sub(r'\s+','',norm)),
         'template':textsha(template(norm))}


def request_only(row):return {key:row[key] for key in ('method','url','body')}


def load_human_requests():
 registry_path=ROOT/'experiments/human45_v7_20261103/EXCLUSION_IDS_PRIVATE.json'
 registry=json.loads(registry_path.read_text(encoding='utf8'))
 snapshot_path=ROOT/'audits/human45_v7_20261103/SNAPSHOT_MANIFEST.json'
 snapshot=json.loads(snapshot_path.read_text(encoding='utf8'))
 binding=next(r for r in snapshot['files'] if r['snapshot'].endswith('/cases_PRIVATE.jsonl'))
 case_path=physical(ROOT/binding['snapshot'])
 if sha(case_path)!=binding['sha256']:raise ValueError('Human case snapshot changed')
 all_cases={r['case_id']:r for r in rows(case_path)}
 records=registry['records']
 if len(records)!=45 or len({r['case_id'] for r in records})!=45:raise ValueError('Human45 registry invalid')
 requests=[]
 for item in records:
  case=all_cases[item['case_id']]
  request=request_only(case)
  value=json.dumps(request,ensure_ascii=False,sort_keys=True,separators=(',',':'))
  if textsha(value)!=item['canonical_feature_object_sha256']:raise ValueError('Human raw-case/registry mismatch')
  requests.append({'id':item['record_id'],'case_id':item['case_id'],**request})
 return requests,[registry_path,snapshot_path,case_path]


def protected_sources():
 sources=[('http_'+role,HTTP/(role+'.jsonl')) for role in ROLES if role!='fit']
 sources.extend([('old_external39649',ROOT/'experiments/external_v3/public_source_diagnostic/frozen_full_v5/request_only.jsonl'),
  ('opened_external2060',ROOT/'experiments/http_diagnostic_v7_20261103/inputs.jsonl')])
 return sources
