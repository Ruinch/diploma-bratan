"""Field-focused request representation without provenance or fabricated HTTP.

Derived values have their own strong branch. Route and method remain weak,
separately normalized branches. Payload strings occupy only the values branch.
"""
import json,re
from urllib.parse import parse_qsl,unquote,urlsplit
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

METHODS=('GET','POST','PUT','PATCH','DELETE','HEAD','OPTIONS','TRACE','CONNECT','OTHER')
MAX_FIELDS=4096

def _decoded(value):return unquote(unquote(value,encoding='utf8',errors='replace'),encoding='utf8',errors='replace')

def _value_views(value):
    if not isinstance(value,str):value=json.dumps(value,ensure_ascii=False,separators=(',',':'))
    decoded=_decoded(value)
    return [value] if decoded==value else [value,decoded]

def _leaves(value,depth=0):
    if depth>32:raise ValueError('JSON body nesting exceeds32')
    if isinstance(value,dict):
        for child in value.values():yield from _leaves(child,depth+1)
    elif isinstance(value,list):
        for child in value:yield from _leaves(child,depth+1)
    else:yield value

def _feature_row(row):
    if not isinstance(row,dict):raise TypeError('A request/payload object is required')
    if row.get('input_unit')=='payload':
        if not isinstance(row.get('payload'),str):raise ValueError('Payload must be a string')
        return 'payload'
    if any(not isinstance(row.get(k),str) for k in ('method','url','body')):raise ValueError('HTTP method/url/body must be strings')
    return 'http'

def values_for_audit(row):
    """Individual literal/derived values used by the feature branch.

    Metadata keys on a data-admission row are ignored. This exact function is
    also used for weak-payload exclusion against all protected HTTP role values.
    JSON '+' is preserved; query/form '+' uses parse_qsl form semantics.
    """
    unit=_feature_row(row)
    if unit=='payload':return _value_views(row['payload'])
    values=[];parsed=urlsplit(row['url'])
    for _,value in parse_qsl(parsed.query,keep_blank_values=True,max_num_fields=MAX_FIELDS):
        values.extend(_value_views(value))
    # Keep path-contained mechanisms in the strong branch without deciding a
    # label: punctuation or parent traversal is a purely syntactic criterion.
    raw_path=parsed.path
    for path in (raw_path,_decoded(raw_path)):
        for segment in path.split('/'):
            if segment and ('..' in segment or re.search(r'[^\w.\-]',segment,flags=re.UNICODE)):
                values.extend(_value_views(segment))
    body=row['body']
    if body:
        try:obj=json.loads(body)
        except (ValueError,RecursionError):obj=None;is_json=False
        else:is_json=True
        if is_json:
            for value in _leaves(obj):values.extend(_value_views(value))
        else:
            # Headers are unavailable. Treat only a complete key=value list as
            # a form; otherwise retain the opaque body unchanged.
            form=None
            if re.match(r'^[^&=\s]+=.*',body,flags=re.DOTALL):
                try:
                    form=parse_qsl(body,keep_blank_values=True,strict_parsing=True,max_num_fields=MAX_FIELDS)
                    if not form or any(not k for k,_ in form):form=None
                except ValueError:form=None
            if form is None:values.extend(_value_views(body))
            else:
                for _,value in form:values.extend(_value_views(value))
    # Identical raw/decoded path passes must not count as repeated evidence.
    return list(dict.fromkeys(v for v in values if v!=''))

def extract_values(row):return values_for_audit(row)

def extract_views(row):
    unit=_feature_row(row)
    if unit=='payload':return {'values':'\n'.join(values_for_audit(row)),'path':'','method':''}
    path=_decoded(urlsplit(row['url']).path).lower()
    path=re.sub(r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}','~uuid~',path)
    path=re.sub(r'\d+','~n~',path)
    return {'values':'\n'.join(values_for_audit(row)),'path':path,'method':row['method'].upper()}

def parse_feature_input(text):
    if not isinstance(text,str):raise TypeError('Features expect JSON strings')
    try:row=json.loads(text)
    except ValueError as exc:raise ValueError('Feature input must be explicit JSON, not an untyped payload') from exc
    if not isinstance(row,dict):raise ValueError('Feature input must be an object')
    expected={'input_unit','payload'} if row.get('input_unit')=='payload' else {'method','url','body'}
    if set(row)!=expected:raise ValueError('Feature input has unexpected fields')
    _feature_row(row)
    return row

class Features:
    def _fit_branch(self,texts,maximum):
        vectorizer=TfidfVectorizer(analyzer='char',ngram_range=(2,5),min_df=2,max_features=maximum,
            lowercase=True,sublinear_tf=True,norm='l2',dtype=np.float32)
        try:matrix=vectorizer.fit_transform(texts).tocsr()
        except ValueError as exc:
            if 'empty vocabulary' not in str(exc) and 'After pruning' not in str(exc):raise
            return None,sparse.csr_matrix((len(texts),0),dtype=np.float32)
        return vectorizer,matrix

    @staticmethod
    def _method_matrix(views):
        rr=[];cc=[]
        for i,row in enumerate(views):
            if row['method']:
                rr.append(i);cc.append(METHODS.index(row['method']) if row['method'] in METHODS else METHODS.index('OTHER'))
        return sparse.csr_matrix((np.full(len(rr),.025,dtype=np.float32),(rr,cc)),shape=(len(views),len(METHODS)))

    def _assemble(self,values,path,views):
        return sparse.hstack([values,path*np.float32(.15),self._method_matrix(views)],format='csr',dtype=np.float32)

    def fit_transform(self,texts):
        views=[extract_views(parse_feature_input(t)) for t in texts]
        self.values_vectorizer,values=self._fit_branch([v['values'] for v in views],34000)
        self.path_vectorizer,path=self._fit_branch([v['path'] for v in views],6000)
        self.vectorizer=self.values_vectorizer
        self.value_dimension=values.shape[1];self.path_dimension=path.shape[1]
        matrix=self._assemble(values,path,views)
        return matrix,matrix

    def transform(self,texts):
        views=[extract_views(parse_feature_input(t)) for t in texts]
        def branch(vectorizer,field,dimension):
            return vectorizer.transform([v[field] for v in views]).tocsr() if vectorizer is not None else sparse.csr_matrix((len(views),dimension),dtype=np.float32)
        matrix=self._assemble(branch(self.values_vectorizer,'values',self.value_dimension),
                              branch(self.path_vectorizer,'path',self.path_dimension),views)
        return matrix,matrix
