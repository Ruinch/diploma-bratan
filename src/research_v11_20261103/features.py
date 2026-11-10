"""Append bounded short-value coverage to the unchanged, fitted V9 prefix.

This is a lossy classifier representation, not a semantic HTTP interpreter.
Published labels, provenance, responses and review answers are never features.
"""
import json,re,zlib
from urllib.parse import urlsplit
import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize
from src.research_v9_20261103.features import (
    Features as ParentFeatures,values_for_audit,extract_views,parse_feature_input)

SHORT_DIMENSION=384
STRUCTURAL_NAMES=('no_values','length1','length2','length3_7','length8_31',
    'length32_127','length128_plus','integer','decimal','alphabetic','punctuation',
    'whitespace','percent_escape','json_body','form_body','opaque_body','empty_body',
    'query_present','path_present','multiple_values')

def auxiliary(row):
    values=values_for_audit(row); short=set(); flags=set()
    if not values:flags.add(0)
    for value in values:
        n=len(value)
        if n==1:
            flags.add(1)
            # Case folding can expand a character; hash that expansion together.
            v=value.lower()
            short.add(ord(v) if len(v)==1 and ord(v)<128 else 128+zlib.crc32(v.encode('utf8'))%256)
        if n:flags.add(2 if n==2 else 3 if 3<=n<=7 else 4 if 8<=n<=31 else 5 if 32<=n<=127 else 6 if n>=128 else 1)
        if re.fullmatch(r'[+-]?\d+',value):flags.add(7)
        if re.fullmatch(r'[+-]?(?:\d+\.\d*|\d*\.\d+)',value):flags.add(8)
        if value.isalpha():flags.add(9)
        if any(not c.isalnum() and not c.isspace() for c in value):flags.add(10)
        if any(c.isspace() for c in value):flags.add(11)
        if re.search(r'%[0-9A-Fa-f]{2}',value):flags.add(12)
    if row.get('input_unit')!='payload':
        body=row['body']; parsed=urlsplit(row['url'])
        if not body:flags.add(16)
        else:
            try:json.loads(body)
            except (ValueError,RecursionError):
                # Context flag is syntactic; the trusted values extractor still
                # determines whether an actual complete form can be parsed.
                flags.add(14 if re.match(r'^[^&=\s]+=.*',body,re.DOTALL) else 15)
            else:flags.add(13)
        if parsed.query:flags.add(17)
        if parsed.path:flags.add(18)
    if len(values)>1:flags.add(19)
    return short,flags,values

class Features:
    short_dimension=SHORT_DIMENSION
    structural_dimension=len(STRUCTURAL_NAMES)
    def __init__(self,base=None):self.base=base
    def _extra(self,rows):
        sr=[];sc=[];fr=[];fc=[]
        for i,row in enumerate(rows):
            short,flags,_=auxiliary(row)
            for c in sorted(short):sr.append(i);sc.append(c)
            for c in sorted(flags):fr.append(i);fc.append(c)
        a=sparse.csr_matrix((np.ones(len(sr),dtype=np.float32),(sr,sc)),shape=(len(rows),self.short_dimension))
        b=sparse.csr_matrix((np.ones(len(fr),dtype=np.float32),(fr,fc)),shape=(len(rows),self.structural_dimension))
        return normalize(a,norm='l2',copy=False)*np.float32(.35),normalize(b,norm='l2',copy=False)*np.float32(.10)
    def _bind(self,matrix):
        self.parent_dimension=matrix.shape[1];self.value_dimension=self.base.value_dimension
        self.path_dimension=self.base.path_dimension;self.vectorizer=self.base.vectorizer
        self.single_char_slice=slice(self.parent_dimension,self.parent_dimension+self.short_dimension)
        self.structural_slice=slice(self.single_char_slice.stop,self.single_char_slice.stop+self.structural_dimension)
    def fit_transform(self,texts):
        if self.base is None:
            self.base=ParentFeatures();parent,_=self.base.fit_transform(texts)
        else:parent,_=self.base.transform(texts)
        self._bind(parent)
        rows=[parse_feature_input(t) for t in texts];a,b=self._extra(rows)
        result=sparse.hstack([parent,a,b],format='csr',dtype=np.float32)
        return result,result
    def transform(self,texts):
        parent,_=self.base.transform(texts)
        if not hasattr(self,'parent_dimension'):self._bind(parent)
        if parent.shape[1]!=self.parent_dimension:raise ValueError('Parent dimension changed')
        rows=[parse_feature_input(t) for t in texts];a,b=self._extra(rows)
        result=sparse.hstack([parent,a,b],format='csr',dtype=np.float32)
        return result,result
    def diagnostics(self,texts):
        matrix,_=self.transform(texts);out=[]
        for i,t in enumerate(texts):
            row=parse_feature_input(t);short,_,_=auxiliary(row)
            out.append({'value_features_nnz':int(matrix[i,:self.value_dimension].nnz),
                'single_char_features_nnz':int(matrix[i,self.single_char_slice].nnz),
                'structural_features_nnz':int(matrix[i,self.structural_slice].nnz),
                'has_single_char_values':bool(short),'input_unit':'payload' if row.get('input_unit')=='payload' else 'http',
                'coverage_note':'Syntactic feature coverage only; not semantic understanding or probability of correctness.'})
        return out
