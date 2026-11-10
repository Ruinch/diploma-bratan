"""Order-invariant value bag; preserves contents within each individual value.

Sorting values fixes arbitrary cross-value adjacency changes. Cross-value
ngrams still exist between sorted neighbours. JSON array positions and field
names are discarded: this is explicitly lossy, not full request semantics.
"""
import numpy as np
from scipy import sparse
from src.research_v9_20261103.features import (Features as V9Features,
    values_for_audit,extract_views,parse_feature_input)
from src.research_v11_20261103.features import Features as V11Features

class CanonicalParent(V9Features):
    @classmethod
    def from_fitted(cls,base):
        obj=cls();obj.__dict__.update(base.__dict__)
        return obj
    @staticmethod
    def views(texts):
        views=[]
        for text in texts:
            row=parse_feature_input(text);v=extract_views(row)
            v['values']='\n'.join(sorted(values_for_audit(row)))
            views.append(v)
        return views
    def fit_transform(self,texts):
        views=self.views(texts)
        self.values_vectorizer,values=self._fit_branch([v['values'] for v in views],34000)
        self.path_vectorizer,path=self._fit_branch([v['path'] for v in views],6000)
        self.vectorizer=self.values_vectorizer;self.value_dimension=values.shape[1];self.path_dimension=path.shape[1]
        result=self._assemble(values,path,views);return result,result
    def transform(self,texts):
        views=self.views(texts)
        def branch(vectorizer,field,dimension):
            return vectorizer.transform([v[field] for v in views]).tocsr() if vectorizer is not None else sparse.csr_matrix((len(views),dimension),dtype=np.float32)
        result=self._assemble(branch(self.values_vectorizer,'values',self.value_dimension),branch(self.path_vectorizer,'path',self.path_dimension),views)
        return result,result

class Features(V11Features):
    def __init__(self,base=None):
        super().__init__(None if base is None else CanonicalParent.from_fitted(base))
    def fit_transform(self,texts):
        if self.base is None:
            self.base=CanonicalParent();parent,_=self.base.fit_transform(texts)
            self._bind(parent)
            rows=[parse_feature_input(t) for t in texts];a,b=self._extra(rows)
            result=sparse.hstack([parent,a,b],format='csr',dtype=np.float32);return result,result
        return super().fit_transform(texts)
