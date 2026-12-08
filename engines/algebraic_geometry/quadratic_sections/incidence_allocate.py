"""Bind and cross-check the bounded native projective allocation search."""
import ctypes as ct
from itertools import combinations_with_replacement

import numpy as np


class Allocator:
    def __init__(self,path,nodes):
        self.lib=ct.CDLL(str(path.resolve()))
        self.run=self.lib.allocate_projective
        u8=np.ctypeslib.ndpointer(dtype=np.uint8,flags="C_CONTIGUOUS")
        i32=np.ctypeslib.ndpointer(dtype=np.int32,flags="C_CONTIGUOUS")
        self.run.argtypes=[ct.c_int,ct.c_int,u8,i32,ct.c_uint64,i32,ct.POINTER(ct.c_uint64)]
        self.run.restype=ct.c_int
        self.rect=getattr(self.lib,"allocate_columns",None)
        if self.rect is not None:
            self.rect.argtypes=[ct.c_int,*self.run.argtypes]
            self.rect.restype=ct.c_int
        self.nodes=nodes
        self.hits={}

    def solve(self,hits,c,t,d):
        key=id(hits)
        if key not in self.hits:
            self.hits[key]=hits,np.ascontiguousarray(hits,dtype=np.uint8)
        inc=self.hits[key][1]
        rows,cols=inc.shape
        assert rows==len(c)
        x=np.zeros(cols,dtype=np.int32)
        caps=np.ascontiguousarray(t+c-d,dtype=np.int32)
        visited=ct.c_uint64(0)
        if rows==cols:
            status=self.run(cols,t,inc,caps,self.nodes,x,ct.byref(visited))
        else:
            if self.rect is None:
                raise ValueError("Rebuild the allocator to enable rectangular incidence matrices")
            status=self.rect(cols,rows,t,inc,caps,self.nodes,x,ct.byref(visited))
        if status==1:
            assert x.sum()==t and (x>=0).all() and np.min(c+hits@x)>=d
            return x,"witness",visited.value
        assert status in (0,-1)
        return None,"excluded" if status==0 else "node_limit",visited.value

    def control(self,points):
        rng=np.random.default_rng(99176)
        for q,r in ((2,4),(3,3),(4,2)):
            hits=points(q,r)[1]
            for t in (1,2,3):
                c=rng.integers(3,7,len(hits))
                best=max(int((c+hits[:,cols].sum(axis=1)).min()) for cols in combinations_with_replacement(range(len(hits)),t))
                for goal in (best,best+1):
                    x,status,_=self.solve(hits,c,t,goal)
                    assert (x is not None)==(goal==best) and status!="node_limit"
