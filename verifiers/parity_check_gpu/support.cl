// One lane fixes the first P positions. Reduce each possible remaining
// column modulo their span. Two nonzero residues are dependent precisely
// when normalizing their first nonzero coordinates gives the same vector.
inline void reduce_column(int col, int used, __global const uchar *h,
                          __private const uchar *basis, __private const int *piv,
                          __constant const uchar *sub, __constant const uchar *mul,
                          __private uchar *v) {
    for (int i=0; i<R; ++i) v[i]=h[col*R+i];
    for (int j=0; j<used; ++j) {
        uchar a=v[piv[j]];
        if (a) for (int i=0; i<R; ++i)
            v[i]=sub[v[i]*Q+mul[a*Q+basis[j*R+i]]];
    }
}

inline int normalize(__private uchar *v, __constant const uchar *mul,
                     __constant const uchar *inverse) {
    int p=0;
    while (p<R && !v[p]) ++p;
    if (p<R) {
        uchar a=inverse[v[p]];
        for (int i=p; i<R; ++i) v[i]=mul[a*Q+v[i]];
    }
    return p;
}

__kernel void pairs(__global const uchar *prefix, __global const uchar *h,
                    __constant const uchar *sub, __constant const uchar *mul,
                    __constant const uchar *inverse, __global uint *counts,
                    __global int *bad) {
    size_t lane=get_global_id(0);
    uchar basis[(P+1)*R], v[R], other[R];
    int piv[P+1];
    ulong keys[END];
    int start=0;
    counts[lane]=0;
    bad[lane]=-1;
    for (int j=0; j<P; ++j) {
        int col=prefix[lane*P+j];
        start=col+1;
        reduce_column(col,j,h,basis,piv,sub,mul,v);
        piv[j]=normalize(v,mul,inverse);
        if (piv[j]==R) {
            // Prefix alone is dependent. Complete it with any two suffixes.
            bad[lane]=(prefix[lane*P+P-1]+1)*END+prefix[lane*P+P-1]+2;
            return;
        }
        for (int i=0; i<R; ++i) basis[j*R+i]=v[i];
    }
    uint checked=0;
    for (int col=start; col<END; ++col) {
        reduce_column(col,P,h,basis,piv,sub,mul,v);
        if (normalize(v,mul,inverse)==R) {
            bad[lane]=(col==start ? col+1 : start)*END+col;
            return;
        }
        // Hash is only a filter. Compare the entire normalized vector on hits.
        ulong key=0;
        for (int i=0; i<R; ++i) key=key*131UL+v[i];
        for (int prev=start; prev<col; ++prev) {
            if (keys[prev]!=key) continue;
            reduce_column(prev,P,h,basis,piv,sub,mul,other);
            normalize(other,mul,inverse);
            int i=0;
            while (i<R && other[i]==v[i]) ++i;
            if (i==R) {
                bad[lane]=prev*END+col;
                return;
            }
        }
        keys[col]=key;
        checked+=col-start;
    }
    counts[lane]=checked;
}
