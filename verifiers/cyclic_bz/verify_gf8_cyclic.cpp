// Local distance-threshold checker for GF(8) cyclic codes of length <= 128.
// Build with g++ -O3 -std=c++17 -pthread. Input: mask n floor generator (low coefficient first).
// Output lines: mask  status  weight-or-lower-bound  word-or-dash.
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#define GF8_X86_SIMD
#endif

using Row = std::vector<int>;
using Matrix = std::vector<Row>;

constexpr int polynomial_product(int x, int y) {
    int product = 0;
    while (y) {
        if (y & 1) product ^= x;
        x <<= 1;
        if (x & 8) x ^= 11;  // z^3 + z + 1
        y >>= 1;
    }
    return product;
}
constexpr auto field_products() {
    std::array<std::array<int,8>,8> table{};
    for (int i=0;i<8;++i) for (int j=0;j<8;++j) table[i][j]=polynomial_product(i,j);
    return table;
}
constexpr auto products=field_products();
inline int multiply(int x,int y) { return products[x][y]; }

struct Word {
    std::array<std::array<uint64_t, 2>, 3> bits{};
    Word operator^(const Word& other) const {
        Word result;
        for (int b = 0; b < 3; ++b)
            for (int j = 0; j < 2; ++j)
                result.bits[b][j] = bits[b][j] ^ other.bits[b][j];
        return result;
    }
    int weight() const {
        int w = 0;
        for (int j = 0; j < 2; ++j)
            w += __builtin_popcountll(bits[0][j] | bits[1][j] | bits[2][j]);
        return w;
    }
    std::string digits(int n) const {
        std::string s(n, '0');
        for (int i = 0; i < n; ++i)
            for (int b = 0; b < 3; ++b)
                s[i] += ((bits[b][i / 64] >> (i % 64)) & 1) << b;
        return s;
    }
};

using Multiples = std::vector<std::array<Word, 8>>;

Matrix systematic_basis(Matrix m, const Row& columns, Row* pivots = nullptr) {
    int k = int(m.size()), n = k ? int(m.front().size()) : 0, rank = 0;
    for (int c : columns) {
        int p = rank;
        while (p < k && m[p][c] == 0) ++p;
        if (p == k) continue;
        if (pivots) pivots->push_back(c);
        std::swap(m[p], m[rank]);
        int inv = 1;
        while (multiply(inv, m[rank][c]) != 1) ++inv;
        for (auto& x : m[rank]) x = multiply(inv, x);
        for (int i = 0; i < k; ++i) {
            if (i == rank || !m[i][c]) continue;
            int a = m[i][c];
            for (int j = 0; j < n; ++j) m[i][j] ^= multiply(a, m[rank][j]);
        }
        if (++rank == k) break;
    }
    m.resize(rank);
    return m;
}

Multiples multiples(const Matrix& m) {
    int k = int(m.size());
    Multiples out(k);
    for (int i = 0; i < k; ++i)
        for (int a = 1; a < 8; ++a)
            for (int j = 0; j < int(m[i].size()); ++j) {
                int x = multiply(a, m[i][j]);
                for (int b = 0; b < 3; ++b)
                    if ((x >> b) & 1) out[i][a].bits[b][j/64] |= uint64_t(1) << (j%64);
            }
    return out;
}

// Normalize the first nonzero coefficient to one; scalar multiples have equal weight.
bool search(const Multiples& rows, int start, int left, bool first,
            const Word& prefix, int floor, Word& witness, const std::atomic<bool>* stop=nullptr) {
    if (left>=4 && stop && stop->load(std::memory_order_relaxed)) return false;
    for (int i = start; i <= int(rows.size()) - left; ++i) {
        for (int a = 1; a <= (first ? 1 : 7); ++a) {
            Word w = prefix ^ rows[i][a];
            if (left == 1) {
                if (w.weight() <= floor) { witness = w; return true; }
            } else if (search(rows, i+1, left-1, false, w, floor, witness,stop)) return true;
        }
    }
    return false;
}

// For a word with s nonzero pivot coordinates, only the parity part must be
// counted, against floor-s. In the two length-73 searches it occupies <=64 bits.
struct Parity {
    uint64_t x{}, y{}, z{};
    Parity operator^(Parity p) const { return {x ^ p.x, y ^ p.y, z ^ p.z}; }
};

struct TailTable {
    std::vector<uint64_t> x, y, z;
    std::vector<int> offsets;
    int last_minimum=0;

    void recover(int hit,Row& coefficients) const {
        int i=int(std::upper_bound(offsets.begin(),offsets.end(),hit)-offsets.begin())-1;
        int offset=hit-offsets[i];
        int j=std::max(i+1,last_minimum)+offset/49;
        coefficients[i]=1+offset%49/7; coefficients[j]=1+offset%7;
    }
};

using Scan = int (*)(const TailTable&, int, Parity, int);

int scan_scalar(const TailTable& t, int i, Parity p, int cap) {
    for (; i < int(t.x.size()); ++i) {
        uint64_t occupied = (t.x[i]^p.x) | (t.y[i]^p.y) | (t.z[i]^p.z);
        if (__builtin_popcountll(occupied) <= cap) return i;
    }
    return -1;
}

#ifdef GF8_X86_SIMD
__attribute__((target("avx512f,avx512vpopcntdq")))
int scan_avx512(const TailTable& t, int i, Parity p, int cap) {
    const auto x = _mm512_set1_epi64(p.x), y = _mm512_set1_epi64(p.y), z = _mm512_set1_epi64(p.z);
    const auto limit = _mm512_set1_epi64(cap);
    for (; i+8 <= int(t.x.size()); i+=8) {
        auto a = _mm512_xor_si512(x, _mm512_loadu_si512(t.x.data()+i));
        auto b = _mm512_xor_si512(y, _mm512_loadu_si512(t.y.data()+i));
        auto c = _mm512_xor_si512(z, _mm512_loadu_si512(t.z.data()+i));
        auto occupied = _mm512_ternarylogic_epi64(a,b,c,0xfe); // a | b | c
        unsigned match = _mm512_cmple_epu64_mask(_mm512_popcnt_epi64(occupied),limit);
        if (match) return i + __builtin_ctz(match);
    }
    return scan_scalar(t,i,p,cap);
}

__attribute__((target("avx2")))
int scan_avx2(const TailTable& t, int i, Parity p, int cap) {
    const auto x = _mm256_set1_epi64x(p.x), y = _mm256_set1_epi64x(p.y), z = _mm256_set1_epi64x(p.z);
    const auto nibbles = _mm256_set1_epi8(15);
    const auto lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4));
    const auto limit = _mm256_set1_epi64x(cap+1);
    for (; i+4 <= int(t.x.size()); i+=4) {
        auto a = _mm256_xor_si256(x,_mm256_loadu_si256(reinterpret_cast<const __m256i*>(t.x.data()+i)));
        auto b = _mm256_xor_si256(y,_mm256_loadu_si256(reinterpret_cast<const __m256i*>(t.y.data()+i)));
        auto c = _mm256_xor_si256(z,_mm256_loadu_si256(reinterpret_cast<const __m256i*>(t.z.data()+i)));
        auto occupied = _mm256_or_si256(_mm256_or_si256(a,b),c);
        auto lo = _mm256_shuffle_epi8(lut,_mm256_and_si256(occupied,nibbles));
        auto hi = _mm256_shuffle_epi8(lut,_mm256_and_si256(_mm256_srli_epi16(occupied,4),nibbles));
        auto counts = _mm256_sad_epu8(_mm256_add_epi8(lo,hi),_mm256_setzero_si256());
        unsigned match = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(limit,counts)));
        if (match) return i + __builtin_ctz(match);
    }
    return scan_scalar(t,i,p,cap);
}
#endif

Scan choose_scan(const std::string& name) {
#ifdef GF8_X86_SIMD
    if ((name=="auto" || name=="avx512") && __builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512vpopcntdq")) return scan_avx512;
    if ((name=="auto" || name=="avx2") && __builtin_cpu_supports("avx2")) return scan_avx2;
#endif
    if (name=="auto" || name=="scalar") return scan_scalar;
    throw std::runtime_error("unknown or unsupported kernel: "+name);
}

class ParitySearch {
    std::vector<std::array<Parity,8>> rows;
    TailTable t;
    Scan scan;
public:
    ParitySearch(const Matrix& basis, const Row& pivots, Scan kernel, bool build_tail=true) : rows(basis.size()), scan(kernel) {
        Row parity;
        for (int j=0; j<int(basis[0].size()); ++j)
            if (std::find(pivots.begin(),pivots.end(),j)==pivots.end()) parity.push_back(j);
        for (int i=0; i<int(rows.size()); ++i) {
            auto& r=rows[i];
            for (size_t j=0; j<parity.size(); ++j) {
                int v=basis[i][parity[j]];
                r[1].x |= uint64_t(v&1)<<j;
                r[1].y |= uint64_t((v>>1)&1)<<j;
                r[1].z |= uint64_t(v>>2)<<j;
            }
            // Multiplication by z shifts the bit planes and reduces z^3 to z+1.
            r[2]={r[1].z,r[1].x^r[1].z,r[1].y};
            r[4]={r[2].z,r[2].x^r[2].z,r[2].y};
            r[3]=r[1]^r[2]; r[5]=r[1]^r[4]; r[6]=r[2]^r[4]; r[7]=r[3]^r[4];
        }
        if (build_tail) set_tail(0);
    }

    void set_tail(int last_minimum,int first_minimum=0) {
        t.last_minimum=last_minimum;
        int size=int(rows.size()),count=0;
        t.offsets.resize(size+1);
        for (int i=0;i<size;++i) {
            t.offsets[i]=count;
            if (i>=first_minimum) count+=49*(size-std::max(i+1,last_minimum));
        }
        t.offsets[size]=count;
        t.x.resize(count); t.y.resize(count); t.z.resize(count);
        // All tails with i >= start form a contiguous suffix. Eight useful
        // weights per AVX-512 load, without fetching row/coefficient metadata.
        int h=0;
        for (int i=first_minimum; i<size; ++i) {
            for (int j=std::max(i+1,last_minimum); j<size; ++j)
                for (int a=1; a<8; ++a)
                    for (int b=1; b<8; ++b) {
                        auto w = rows[i][a] ^ rows[j][b];
                        t.x[h]=w.x; t.y[h]=w.y; t.z[h]=w.z; ++h;
                    }
        }
    }

    Parity pair_prefix(int i,int j,int b) const { return rows[i][1] ^ rows[j][b]; }

    bool prefix_search(const Row& minimum, int level, int start, Parity prefix, int cap,
                       Row& coefficients) const {
        start=std::max(start,minimum[level]);
        int left=int(minimum.size())-level;
        if (left==2 && level>0) {
            int hit=scan(t,t.offsets[start],prefix,cap);
            if (hit<0) return false;
            t.recover(hit,coefficients);
            return true;
        }
        for (int i=start; i<=int(rows.size())-left; ++i) {
            for (int a=1; a<=(level==0 ? 1 : 7); ++a) {
                auto current=prefix^rows[i][a];
                bool found=left==1 ? __builtin_popcountll(current.x|current.y|current.z)<=cap
                    : prefix_search(minimum,level+1,i+1,current,cap,coefficients);
                if (found) { coefficients[i]=a; return true; }
            }
        }
        return false;
    }

    bool finish(int start, int left, Parity p, int cap, Row& coeff, const std::atomic<bool>& stop) const {
        if (left==2) {
            int hit = scan(t,t.offsets[start],p,cap);
            if (hit<0) return false;
            t.recover(hit,coeff);
            return true;
        }
        if (stop.load(std::memory_order_relaxed)) return false;
        for (int i=start; i<=int(rows.size())-left; ++i)
            for (int a=1; a<8; ++a)
                if (finish(i+1,left-1,p^rows[i][a],cap,coeff,stop)) {
                    coeff[i]=a;
                    return true;
                }
        return false;
    }
};

// Each job owns one normalized first row, a second row and its coefficient.
// Dynamic dispatch balances the larger subtrees at the front of the basis.
bool parallel_search(const Multiples& rows, const ParitySearch* parity, int s,
                     int floor, int threads, Word& answer) {
    if (s<4) return search(rows,0,s,true,Word{},floor,answer);
    struct Job { int i,j,b; };
    std::vector<Job> jobs;
    int k = int(rows.size());
    for (int i=0; i<=k-s; ++i)
        for (int j=i+1; j<=k-s+1; ++j)
            for (int b=1; b<8; ++b) jobs.push_back({i,j,b});
    std::atomic<size_t> next{0};
    std::atomic<bool> stop{false};
    auto worker = [&] {
        Row coeff(k);
        while (!stop.load(std::memory_order_relaxed)) {
            size_t index = next.fetch_add(1,std::memory_order_relaxed);
            if (index>=jobs.size()) break;
            auto [i,j,b] = jobs[index];
            Word w = rows[i][1] ^ rows[j][b];
            if (parity) {
                if (!parity->finish(j+1,s-2,parity->pair_prefix(i,j,b),floor-s,coeff,stop)) continue;
                for (int h=j+1; h<k; ++h) w = w ^ rows[h][coeff[h]];
            } else if (!search(rows,j+1,s-2,false,w,floor,w,&stop)) continue;
            if (!stop.exchange(true)) answer=w;
            break;
        }
    };
    std::vector<std::thread> pool;
    try {
        for (int i=1; i<std::min<int>(threads,jobs.size()); ++i) pool.emplace_back(worker);
    } catch (...) {
        stop.store(true);
        for (auto& th:pool) th.join();
        throw;
    }
    worker();
    for (auto& th:pool) th.join();
    return stop.load();
}

// For an order-three coordinate multiplier i -> 8i, the trace c+c^8+c^64
// is in the same cyclic code. Its image has small dimension for length 73.
bool trace_witness(const Matrix& m, const Row& cols, int floor, Word& witness) {
    int n = int(cols.size());
    if (512 % n != 1 || 8 % n == 1) return false;
    Matrix trace(m.size(),Row(n));
    for (size_t i = 0; i < m.size(); ++i)
        for (int j = 0; j < n; ++j) {
            trace[i][j] ^= m[i][j];
            trace[i][(8*j)%n] ^= m[i][j];
            trace[i][(64*j)%n] ^= m[i][j];
        }
    auto basis = systematic_basis(trace,cols);
    if (basis.empty() || basis.size() > 8) return false;
    auto rows = multiples(basis);
    for (int s = 1; s <= int(rows.size()); ++s)
        if (search(rows,0,s,true,Word{},floor,witness)) return true;
    return false;
}

// After all consecutive k-windows with <s nonzeros have been searched, any
// surviving word of weight w <= floor has window counts s+e[i], e[i]>=0,
// with sum(e)=k*w-n*s. When the sum is tiny we can enumerate the possible
// supports and test code membership by rank instead of enumerating field values.
class WindowSupports {
    const Matrix& basis;
    int n,k,s,weight;
    Row excess,relative;

    bool test(Word& witness) {
        // If b[i] is a support bit, b[i+k]-b[i]=e[i+1]-e[i]. Coprimality
        // makes stepping by k visit all n coordinates. The nonconstant binary
        // support, if it exists, is therefore determined up to its unique offset.
        int j=0, lo=0, hi=0, sum=0;
        relative[0]=0;
        for (int h=1; h<n; ++h) {
            int next=(j+k)%n;
            relative[next]=relative[j]+excess[(j+1)%n]-excess[j];
            lo=std::min(lo,relative[next]); hi=std::max(hi,relative[next]);
            if (hi-lo>1) return false;
            sum+=relative[next];
            j=next;
        }
        if (hi==lo || sum-n*lo!=weight) return false;
        Row columns;
        for (int i=0;i<n;++i) if (relative[i]==lo) columns.push_back(i);
        int zeros=int(columns.size());
        for (int i=0;i<n;++i) if (relative[i]!=lo) columns.push_back(i);
        Row pivots;
        auto rr=systematic_basis(basis,columns,&pivots);
        // Complement columns were pivoted first. A pivot in the support
        // identifies a nonzero row which is zero everywhere on the complement.
        if (zeros>=k && relative[pivots.back()]==lo) return false;
        auto& row=rr.back();
        for (int i=0;i<n;++i)
            for (int b=0;b<3;++b)
                if (row[i]&(1<<b)) witness.bits[b][i/64] |= uint64_t(1)<<(i%64);
        return true;
    }
    bool distribute(int start,int left,Word& witness) {
        if (left==0) return test(witness);
        for (int i=start;i<n;++i) {
            ++excess[i];
            if (distribute(i,left-1,witness)) return true;
            --excess[i];
        }
        return false;
    }
public:
    WindowSupports(const Matrix& m,int depth,int floor)
        : basis(m), n(int(m[0].size())), k(int(m.size())), s(depth),
          weight(floor), excess(n), relative(n) {}
    bool applicable() const {
        int surplus=k*weight-n*s;
        return s>=5 && n<=96 && std::gcd(k,n)==1 && surplus>=0 && surplus<=5 &&
               (n*s+k-1)/k==weight;
    }
    bool find(Word& witness) {
        int surplus=k*weight-n*s;
        // For zero surplus every support bit would be equal. Otherwise
        // some window has positive excess; cyclically rotate that window to 0.
        if (!surplus) return false;
        excess[0]=1;
        return distribute(0,surplus-1,witness);
    }
};

// Rotate after a maximum of n*(prefix weight) - floor*(prefix length).
// If total weight <= floor the rotated word then satisfies the bound at
// EVERY prefix, including those wrapping around the end of the word.
void prefix_patterns(int pos,int weight,unsigned pattern,int width,int n,int floor,
                     std::vector<unsigned>& patterns) {
    if (pos==width) { patterns.push_back(pattern); return; }
    prefix_patterns(pos+1,weight,pattern,width,n,floor,patterns);
    if ((weight+1)*n<=(pos+1)*floor)
        prefix_patterns(pos+1,weight+1,pattern|(1u<<pos),width,n,floor,patterns);
}

bool search_pattern(const Matrix& m,int width,unsigned pattern,int floor,Scan scan,
                    const std::atomic<bool>& stop,Word& witness) {
    int n=int(m.front().size()), initial_weight=__builtin_popcount(pattern);
    // The first k columns are systematic. Deleting a row therefore shortens
    // exactly on its pivot without eliminating the same zero columns again.
    Matrix active;
    Row pivots,order;
    for (int i=0;i<int(m.size());++i) {
        if (i<width && !(pattern&(1u<<i))) pivots.push_back(i);
        else active.push_back(m[i]);
    }
    if (active.empty()) return false;
    int fixed=int(pivots.size());
    for (int i=width;i<n;++i) order.push_back(i);
    auto basis=systematic_basis(std::move(active),order,&pivots);
    if (int(pivots.size())!=int(m.size())) throw std::logic_error("insufficient suffix rank");
    auto first=pivots.begin()+fixed;
    ParitySearch searcher(basis,pivots,scan,false);
    Row minimum,coefficients(basis.size());
    // Non-pivot symbols beyond the initial pattern can only increase a
    // prefix weight. Ignoring those symbols here is a safe relaxation.
    for (int s=1;s<=int(basis.size());++s) {
        if (stop.load(std::memory_order_relaxed)) return false;
        int last_position=((initial_weight+s)*n+floor-1)/floor-1;
        auto allowed=std::lower_bound(first,pivots.end(),last_position);
        if (allowed==pivots.end()) break;
        minimum.push_back(int(allowed-first));
        if (s>=3) searcher.set_tail(minimum.back(),minimum[s-2]);
        if (searcher.prefix_search(minimum,0,0,{},floor-s,coefficients)) {
            auto mult=multiples(basis);
            for (int i=0;i<int(basis.size());++i) witness=witness^mult[i][coefficients[i]];
            return true;
        }
    }
    return false;
}

// A wide prefix can have millions of legal supports. Generate its final
// decisions inside each worker so memory usage depends only on the split.
bool finish_prefix(const Matrix& basis,int pos,int weight,unsigned pattern,int width,
                   int n,int floor,Scan scan,const std::atomic<bool>& stop,Word& w) {
    if (stop.load(std::memory_order_relaxed)) return false;
    if (pos==width) return search_pattern(basis,width,pattern,floor,scan,stop,w);
    if (finish_prefix(basis,pos+1,weight,pattern,width,n,floor,scan,stop,w)) return true;
    return (weight+1)*n<=(pos+1)*floor &&
           finish_prefix(basis,pos+1,weight+1,pattern|(1u<<pos),width,n,floor,scan,stop,w);
}

bool prefix_proof(const Matrix& m,int width,int floor,int threads,Scan scan,Word& witness) {
    int n=int(m.front().size()),k=int(m.size());
    if (width<1 || width>31 || width>k || n-width<k || n-k>64 || floor<=0)
        throw std::runtime_error("unsupported prefix width or code dimensions");
    Row order(n), pivots;
    std::iota(order.begin(),order.end(),0);
    auto initial_basis=systematic_basis(m,order,&pivots);
    if (int(pivots.size())!=k || pivots.back()!=k-1)
        throw std::logic_error("first k cyclic coordinates must form an information set");
    std::vector<unsigned> patterns;
    int split=width>24 ? 16 : width;
    prefix_patterns(0,0,0,split,n,floor,patterns);
    std::atomic<size_t> next{0};
    std::atomic<bool> stop{false};
    auto worker=[&] {
        Word w;
        while (!stop.load(std::memory_order_relaxed)) {
            auto j=next.fetch_add(1,std::memory_order_relaxed);
            if (j>=patterns.size()) return;
            auto pattern=patterns[j];
            if (finish_prefix(initial_basis,split,__builtin_popcount(pattern),pattern,width,n,floor,scan,stop,w)) {
                if (!stop.exchange(true)) witness=w;
                return;
            }
        }
    };
    std::vector<std::thread> pool;
    try { for (int i=1;i<std::min<int>(threads,patterns.size());++i) pool.emplace_back(worker); }
    catch (...) { stop.store(true); for (auto& t:pool) t.join(); throw; }
    worker();
    for (auto& t:pool) t.join();
    return stop.load();
}

void check(const std::string& mask, int n, int floor, const std::string& poly,
           int depth, int rounds, int threads, Scan scan,int prefix_width=0) {
    int k = n + 1 - int(poly.size());
    if (n < 1 || n > 128 || k < 1 || k > n || floor < 0 || floor >= n ||
        poly.back() != '1' || poly.find_first_not_of("01234567") != std::string::npos)
        throw std::runtime_error("invalid generator or dimensions");
    Row g;
    for (char c : poly) g.push_back(c-'0');
    Row rem(n+1); rem[0] = rem[n] = 1;
    for (int i = k; i >= 0; --i) {
        int a = rem[i+g.size()-1];
        for (size_t j = 0; j < g.size(); ++j) rem[i+j] ^= multiply(a,g[j]);
    }
    if (std::any_of(rem.begin(),rem.end(),[](int a){return a!=0;}))
        throw std::runtime_error("generator must divide x^n-1");
    Matrix m(k, Row(n));
    for (int i = 0; i < k; ++i) std::copy(g.begin(),g.end(),m[i].begin()+i);
    Row cols(n); std::iota(cols.begin(),cols.end(),0);
    std::mt19937 rng(20261206);
    Word w;
    if (trace_witness(m,cols,floor,w)) {
        std::cout << mask << " witness " << w.weight() << ' ' << w.digits(n) << std::endl;
        return;
    }
    if (prefix_width) {
        if (prefix_proof(m,prefix_width,floor,threads,scan,w)) {
            if (w.weight()<1 || w.weight()>floor) throw std::logic_error("invalid prefix witness");
            std::cout << mask << " witness " << w.weight() << ' ' << w.digits(n) << std::endl;
        } else std::cout << mask << " proven " << floor+1 << " -" << std::endl;
        return;
    }
    // For any information set of size k, the average intersection with a word's
    // support over all cyclic shifts is k*weight/n. One shift attains <= average.
    int required = k * floor / n, max_depth = std::min(depth, required);
    for (int t = 0; t < rounds; ++t) {
        if (t) std::shuffle(cols.begin(),cols.end(),rng);
        Row pivots;
        auto basis = systematic_basis(m,cols,&pivots);
        auto rows = multiples(basis);
        if (int(rows.size()) != k) throw std::runtime_error("rank mismatch");
        std::optional<ParitySearch> parity;
        if (max_depth>=4 && n-k<=64) parity.emplace(basis,pivots,scan);
        for (int s = 1; s <= max_depth; ++s) {
            bool hit;
            if (t==0 && s==required && s>=5) {
                WindowSupports supports(basis,s,floor);
                hit = supports.applicable() ? supports.find(w)
                    : parallel_search(rows,parity ? &*parity : nullptr,s,floor,threads,w);
            } else {
                hit = parallel_search(rows,parity ? &*parity : nullptr,s,floor,threads,w);
            }
            if (hit) {
                if (w.weight()<=0 || w.weight()>floor) throw std::logic_error("invalid search witness");
                std::cout << mask << " witness " << w.weight() << ' ' << w.digits(n) << std::endl;
                return;
            }
        }
        if (max_depth == required) break;
    }
    int lower = std::min(floor + 1, (n * (max_depth+1) + k-1) / k);
    std::cout << mask << (lower > floor ? " proven " : " unresolved ") << lower << " -" << std::endl;
}

int main(int argc, char** argv) {
    try {
        if (argc < 3 || argc > 6) throw std::runtime_error("usage: verify_gf8_cyclic depth rounds [threads [auto|scalar|avx2|avx512 [exact-prefix-width]]] < generators.txt");
        int depth = std::stoi(argv[1]), rounds = std::stoi(argv[2]);
        int threads = argc>=4 ? std::stoi(argv[3]) : 1;
        Scan scan = choose_scan(argc>=5 ? argv[4] : "auto");
        int width=argc==6 ? std::stoi(argv[5]) : 0;
        if (depth < 1 || rounds < 1 || threads < 1) throw std::runtime_error("depth, rounds, threads must be positive");
        std::string mask, poly;
        int n, floor;
        while (std::cin >> mask >> n >> floor >> poly) check(mask,n,floor,poly,depth,rounds,threads,scan,width);
        if (!std::cin.eof()) throw std::runtime_error("malformed input");
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
