// Exact row rankings and cross-molecule order counts for finite IEEE scores.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

using u64 = std::uint64_t;
using u32 = std::uint32_t;
static inline bool on(const std::uint8_t* packed, int j) {
    return (packed[j >> 3] & (128u >> (j & 7))) != 0;
}

template<class F>
void molecules(const F* data, const std::uint8_t* packed, int rows, int p, int common,
               int threads, double* out) {
    std::vector<int> fixed(p);
    std::iota(fixed.begin(), fixed.end(), 0);
    if (common)
        std::sort(fixed.begin(), fixed.end(), [=](int a, int b){return data[a] > data[b];});
    #pragma omp parallel num_threads(threads)
    {
        std::vector<int> order(p);
        #pragma omp for schedule(static)
        for (int i=0; i<rows; ++i) {
            const F* s = common ? data : data+std::size_t(i)*p;
            const auto* truth = packed+std::size_t(i)*(p/8);
            if (!common) {
                std::iota(order.begin(), order.end(), 0);
                std::sort(order.begin(), order.end(), [s](int a, int b){return s[a] > s[b];});
            }
            const auto& idx = common ? fixed : order;
            int npos=0;
            for (int j=0; j<p/8; ++j) npos+=__builtin_popcount(truth[j]);
            const int nneg=p-npos;
            int pos_before=0;
            double doubled_wins=0, ap_sum=0, hits=0;
            bool perfect=true;
            for (int first=0; first<p && pos_before<npos;) {
                int end=first+1;
                while (end<p && s[idx[end]]==s[idx[first]]) ++end;
                int pos=0;
                for (int t=first; t<end; ++t) pos+=on(truth,idx[t]);
                int tied=end-first, neg=tied-pos;
                if (pos) {
                    int higher_neg=first-pos_before;
                    doubled_wins += double(pos)*(2*(nneg-higher_neg-neg)+neg);
                    ap_sum += double(pos)*(pos_before+pos)/end;
                    hits += double(pos)*std::min(std::max(npos-first,0),tied)/tied;
                    if (higher_neg || neg) perfect=false;
                }
                pos_before+=pos;
                first=end;
            }
            double na=std::numeric_limits<double>::quiet_NaN();
            double* dest=out+4*i;
            dest[0]=(npos && nneg)?doubled_wins/(2.*npos*nneg):na;
            dest[1]=npos?ap_sum/npos:0.;
            dest[2]=npos?hits/npos:na;
            dest[3]=(npos && nneg)?double(perfect):na;
        }
    }
}

extern "C" {
void rows32(const float* s,const std::uint8_t* x,int n,int b,int c,int h,double* o){molecules(s,x,n,b,c,h,o);}
void rows64(const double* s,const std::uint8_t* x,int n,int b,int c,int h,double* o){molecules(s,x,n,b,c,h,o);}
}
