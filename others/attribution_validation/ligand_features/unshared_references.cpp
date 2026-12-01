// SHAP's installed independent-tree implementation, retaining each one-row reference result.
#include <Python.h>
#include <vector>
#include <memory>
#include "tree_shap.h"
extern "C" void reference_shap(const int trees, const int width, const int depth, const int features,
        const int references, const int workers, const int *left, const int *right,
        const int *defaults, const int *splits, const double *threshold, const double *values,
        const double *target, const double *ref, double *output) {
    std::vector<float> weights((depth+1)*(depth+1),0);
    for (int n=1;n<=depth;n++)
        for (int m=0;m<n;m++) weights[n+depth*m]=1.0/(n*bin_coeff(n-1,m));
    #pragma omp parallel num_threads(workers)
    {
        std::vector<Node> nodes(width);
        std::vector<float> positive(width), negative(width);
        std::vector<short> hist(features);
        std::vector<int> stack(depth+2);
        std::unique_ptr<bool[]> missing(new bool[features]{});
        #pragma omp for schedule(dynamic,1)
        for (int start=0; start<references; start+=96) {
            int end=std::min(start+96,references);
            for (int t=0;t<trees;t++) {
                int base=t*width;
                nodes[0].pnode=0;
                for (int n=0;n<width;n++) {
                    int i=base+n;
                    Node &v=nodes[n];
                    v.cl=left[i]; v.cr=right[i]; v.cd=defaults[i];
                    v.feat=splits[i]; v.thres=threshold[i]; v.value=values[i];
                    if (v.cl>=0) {
                        nodes[v.cl].pnode=n; nodes[v.cr].pnode=n;
                        nodes[v.cl].pfeat=v.feat; nodes[v.cr].pfeat=v.feat;
                    }
                }
                for (int r=start;r<end;r++)
                    tree_shap_indep(depth,features,width,target,missing.get(),ref+r*features,
                        missing.get(),output+r*(features+1),positive.data(),negative.data(),
                        hist.data(),weights.data(),stack.data(),nodes.data());
            }
        }
    }
}
