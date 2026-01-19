#include <iostream>
#include <vector>
#include <random>
#include <chrono>
#include <fstream>
#include <omp.h>

using namespace std;
using namespace chrono;

vector<int> gen(size_t n) {
    vector<int> v(n);
    mt19937 g(123);
    uniform_int_distribution<> d(0,100);
    for(size_t i=0;i<n;++i) v[i]=d(g);
    return v;
}

int seq(const vector<int>& v) {
    int c=0;
    for(int x:v) if(x%2==0) c++;
    return c;
}

int atomicv(const vector<int>& v) {
    int c=0;
    #pragma omp parallel for
    for(size_t i=0;i<v.size();++i)
        if(v[i]%2==0)
            #pragma omp atomic
            c++;
    return c;
}

int criticalv(const vector<int>& v) {
    int c=0;
    #pragma omp parallel
    {
        int lc=0;
        #pragma omp for
        for(size_t i=0;i<v.size();++i) if(v[i]%2==0) lc++;
        #pragma omp critical
        c+=lc;
    }
    return c;
}

int reductionv(const vector<int>& v) {
    int c=0;
    #pragma omp parallel for reduction(+:c)
    for(size_t i=0;i<v.size();++i) if(v[i]%2==0) c++;
    return c;
}

int main() {
    vector<size_t> sizes={10000,100000,1000000,10000000};
    vector<int> threads={1,2,4,8,16};
    ofstream out("task5_results.csv");
    out<<"Size,Threads,Seq,Atomic,Critical,Reduction\n";

    for(auto s:sizes){
        auto v=gen(s);
        int ref=seq(v);
        for(int t:threads){
            omp_set_num_threads(t);

            auto a=high_resolution_clock::now();
            seq(v);
            auto b=high_resolution_clock::now();
            double ts=duration_cast<microseconds>(b-a).count()/1000.0;

            a=high_resolution_clock::now();
            int r1=atomicv(v);
            b=high_resolution_clock::now();
            double t1=duration_cast<microseconds>(b-a).count()/1000.0;

            a=high_resolution_clock::now();
            int r2=criticalv(v);
            b=high_resolution_clock::now();
            double t2=duration_cast<microseconds>(b-a).count()/1000.0;

            a=high_resolution_clock::now();
            int r3=reductionv(v);
            b=high_resolution_clock::now();
            double t3=duration_cast<microseconds>(b-a).count()/1000.0;

            if(ref!=r1||ref!=r2||ref!=r3) exit(1);
            out<<s<<","<<t<<","<<ts<<","<<t1<<","<<t2<<","<<t3<<"\n";
        }
    }
}