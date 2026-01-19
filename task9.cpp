#include <iostream>
#include <vector>
#include <chrono>
#include <fstream>
#include <omp.h>

using namespace std;
using namespace chrono;

static const long long ITER=200000000;

struct A{long long v;};
struct B{long long v;char p[64-sizeof(long long)];};
struct alignas(64) C{long long v;};

template<typename T>
double run(int t){
    vector<T> c(t);
    for(int i=0;i<t;++i) c[i].v=0;
    omp_set_num_threads(t);
    auto a=high_resolution_clock::now();
#pragma omp parallel
    {
        int id=omp_get_thread_num();
        for(long long i=0;i<ITER;++i) c[id].v++;
    }
    auto b=high_resolution_clock::now();
    return duration_cast<microseconds>(b-a).count()/1000.0;
}

int main(){
    vector<int> threads={1,2,4,8,16};
    ofstream out("task9_results.csv");
    out<<"Threads,False,Padding,Aligned\n";

    for(int t:threads){
        double f=run<A>(t);
        double p=run<B>(t);
        double a=run<C>(t);
        out<<t<<","<<f<<","<<p<<","<<a<<"\n";
    }
}