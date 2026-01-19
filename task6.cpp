#include <iostream>
#include <vector>
#include <random>
#include <chrono>
#include <fstream>
#include <omp.h>

using namespace std;
using namespace chrono;

vector<double> gen(size_t n) {
    vector<double> v(n);
    mt19937 g(123);
    uniform_real_distribution<> d(0,1);
    for(size_t i=0;i<n;++i) v[i]=d(g);
    return v;
}

double seq(const vector<double>& v) {
    double s=0;
    for(double x:v) s+=x;
    return s;
}

double nowaitv(const vector<double>& v) {
    double s=0;
#pragma omp parallel
    {
        double ls=0;
#pragma omp for nowait
        for(size_t i=0;i<v.size();++i) ls+=v[i];
#pragma omp atomic
        s+=ls;
    }
    return s;
}

double barrier(const vector<double>& v) {
    double s=0;
#pragma omp parallel
    {
        double ls=0;
#pragma omp for
        for(size_t i=0;i<v.size();++i) ls+=v[i];
#pragma omp barrier
#pragma omp atomic
        s+=ls;
    }
    return s;
}

int main() {
    vector<size_t> sizes={10000,100000,1000000,10000000};
    vector<int> threads={1,2,4,8,16};

    ofstream out("task6_results.csv");
    out<<"Size,Threads,Seq,Nowait,Barrier\n";

    for(auto s:sizes){
        auto v=gen(s);
        double ref=seq(v);

        for(int t:threads){
            omp_set_num_threads(t);

            auto a=high_resolution_clock::now();
            seq(v);
            auto b=high_resolution_clock::now();
            double ts=duration_cast<microseconds>(b-a).count()/1000.0;

            a=high_resolution_clock::now();
            double r1=nowaitv(v);
            b=high_resolution_clock::now();
            double t1=duration_cast<microseconds>(b-a).count()/1000.0;

            a=high_resolution_clock::now();
            double r2=barrier(v);
            b=high_resolution_clock::now();
            double t2=duration_cast<microseconds>(b-a).count()/1000.0;

            out<<s<<","<<t<<","<<ts<<","<<t1<<","<<t2<<"\n";
        }
    }

    out.close();
    return 0;
}