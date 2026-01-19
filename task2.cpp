#include <iostream>
#include <vector>
#include <random>
#include <chrono>
#include <fstream>
#include <omp.h>
#include <cmath>

using namespace std;
using namespace chrono;

vector<double> gen(size_t n) {
    vector<double> v(n);
    mt19937 g(123);
    uniform_real_distribution<> d(-1,1);
    for (size_t i=0;i<n;++i) v[i]=d(g);
    return v;
}

double seq(const vector<double>& a,const vector<double>& b) {
    double s=0;
    for(size_t i=0;i<a.size();++i) s+=a[i]*b[i];
    return s;
}

double red(const vector<double>& a,const vector<double>& b) {
    double s=0;
    #pragma omp parallel for reduction(+:s)
    for(size_t i=0;i<a.size();++i) s+=a[i]*b[i];
    return s;
}

double norev(const vector<double>& a,const vector<double>& b) {
    double s=0;
    #pragma omp parallel
    {
        double ls=0;
        #pragma omp for
        for(size_t i=0;i<a.size();++i) ls+=a[i]*b[i];
        #pragma omp critical
        s+=ls;
    }
    return s;
}

int main() {
    vector<size_t> sizes={1000,10000,100000,1000000,10000000};
    vector<int> threads={1,2,4,8,16};

    ofstream out("task2_results.csv");
    out<<"Size,Threads,Seq,Red,NoRed\n";

    for(auto s:sizes){
        auto a=gen(s);
        auto b=gen(s);
        double ref=seq(a,b);

        for(int t:threads){
            omp_set_num_threads(t);

            auto ts=high_resolution_clock::now();
            seq(a,b);
            auto te=high_resolution_clock::now();
            double t1=duration_cast<microseconds>(te-ts).count()/1000.0;

            ts=high_resolution_clock::now();
            double r2=red(a,b);
            te=high_resolution_clock::now();
            double t2=duration_cast<microseconds>(te-ts).count()/1000.0;

            ts=high_resolution_clock::now();
            double r3=norev(a,b);
            te=high_resolution_clock::now();
            double t3=duration_cast<microseconds>(te-ts).count()/1000.0;

            out<<s<<","<<t<<","<<t1<<","<<t2<<","<<t3<<"\n";
        }
    }

    out.close();
    return 0;
}
