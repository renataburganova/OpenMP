#include <iostream>
#include <vector>
#include <chrono>
#include <fstream>
#include <omp.h>

using namespace std;
using namespace chrono;

void work(long long n) {
    volatile double x=0;
    for(long long i=0;i<n;++i) x+=i*0.0000001;
}

int main() {
    vector<long long> loads={1000000,5000000,10000000};
    vector<int> threads={1,2,4,8,16};
    ofstream out("task4_results.csv");
    out<<"Load,Threads,Static,Dynamic,Guided\n";

    for(auto l:loads){
        for(int t:threads){
            omp_set_num_threads(t);

            auto a=high_resolution_clock::now();
#pragma omp parallel for schedule(static)
            for(int i=0;i<t*4;++i) work(l);
            auto b=high_resolution_clock::now();
            double ts=duration_cast<microseconds>(b-a).count()/1000.0;

            a=high_resolution_clock::now();
#pragma omp parallel for schedule(dynamic,1)
            for(int i=0;i<t*4;++i) work(l);
            b=high_resolution_clock::now();
            double td=duration_cast<microseconds>(b-a).count()/1000.0;

            a=high_resolution_clock::now();
#pragma omp parallel for schedule(guided)
            for(int i=0;i<t*4;++i) work(l);
            b=high_resolution_clock::now();
            double tg=duration_cast<microseconds>(b-a).count()/1000.0;

            out<<l<<","<<t<<","<<ts<<","<<td<<","<<tg<<"\n";
        }
    }
}