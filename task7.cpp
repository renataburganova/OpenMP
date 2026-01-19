#include <iostream>
#include <vector>
#include <chrono>
#include <fstream>
#include <omp.h>

using namespace std;
using namespace chrono;

int main() {
    vector<int> threads={1,2,4,8,16};
    ofstream out("task7_results.csv");
    out<<"Threads,Single,Master\n";

    for(int t:threads){
        omp_set_num_threads(t);

        auto a=high_resolution_clock::now();
#pragma omp parallel
        {
#pragma omp single
            for(volatile int i=0;i<50000000;++i);
        }
        auto b=high_resolution_clock::now();
        double ts=duration_cast<microseconds>(b-a).count()/1000.0;

        a=high_resolution_clock::now();
#pragma omp parallel
        {
#pragma omp master
            for(volatile int i=0;i<50000000;++i);
        }
        b=high_resolution_clock::now();
        double tm=duration_cast<microseconds>(b-a).count()/1000.0;

        out<<t<<","<<ts<<","<<tm<<"\n";
    }
}