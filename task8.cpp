#include <iostream>
#include <vector>
#include <chrono>
#include <fstream>
#include <omp.h>

using namespace std;
using namespace chrono;

int main() {
    vector<int> threads={1,2,4,8,16};
    ofstream out("task8_results.csv");
    out<<"Threads,False,Flush\n";

    for(int t:threads){
        omp_set_num_threads(t);
        volatile int flag=0;

        auto a=high_resolution_clock::now();
#pragma omp parallel
        {
            if(omp_get_thread_num()==0){
                for(volatile int i=0;i<50000000;++i);
                flag=1;
            } else {
                while(flag==0);
            }
        }
        auto b=high_resolution_clock::now();
        double tf=duration_cast<microseconds>(b-a).count()/1000.0;

        flag=0;
        a=high_resolution_clock::now();
#pragma omp parallel
        {
            if(omp_get_thread_num()==0){
                for(volatile int i=0;i<50000000;++i);
#pragma omp flush(flag)
                flag=1;
            } else {
                int local=0;
                while(local==0){
#pragma omp flush(flag)
                    local=flag;
                }
            }
        }
        b=high_resolution_clock::now();
        double ts=duration_cast<microseconds>(b-a).count()/1000.0;

        out<<t<<","<<tf<<","<<ts<<"\n";
    }
}