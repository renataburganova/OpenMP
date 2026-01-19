#include <iostream>
#include <vector>
#include <random>
#include <chrono>
#include <fstream>
#include <omp.h>
#include <cmath>

using namespace std;
using namespace chrono;

template<typename F>
double measure(F f, int threads) {
    omp_set_num_threads(threads);
    auto s = high_resolution_clock::now();
    f();
    auto e = high_resolution_clock::now();
    return duration_cast<microseconds>(e - s).count() / 1000.0;
}

vector<double> gen(size_t n) {
    vector<double> v(n);
    mt19937 g(123);
    uniform_real_distribution<> d(-1000, 1000);
    for (size_t i = 0; i < n; ++i) v[i] = d(g);
    return v;
}

pair<double,double> seq(const vector<double>& v) {
    double mn = v[0], mx = v[0];
    for (size_t i = 1; i < v.size(); ++i) {
        mn = min(mn, v[i]);
        mx = max(mx, v[i]);
    }
    return {mn, mx};
}

pair<double,double> par_no_red(const vector<double>& v) {
    double mn = v[0], mx = v[0];
    #pragma omp parallel
    {
        double lmn = v[0], lmx = v[0];
        #pragma omp for
        for (size_t i = 0; i < v.size(); ++i) {
            lmn = min(lmn, v[i]);
            lmx = max(lmx, v[i]);
        }
        #pragma omp critical
        {
            mn = min(mn, lmn);
            mx = max(mx, lmx);
        }
    }
    return {mn, mx};
}

pair<double,double> par_red(const vector<double>& v) {
    double mn = v[0], mx = v[0];
    #pragma omp parallel for reduction(min:mn) reduction(max:mx)
    for (size_t i = 0; i < v.size(); ++i) {
        mn = min(mn, v[i]);
        mx = max(mx, v[i]);
    }
    return {mn, mx};
}

int main() {
    vector<size_t> sizes = {1000,10000,100000,1000000,10000000};
    vector<int> threads = {1,2,4,8,16};
    ofstream out("task1_results.csv");
    out << "Size,Threads,Seq,NoRed,Red\n";

    for (auto s : sizes) {
        auto v = gen(s);
        auto r = seq(v);
        for (int t : threads) {
            double ts = measure([&]{ seq(v); },1);
            double tn = measure([&]{ par_no_red(v); },t);
            double tr = measure([&]{ par_red(v); },t);
            auto a = par_no_red(v);
            auto b = par_red(v);
            if (abs(r.first-a.first)>1e-9||abs(r.second-a.second)>1e-9) exit(1);
            if (abs(r.first-b.first)>1e-9||abs(r.second-b.second)>1e-9) exit(1);
            out << s << "," << t << "," << ts << "," << tn << "," << tr << "\n";
        }
    }
}