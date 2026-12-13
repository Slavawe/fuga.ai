// Проверка селективного SSM (mamba_scan_sel.cu) против конечных разностей.
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <vector>

extern "C" int mamba_sel_forward_cuda(const float *, const float *, const float *,
                                     const float *, const float *, float *, float *,
                                     int, int, int, int);
extern "C" int mamba_sel_backward_cuda(const float *, const float *, const float *,
                                      const float *, const float *, const float *,
                                      const float *, float *, float *, float *,
                                      float *, float *, int, int, int, int);

int main() {
    int B = 1, L = 12, D = 5, S = 8;
    srand(17);
    auto rnd = [] { return (double)rand() / RAND_MAX * 0.2 - 0.1; };
    std::vector<double> x(B * L * D), a(D * S), bt(L * S), ct(L * S), dtv(L * D), dy(B * L * D);
    for (auto &v : x) v = rnd();
    for (auto &v : a) v = -std::fabs(rnd()) - 0.05;
    for (auto &v : bt) v = rnd();
    for (auto &v : ct) v = rnd();
    for (auto &v : dtv) v = rnd();
    for (auto &v : dy) v = rnd();
    auto loss = [&](const std::vector<double> &xx, const std::vector<double> &aa,
                    const std::vector<double> &bb, const std::vector<double> &cc,
                    const std::vector<double> &dd) {
        double tot = 0.0;
        std::vector<double> h(D * S, 0.0);
        for (int t = 0; t < L; ++t) {
            for (int d = 0; d < D; ++d) {
                double dt = std::log1p(std::exp(dd[t * D + d]));
                double y = 0.0;
                for (int s = 0; s < S; ++s) {
                    double A = -std::exp(aa[d * S + s]);
                    h[d * S + s] += dt * (A * h[d * S + s] + bb[t * S + s] * xx[t * D + d]);
                    y += cc[t * S + s] * h[d * S + s];
                }
                tot += dy[t * D + d] * y;
            }
        }
        return tot;
    };
    auto to_f = [](const std::vector<double> &v) { return std::vector<float>(v.begin(), v.end()); };
    std::vector<float> fx = to_f(x), fa = to_f(a), fb = to_f(bt), fc = to_f(ct), fd = to_f(dtv), fdy = to_f(dy);
    std::vector<float> h(D * S, 0.0f), y(B * L * D);
    int rc = mamba_sel_forward_cuda(fx.data(), fa.data(), fb.data(), fc.data(), fd.data(),
                                   h.data(), y.data(), B, L, D, S);
    std::vector<float> ckpt(B * L * D * S, 0.0f);
    {
        std::vector<float> hh(D * S, 0.0f);
        for (int t = 0; t < L; ++t) {
            for (int d = 0; d < D; ++d) {
                float dt = log1pf(expf(fd[t * D + d]));
                for (int s = 0; s < S; ++s) {
                    ckpt[(t * D + d) * S + s] = hh[d * S + s];
                    float A = -std::exp(fa[d * S + s]);
                    hh[d * S + s] += dt * (A * hh[d * S + s] + fb[t * S + s] * fx[t * D + d]);
                }
            }
        }
    }
    std::vector<float> dx(B * L * D), da(D * S), dbt(L * S), dct(L * S), ddtv(L * D);
    rc |= mamba_sel_backward_cuda(fx.data(), fa.data(), fb.data(), fc.data(), fd.data(), fdy.data(),
                                 ckpt.data(), dx.data(), da.data(), dbt.data(), dct.data(),
                                 ddtv.data(), B, L, D, S);
    printf("rc=%d\n", rc);
    const double e = 1e-3;
    auto finite = [&](int which, int i) {
        auto X = x, A = a, Bb = bt, Cc = ct, Dd = dtv;
        (which == 0 ? X : which == 1 ? A : which == 2 ? Bb : which == 3 ? Cc : Dd)[i] += e;
        double lp = loss(X, A, Bb, Cc, Dd);
        X = x; A = a; Bb = bt; Cc = ct; Dd = dtv;
        (which == 0 ? X : which == 1 ? A : which == 2 ? Bb : which == 3 ? Cc : Dd)[i] -= e;
        double lm = loss(X, A, Bb, Cc, Dd);
        return (lp - lm) / (2 * e);
    };
    double wx = 0, wa = 0, wb = 0, wc = 0, wd = 0;
    for (int i = 0; i < (int)x.size(); ++i) wx = fmax(wx, fabs(finite(0, i) - dx[i]));
    for (int i = 0; i < (int)a.size(); ++i) wa = fmax(wa, fabs(finite(1, i) - da[i]));
    for (int i = 0; i < (int)bt.size(); ++i) wb = fmax(wb, fabs(finite(2, i) - dbt[i]));
    for (int i = 0; i < (int)ct.size(); ++i) wc = fmax(wc, fabs(finite(3, i) - dct[i]));
    for (int i = 0; i < (int)dtv.size(); ++i) wd = fmax(wd, fabs(finite(4, i) - ddtv[i]));
    printf("max|diff| FD: x %.3e  a %.3e  b %.3e  c %.3e  delta %.3e\n", wx, wa, wb, wc, wd);
    bool ok = rc == 0 && wx < 1e-3 && wa < 1e-3 && wb < 1e-3 && wc < 1e-3 && wd < 1e-3;
    printf("%s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
