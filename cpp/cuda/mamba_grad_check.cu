// Проверка градиентов mamba_scan_backward.cu против конечных разностей.
// Эталон - тот же прямой проход в float64 на CPU; сравниваются с допуском.
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <vector>

extern "C" int mamba_scan_backward_cuda(
    const float *x, const float *a, const float *b_param, const float *c_param,
    const float *delta, const float *dy, float *dx, float *da, float *db,
    float *dc, float *ddelta, float *ckpt, int L, int D, int S);

// float64-референс прямого прохода: loss = Σ_t Σ_d dy[t,d]·y[t,d]
static double ref_loss(const std::vector<double> &x, const std::vector<double> &a,
                       const std::vector<double> &bp, const std::vector<double> &cp,
                       const std::vector<double> &delta, const std::vector<double> &dy,
                       int L, int D, int S) {
    double loss = 0.0;
    std::vector<double> h(D * S, 0.0);
    for (int t = 0; t < L; ++t) {
        for (int d = 0; d < D; ++d) {
            double dt = 1.0 / (1.0 + std::exp(-delta[d]));
            double y = 0.0;
            for (int s = 0; s < S; ++s) {
                double A = -std::exp(a[d * S + s]);
                h[d * S + s] += dt * (A * h[d * S + s] + bp[d * S + s] * x[t * D + d]);
                y += cp[d * S + s] * h[d * S + s];
            }
            loss += dy[t * D + d] * y;
        }
    }
    return loss;
}

int main() {
    int L = 16, D = 8, S = 4;
    srand(11);
    auto rnd = [] { return (double)rand() / RAND_MAX * 0.4 - 0.2; };
    std::vector<double> x(L * D), a(D * S), bp(D * S), cp(D * S), delta(D), dy(L * D);
    for (auto &v : x) v = rnd();
    for (auto &v : a) v = -std::fabs(rnd()) - 0.05;
    for (auto &v : bp) v = rnd();
    for (auto &v : cp) v = rnd();
    for (auto &v : delta) v = rnd();
    for (auto &v : dy) v = rnd();
    auto to_f = [](const std::vector<double> &v) {
        return std::vector<float>(v.begin(), v.end());
    };
    std::vector<float> fx = to_f(x), fa = to_f(a), fb = to_f(bp), fc = to_f(cp), fd = to_f(delta), fdy = to_f(dy);
    std::vector<float> dx(x.size()), da(a.size()), db(bp.size()), dc(cp.size()), ddelta(D);
    int n_ckpt = (L + 63) / 64 + 1;
    std::vector<float> ckpt(n_ckpt * D * S);
    int rc = mamba_scan_backward_cuda(fx.data(), fa.data(), fb.data(), fc.data(), fd.data(),
                                     fdy.data(), dx.data(), da.data(), db.data(), dc.data(),
                                     ddelta.data(), ckpt.data(), L, D, S);
    printf("rc=%d\n", rc);
    // конечные разности по параметрам (a, b, c, delta)
    auto fd_param = [&](const std::vector<double> &base, size_t i, int which) {
        const double e = 1e-5;
        std::vector<double> m = base, q = base;
        m[i] += e;
        q[i] -= e;
        auto loss_of = [&](const std::vector<double> &mm) {
            return ref_loss(x, which == 0 ? mm : a, which == 1 ? mm : bp,
                            which == 2 ? mm : cp, which == 3 ? mm : delta, dy, L, D, S);
        };
        return (loss_of(m) - loss_of(q)) / (2 * e);
    };
    double worst = 0.0;
    const char *worst_name = "";
    auto track = [&](double e, const char *nm) {
        if (e > worst) { worst = e; worst_name = nm; }
    };
    for (size_t i = 0; i < a.size(); ++i) track(fabs(fd_param(a, i, 0) - da[i]), "a");
    for (size_t i = 0; i < bp.size(); ++i) track(fabs(fd_param(bp, i, 1) - db[i]), "b");
    for (size_t i = 0; i < cp.size(); ++i) track(fabs(fd_param(cp, i, 2) - dc[i]), "c");
    for (size_t i = 0; i < delta.size(); ++i) track(fabs(fd_param(delta, i, 3) - ddelta[i]), "delta");
    double worst_x = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        std::vector<double> m = x, p = x;
        m[i] += 1e-5; p[i] -= 1e-5;
        double num = (ref_loss(m, a, bp, cp, delta, dy, L, D, S) -
                      ref_loss(p, a, bp, cp, delta, dy, L, D, S)) / 2e-5;
        worst_x = fmax(worst_x, fabs(num - dx[i]));
    }
    printf("max|diff|: x %.3e, параметры %.3e (%s)\n", worst_x, worst, worst_name);
    printf("  отн. параметры: a %.3e  b %.3e  c %.3e  delta %.3e\n",
           fabs((double)da[0] - fd_param(a, 0, 0)) / fmax(1e-30, fabs(fd_param(a, 0, 0))),
           fabs((double)db[0] - fd_param(bp, 0, 1)) / fmax(1e-30, fabs(fd_param(bp, 0, 1))),
           fabs((double)dc[0] - fd_param(cp, 0, 2)) / fmax(1e-30, fabs(fd_param(cp, 0, 2))),
           fabs((double)ddelta[0] - fd_param(delta, 0, 3)) / fmax(1e-30, fabs(fd_param(delta, 0, 3))));
    for (int i = 0; i < 4; ++i) printf("  %s: got % .6e  fd % .6e\n", i == 0 ? "a" : i == 1 ? "b" : i == 2 ? "c" : "delta",
                                        i == 0 ? (double)da[0] : i == 1 ? (double)db[0] : i == 2 ? (double)dc[0] : (double)ddelta[0],
                                        i == 0 ? fd_param(a, 0, 0) : i == 1 ? fd_param(bp, 0, 1) : i == 2 ? fd_param(cp, 0, 2) : fd_param(delta, 0, 3));
    bool ok = rc == 0 && worst_x <= 1e-3 && worst <= 1e-3;
    printf("%s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
