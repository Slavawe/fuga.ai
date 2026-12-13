// Мини-бенчмарк mamba_scan.cu: сверка с последовательным CPU-проходом и время.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <chrono>

extern "C" int mamba_scan_cuda(const float *x, const float *a, const float *b_param,
                              const float *c_param, const float *delta,
                              float *h_out, float *y,
                              int B, int L, int D, int S);

static void reference(const std::vector<float> &x, const std::vector<float> &a,
                      const std::vector<float> &bp, const std::vector<float> &cp,
                      const std::vector<float> &delta,
                      std::vector<float> &h_out, std::vector<float> &y,
                      int B, int L, int D, int S) {
    for (int bi = 0; bi < B; ++bi) {
        for (int d = 0; d < D; ++d) {
            float dt = 1.0f / (1.0f + expf(-delta[d]));
            for (int s = 0; s < S; ++s) {
                float A = -expf(a[d * S + s]);
                float Bv = bp[d * S + s];
                float C = cp[d * S + s];
                float h = 0.0f;
                for (int t = 0; t < L; ++t) {
                    float xt = x[(bi * L + t) * D + d];
                    h = h + dt * (A * h + Bv * xt);
                    y[(bi * L + t) * D + d] += C * h;
                }
                h_out[(bi * D + d) * S + s] = h;
            }
        }
    }
}

int main() {
    const int B = 8, L = 4096, D = 64, S = 16;
    size_t nx = (size_t)B * L * D, np = (size_t)D * S;
    std::vector<float> x(nx), a(np), bp(np), cp(np), delta(D);
    srand(7);
    auto rnd = [] { return (float)rand() / RAND_MAX * 0.2f - 0.1f; };
    for (auto &v : x) v = rnd();
    for (int i = 0; i < np; ++i) { a[i] = -fabsf(rnd()) - 0.01f; bp[i] = rnd(); cp[i] = rnd(); }
    for (int i = 0; i < D; ++i) delta[i] = rnd();

    std::vector<float> h_ref(B * D * S, 0.0f), y_ref(nx, 0.0f);
    reference(x, a, bp, cp, delta, h_ref, y_ref, B, L, D, S);

    float *dx, *da, *db, *dc, *dd, *dh, *dy;
    cudaMalloc(&dx, nx * 4); cudaMalloc(&da, np * 4); cudaMalloc(&db, np * 4);
    cudaMalloc(&dc, np * 4); cudaMalloc(&dd, D * 4); cudaMalloc(&dh, B * D * S * 4);
    cudaMalloc(&dy, nx * 4);
    cudaMemcpy(dx, x.data(), nx * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(da, a.data(), np * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(db, bp.data(), np * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dc, cp.data(), np * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dd, delta.data(), D * 4, cudaMemcpyHostToDevice);
    std::vector<float> h_gpu(B * D * S), y_gpu(nx);

    auto t0 = std::chrono::high_resolution_clock::now();
    int rc = mamba_scan_cuda(dx, da, db, dc, dd, dh, dy, B, L, D, S);
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    cudaMemcpy(h_gpu.data(), dh, h_gpu.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(y_gpu.data(), dy, nx * 4, cudaMemcpyDeviceToHost);

    double max_y = 0.0, max_h = 0.0, scale = 0.0;
    for (size_t i = 0; i < nx; ++i) {
        max_y = fmax(max_y, fabs((double)y_gpu[i] - y_ref[i]));
        scale = fmax(scale, fabs((double)y_ref[i]));
    }
    for (size_t i = 0; i < h_gpu.size(); ++i) max_h = fmax(max_h, fabs((double)h_gpu[i] - h_ref[i]));
    printf("mamba_scan rc=%d  B=%d L=%d D=%d S=%d\n", rc, B, L, D, S);
    printf("y: max|diff|=%.3e (масштаб %.3e), h: max|diff|=%.3e\n", max_y, scale, max_h);
    printf("время scan: %.3f мс\n", ms);
    bool ok = rc == 0 && max_y <= 1e-4 * fmax(1.0, scale) && max_h <= 1e-4;
    printf("%s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
