/* fuga_cuda: C ABI GPU-контура (Стадия 7).
 * Контракт (docs/ABI_CONTRACT.md):
 *   - владелец памяти: вызывающий (Python); арена VRAM - резидента, выделяется
 *     один раз в fuga_cuda_init, внутри шагов malloc/free нет
 *   - 64-битные seed/hash: int64_t на границе, static_cast<uint64_t> внутри
 *   - размеры в элементах; плоские указатели float/double/uint64_t
 *   - возврат: 0 = OK, < 0 = ошибка
 */
#ifndef FUGA_CUDA_H
#define FUGA_CUDA_H

#include <cstdint>

#define FUGA_CUDA_OK 0
#define FUGA_CUDA_BAD_ARG -1
#define FUGA_CUDA_NO_GPU -2
#define FUGA_CUDA_CUDA_ERR -3

#ifdef __cplusplus
extern "C" {
#endif

/* Инициализация контекста и резидентной арены. Возвращает 0 или код ошибки.
 * Повторный вызов с другим размером - BAD_ARG. */
int fuga_cuda_init(int64_t arena_bytes);
int fuga_cuda_available(void);
/* Освобождение арены и контекста. */
int fuga_cuda_shutdown(void);
/* Сколько байт арены выдано (для контроля бюджета VRAM). */
int64_t fuga_cuda_arena_bytes(void);
/* Свободно/всего VRAM в байтах (контроль отсутствия роста). */
int fuga_cuda_mem_info(int64_t *free_bytes, int64_t *total_bytes);
/* Копирование в/из арены по смещению. */
int fuga_cuda_upload(int64_t offset_bytes, const void *src, int64_t n_bytes);
int fuga_cuda_download(int64_t offset_bytes, void *dst, int64_t n_bytes);

/* Батчевая проекция OWM: tmp[D] = Σ_k g[k]·P[k,i] (одна строка), и
 * T[d×k] = P·Aᵀ, G = A·T + εI, P -= T·G⁻¹·(A·P) - см. отдельные функции.
 * Проекция всех строк градиента ∇_W (N×D) на P: G_out = G_in · P.
 * A: G_in[N*D], B: P[D*D], C: G_out[N*D] (cuBLAS sgemm). */
int fuga_cuda_project_rows(const float *g_in, int64_t rows, int64_t dim,
                           const float *p, float *g_out);
int fuga_cuda_project_rows_arena(int64_t g_in_off, int64_t rows, int64_t dim,
                                 int64_t p_off, int64_t g_out_off);

/* KAN forward: out[o] = Σ_i Σ_k w[o,i,k]·T_k(tanh(x_i)), t_buf из арены.
 * tbuf_off - смещение scratch-зоны (in*dg1 float). */
int fuga_cuda_kan_forward_arena(int64_t x_off, int64_t w_off, int64_t tbuf_off,
                               int64_t out_off, int64_t in_f, int64_t out_f,
                               int64_t degree);

/* VICReg на GPU: z[n*d], zt[n*d] в арене; cov[d*d], means[d], stds[d],
 * grad[n*d], brk[7] (total, inv, var_hat, var_target, cov_hat, cov_target,
 * mean_std) - в арене. fctrl: [lambda, mu, nu, gamma, eps] (5 float).
 * Возврат: 0 = OK, < 0 = ошибка. */
int fuga_cuda_vicreg_arena(int64_t z_off, int64_t zt_off, int64_t cov_off,
                          int64_t means_off, int64_t stds_off, int64_t grad_off,
                          int64_t brk_off, int64_t zc_off, int64_t pair_off,
                          int64_t n, int64_t d, const float *fctrl);

/* FP64-консолидация OWM: P[d*d] в арене обновляется по k направлениям
 * A[k*d] из арены; G = A·P·Aᵀ + eps·I в FP64, обращение f64, как в
 * vsa_jepa_kan.rs:130 (вырожденный пивот - continue). Возврат: k (число
 * направлений) или < 0. */
int fuga_cuda_owm_consolidate_arena(int64_t p_off, int64_t a_off, int64_t k,
                                   int64_t d, double eps);

/* Сквозной GPU-шаг в арене: VICReg-батч -> проекция градиента на P -> OWM
 * FP64. fctrl: [lambda, mu, nu, gamma, eps, owm_eps]. Возврат: 0 или < 0. */
int fuga_cuda_step_arena(int64_t z_off, int64_t zt_off, int64_t cov_off,
                         int64_t means_off, int64_t stds_off, int64_t grad_off,
                         int64_t grad_proj_off, int64_t brk_off, int64_t pair_off,
                         int64_t p_off, int64_t a_off, int64_t n, int64_t d, int64_t k,
                         const float *fctrl);

/* Mamba SSM scan в арене (mamba_scan.cu): x[B,L,D], a/b/c[D,S], delta[D],
 * h_out[B,D,S], y[B,L,D]. Возврат: 0 или < 0. */
int fuga_cuda_mamba_scan_arena(int64_t x_off, int64_t a_off, int64_t b_off,
                              int64_t c_off, int64_t delta_off, int64_t h_off,
                              int64_t y_off, int64_t B, int64_t L, int64_t D, int64_t S);

/* Один шаг обучения байтовой головы (forward + CE + backward + AdamW) в арене.
 * ctrl (float): [t, lr, beta1, beta2, eps, wd]; loss пишется в loss_off. */
/* dctx[i] = Σ_b grad_logits[b]·W[b,i] (градиент головы к контексту). */
int fuga_cuda_byte_head_dctx_arena(int64_t logits_off, int64_t w_off, int64_t dctx_off,
                                  int64_t dim, int64_t vocab);
int fuga_cuda_byte_head_step_arena(int64_t ctx_off, int64_t w_off, int64_t logits_off,
                                  int64_t m1_off, int64_t m2_off, int64_t loss_off,
                                  int64_t target_off, int64_t ctrl_off, int64_t dim,
                                  int64_t vocab);

/* Обратный скан SSM в арене: x/dy[L*D], a/b/c[D*S], delta[D],
 * grads[L*D + 3*D*S + D] (dx|da|db|dc|ddelta), ckpt - рабочая область. */
int fuga_cuda_mamba_backward_arena(int64_t x_off, int64_t a_off, int64_t b_off,
                                  int64_t c_off, int64_t delta_off, int64_t dy_off,
                                  int64_t grads_off, int64_t ckpt_off,
                                  int64_t L, int64_t D, int64_t S);

/* Один блок Mamba в арене: forward (in_proj -> conv1d+SiLU -> SSM -> gate ->
 * out_proj). ws - рабочая область. Возврат: 0 или < 0. */
int fuga_cuda_mamba_block_arena(int64_t x_off, int64_t w_in_off, int64_t w_conv_off,
                               int64_t w_out_off, int64_t a_off, int64_t b_off,
                               int64_t c_off, int64_t delta_off, int64_t ws_off,
                               int64_t L, int64_t dm, int64_t di, int64_t ds,
                               int64_t dconv);

/* Обратный проход блока Mamba в арене (см. mamba_block_arena). ws_b - scratch. */
int fuga_cuda_mamba_block_backward_arena(int64_t x_off, int64_t w_in_off, int64_t w_conv_off,
                                         int64_t w_out_off, int64_t a_off, int64_t b_off,
                                         int64_t c_off, int64_t delta_off, int64_t dy_off,
                                         int64_t dx_off, int64_t dw_in_off, int64_t dw_conv_off,
                                         int64_t dw_out_off, int64_t da_off, int64_t db_off,
                                         int64_t dc_off, int64_t ddelta_off, int64_t ws_b_off,
                                         int64_t L, int64_t dm, int64_t di, int64_t ds,
                                         int64_t dconv);

/* Копирование внутри арены (device-to-device, синхронно). */
int fuga_cuda_copy_arena(int64_t dst_off, int64_t src_off, int64_t n_bytes);

/* RMSNorm в арене: forward (y, rms) и backward (dx, dgain += ...). */
int fuga_cuda_rmsnorm_forward_arena(int64_t x_off, int64_t gain_off, int64_t y_off,
                                   int64_t rms_off, int64_t L, int64_t d, double eps);
int fuga_cuda_rmsnorm_backward_arena(int64_t dy_off, int64_t x_off, int64_t gain_off,
                                    int64_t rms_off, int64_t dx_off, int64_t dgain_off,
                                    int64_t L, int64_t d);

/* conv1d backward отдельно (диагностика/паритет): d_in[L*C] и dw[C*dconv]
 * копятся от d_out[L*C] и in[L*C], zpre[L*C], w[C*dconv]. Возврат: 0 или < 0. */
int fuga_cuda_conv1d_backward_arena(int64_t d_out_off, int64_t in_off, int64_t zpre_off,
                                   int64_t w_off, int64_t d_in_off, int64_t dw_off,
                                   int64_t L, int64_t C, int64_t dconv);

/* dst += src по n float. */
int fuga_cuda_add_arena(int64_t dst_off, int64_t src_off, int64_t n);

/* AdamW над участком арены; hparams: [lr, beta1, beta2, eps, wd]. */
int fuga_cuda_adamw_arena(int64_t w_off, int64_t grad_off, int64_t m_off, int64_t v_off,
                         int64_t n, int64_t t, const float *hparams);

/* Клиппинг градиента на GPU без PCIe: acc += Σ x² (double), scale =
 * min(1, clip/max(||g||, 1e-12)), затем x *= scale. acc_off - 8 байт double,
 * scale_off - 4 байта float. Возврат: 0 или < 0. */
int fuga_cuda_norm2_arena(int64_t x_off, int64_t n, int64_t acc_off);
int fuga_cuda_clip_scale_arena(int64_t acc_off, double clip, int64_t scale_off);
int fuga_cuda_grad_scale_arena(int64_t x_off, int64_t n, int64_t scale_off);

/* Число выделений памяти, сделанных ветками шагов (0 = в шагах нет malloc). */
int64_t fuga_cuda_step_alloc_calls(void);

/* Hourglass/MegaByte-контекст 256 -> 64 -> 256 в арене (hourglass_block.cu).
 *
 * p/dp: conv_b_w[4Db] | conv_b_b[Db] | down_w[Db·Dm] | down_b[Dm] | phase[4Db] |
 *       up_w[Dm·Db] | up_b[Db] | intra_w[4Db] | intra_b[Db] | на слой:
 *       norm[Dm] | conv_w[4Dm] | conv_b[Dm] | gate_w[4Dm] | gate_b[Dm] |
 *       a_logit[Dm] | out_w[Dm·Dm]
 * ws:   чекпойнты forward (forward пишет, backward читает); размер - ws_floats.
 * out:  [L, Db] = intra_conv(up) + hb (без головы).
 * forward и backward - отдельные вызовы (между ними голова считает loss).
 */
int64_t fuga_cuda_hourglass_p_floats(int64_t Db, int64_t Dm, int64_t layers);
int64_t fuga_cuda_hourglass_ws_floats(int64_t L, int64_t Db, int64_t Dm, int64_t layers);
int64_t fuga_cuda_hourglass_layer_off(int64_t Db, int64_t Dm, int64_t li);
/* J-Space Hub в p: U[Dm·24] | b[24] | W_g | b_g | W_b | b_b | W_pred [Dm·Dm]. */
int64_t fuga_cuda_hourglass_js_off(int64_t Db, int64_t Dm, int64_t layers);
/* js != 0 - включить J-Space Hub в узком месте (forward и backward вместе). */
int fuga_cuda_hourglass_forward_arena(int64_t x_off, int64_t p_off, int64_t ws_off,
                                     int64_t L, int64_t Db, int64_t Dm,
                                     int64_t layers, int64_t out_off, int64_t js);
/* dx обнуляется внутри; dp - накопленные градиенты (обнуляются внутри). */
int fuga_cuda_hourglass_backward_arena(int64_t x_off, int64_t p_off, int64_t ws_off,
                                      int64_t dy_off, int64_t dp_off, int64_t dx_off,
                                      int64_t L, int64_t Db, int64_t Dm,
                                      int64_t layers, int64_t js);

/* SpaceByte-разбиение: starts [M=L/4] int32 в арене - начала чанков
 * (starts[0]=0, возрастают; хвост последнего чанка - до L). Тот же
 * статический буфер [B, M, D_mid]; сводка чанка j отдаётся чанку j+1. */
int fuga_cuda_hourglass_forward_spacebyte_arena(int64_t x_off, int64_t p_off,
                                               int64_t ws_off, int64_t starts_off,
                                               int64_t L, int64_t Db, int64_t Dm,
                                               int64_t layers, int64_t out_off,
                                               int64_t js);
int fuga_cuda_hourglass_backward_spacebyte_arena(int64_t x_off, int64_t p_off,
                                                int64_t ws_off, int64_t starts_off,
                                                int64_t dy_off, int64_t dp_off,
                                                int64_t dx_off, int64_t L,
                                                int64_t Db, int64_t Dm,
                                                int64_t layers, int64_t js);

#ifdef __cplusplus
}
#endif

#endif
