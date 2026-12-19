# ABI-контракт Python ↔ Mojo ↔ C++

Единственный контракт обмена между слоями. Каждый `.mojo` и C/C++ заголовок
начинается с шапки по шаблону из конца этого документа.

## Правила

1. **Владение памятью.** Только Python (`FugaWorkspace`) или C++-арена выделяет
   и освобождает память. Mojo принимает адреса и размеры, не владеет
   указателями и не сохраняет их между вызовами.
2. **Типы и битовые поля.** 64-битные сиды, хэши и маски (`0x9E3779B97F4A7C15`
   и всё выше `2^63 - 1`) передаются из Python как знаковый `int64` (дополнение
   до двух) и приводятся через `UInt64(...)` в Mojo и
   `static_cast<uint64_t>(...)` в C++.
3. **Буферы и выравнивание.** Плоские непрерывные массивы (`'B'`, `'Q'`, `'f'`),
   явные размеры в элементах (`dim`, `rows`, `cols`), скалярная запись для
   одиночных выходов и хвостов `dim % 8 != 0`; векторная запись `[W]` только на
   кратных участках при гарантированной длине буфера.
4. **Коды возврата.** Обёртки возвращают статус: `0` — успех, `< 0` — неверная
   длина, нулевой указатель или нарушение границ.
5. **Время жизни стековых буферов.** Адрес `InlineArray`, переданный в другую
   функцию через `Int`, не считается «живым» компилятором: он может
   переиспользовать это хранилище под другой локальный массив, и данные тихо
   испортятся. Для любого буфера, чей адрес живёт дольше одного выражения или
   передаётся в вызов, использовать только `stack_allocation` из `std.memory`
   (обязательно для всех составных ядер Стадий 3–5).

## Шаблон шапки

`.mojo`:

```mojo
# <узел>: <что делает>
# Контракт (docs/ABI_CONTRACT.md):
#   - владелец памяти: Python; вход/выход - плоские буферы по адресу
#   - 64-битные seed/hash: знаковый int64 -> UInt64(Int(py=...))
#   - размеры в элементах явно; хвост dim % 8 - скалярно
#   - возврат: 0 = OK, < 0 = ошибка
```

`.h`:

```c
/* <узел>: <что делает>
 * Контракт (docs/ABI_CONTRACT.md):
 *   - владелец памяти: арена/вызывающий; функция не освобождает буферы
 *   - 64-битные seed/hash: int64_t на границе, static_cast<uint64_t> внутри
 *   - размеры в элементах; выравнивание 64 байта для SIMD-арен
 *   - возврат: 0 = OK, < 0 = ошибка
 */
```

## Резидентная арена и узлы Hourglass / J-Space (19.12)

### Арена

- Арена выделяется один раз в `fuga_cuda_init(int64 arena_bytes)`:
  один `cudaMalloc` + `cudaMemset` (`cpp/cuda/fuga_cuda.cu:785-799`).
  Повторный init с другим размером возвращает `FUGA_CUDA_BAD_ARG`
  (`:787`); освобождение — только `fuga_cuda_shutdown` (`:824-828`).
- Размер задаёт Python: `_CUDA_ARENA_BYTES = 2048 MiB`
  (`fuga/workspace.py:18`). `UnifiedStack` кладёт стек сразу за раскладкой
  воркспейса по `_align256(ws._cuda_layout_bytes)` и отказывается
  стартовать, если `stack.end > _CUDA_ARENA_BYTES`
  (`fuga/unified_stack.py:169-172`).
- Все смещения — байтовые, выравнивание 256 байт, элементы `float32`
  (исключение: `clip_acc` double и `clip_scale` float в 8-байтовом
  `clip`-слоте). В шаге нет `malloc/free`: инвариант
  `fuga_cuda_step_alloc_calls() == 0`.
- Стек Hourglass (`fuga/hourglass_stack.py:74-87`), байтовый порядок:
  `p | dp | m | v | ws | clip[3 float] | io_x | io_out | io_dy | io_dx
  ([L, Db] каждый) | starts [L/4] int32`. Параметры `p` и их градиенты
  `g_*` в `dp` адресуются по именам через `_grad_entries()`.

### J-Space Hub (K=24, Top-8) в Hourglass

- `p`-раскладка J-хаба (хвост `p`, `Dm = max(dim//2, 4)`):
  `U[Dm·24] | b[24] | W_g[Dm·Dm] | b_g[Dm] | W_b[Dm·Dm] | b_b[Dm] |
  W_pred[Dm·Dm]` (`fuga/hourglass_stack.py:_js_entries`,
  `fuga_cuda_hourglass_js_off(Db, Dm, layers) =
  hg_params_head(Db, Dm) + layers·hg_layer_params(Dm)`).
- `ws`-раскладка J-хаба (хвост `ws`, `M = L/4`):
  `alpha[M·24] | jh[M·Dm] | h_in[M·Dm] | d_jh[M·Dm] | tail[8]`.
  `alpha` и `jh` заполняются forward-ядром; `h_in` — копия `hm` до хаба;
  `d_jh` — рабочая область backward.
- `tail[8]` (float32, конец `js_ws`): `tail[0]` — loss JEPA (пишет
  reverse-ядро), `tail[1]` — `lambda_cos`, `tail[2]` — loss
  когерентности, `tail[3]` — `lambda_coh`. Python задаёт их в `forward`
  по смещению `tail + 4` (`[lambda_cos, 0.0, coh_lambda]`) и читает
  `tail[0]`/`tail[2]` в `backward` только при соответствующем
  `lambda > 0`. Смещение `tail` считается от `self.ws_floats`, а не от
  базы `ws` (иначе хвост пишется в чужой scratch — был order-dependent
  баг тестов).
- Порядок forward: J-хаб применяется после ствола и до up-проекции:
  `h_out = h · (1 + tanh(j·W_g + b_g)) + (j·W_b + b_b)`,
  `j = α·Uᵀ`, `α = TopK(ReLU(h·U + b))` с точным Top-8 по индексам.
- Порядок backward: up-GEMM → J-Space (`hg_jspace_bwd`,
  `hg_jspace_jepa`, `hg_jspace_bwd2`, `hg_jspace_coh`) → обратный цикл
  слоёв. `hg_jspace_jepa` читает `tail[1]` на устройстве (не с хоста);
  цель `j_{m+1}` — stop-grad. `hg_jspace_coh` читает `tail[3]`,
  пишет `tail[2]`; формула совпадает с numpy-эталоном
  `JSpaceHub.coherence_penalty`, включая диагональный член
  `(||u_i||² − 1)²`.
- C ABI (`cpp/cuda/fuga_cuda.h`): обёртки
  `fuga_cuda_hourglass_forward_arena` (9 параметров),
  `fuga_cuda_hourglass_backward_arena` (11),
  `fuga_cuda_hourglass_forward_spacebyte_arena` (10),
  `fuga_cuda_hourglass_backward_spacebyte_arena` (12),
  `fuga_cuda_hourglass_p_floats` (3),
  `fuga_cuda_hourglass_ws_floats` (4),
  `fuga_cuda_hourglass_layer_off` (3),
  `fuga_cuda_hourglass_js_off` (3) — все `int64_t`,
  последний аргумент forward/backward — `js` (0/1).
  `ctypes.argtypes` обязан перечислять ВСЕ параметры: короткий список
  превращает хвостовой аргумент в `c_int` в старших битах 64-битного
  слота (регрессия rc=-1/-3, тест
  `tests/test_hourglass_cuda.py::test_ctypes_abi_argtypes_match_c`).
- SpaceByte-режим: `starts` (`int32[L/4]`) строит Python
  `fuga.hourglass.chunk_starts(tokens)` из байтов окна; forward
  загружает их в арену, backward переиспользует (маска детерминирована
  по окну). `fuga_cuda_init` глобален на процесс: CUDA-тесты
  запускаются по одному файлу на процесс (`tests/test_hourglass_cuda.py`
  — 43/43 зелёных на 19.12).

### Пороги арены и ограничения L (19.12)

- `stack_offset = ws._cuda_layout_bytes` (раскладка `FugaWorkspace`, dim=768)
  = **63 850 240 байт** (60.89 MiB). Стек кладётся по
  `_align256(stack_offset)`; `stack.end` проверяется против
  `_CUDA_ARENA_BYTES = 2 147 483 648` (`fuga/unified_stack.py:169-172`).
- `HourglassStack` и `MambaStack` — альтернативные `context_mode`; в арене
  одновременно только один. Для Hourglass обязателен `L % 4 == 0`.
- Фактические `stack.end` (dim=768, layers=6):
  - Hourglass (`jspace=True`): L=8192 → 454 181 036; L=16384 → 813 047 980;
    L=32768 → 1 530 781 868 (все влезают); **граница L=46844 проверена**
    конструктором и одним шагом: `stack_end = 2 147 409 200` (2047.9 MiB),
    шаг 55.73 с, `alloc_calls = 0`, peak RSS 2400 MiB. L=46848 уже
    2 147 584 428 > арены. Это верхний предел текущей fp32-арены 2048 MiB.
  - Mamba: L=8192 не влезает (`2 147 987 460 > 2 147 483 648`); максимум
    L=8189 (`2 147 462 148`) проверен конструктором и шагом; L=16384 —
    `4 060 590 084`.
- Хост-буферы вне арены: `HNetChunker` держит 9 массивов `[L, dim] float32`
  (`fuga/hnet_chunker.py:33-93`) — 5.53 GiB при L=200000; корпус в раннере
  читается целиком `f.read()` (`scripts/run_unified_stack.py:55`). Переход
  на mmap/ring-buffer — отдельная задача; контракт арены это не меняет.
