/* EX06: non-increasing isotonic regression (weighted L2, unit weights) by pool-adjacent-violators, row by row.
   Blocks keep sums and counts; a block is merged with its left neighbour while the left mean is below it (a strict
   violation of "non-increasing"); equal adjacent values are allowed. Double and float versions.
   build: gcc -O2 -shared -fPIC -o libpava.so pava.c */
#include <stdlib.h>

#define PAVA(NAME, T)                                                                 \
void NAME(const T *x, T *out, long rows, int n) {                                     \
    T *sum = (T *)malloc(sizeof(T) * n); int *cnt = (int *)malloc(sizeof(int) * n);   \
    for (long r = 0; r < rows; r++) {                                                 \
        const T *xr = x + r * n; T *o = out + r * n; int k = 0;                       \
        for (int i = 0; i < n; i++) {                                                 \
            sum[k] = xr[i]; cnt[k] = 1; k++;                                          \
            while (k > 1 && sum[k - 2] / cnt[k - 2] < sum[k - 1] / cnt[k - 1]) {      \
                sum[k - 2] += sum[k - 1]; cnt[k - 2] += cnt[k - 1]; k--;              \
            }                                                                         \
        }                                                                             \
        int idx = 0;                                                                  \
        for (int b = 0; b < k; b++) { T v = sum[b] / cnt[b]; for (int c = 0; c < cnt[b]; c++) o[idx++] = v; } \
    }                                                                                 \
    free(sum); free(cnt);                                                             \
}

PAVA(pava_dec_f64, double)
PAVA(pava_dec_f32, float)
