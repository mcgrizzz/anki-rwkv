/* EX10: weighted non-increasing isotonic regression by pool-adjacent-violators, row by row, with one weight row per
   input row (w[r * n + i] > 0). Blocks keep weighted sums and weights; a block merges with its left neighbour while the
   left mean is below it. Weighted isotonic regression minimises every Bregman divergence at once (squared error and
   Bernoulli log loss alike), so this is the expected-log-loss-optimal monotone curve under the weights.
   build: gcc -O2 -shared -fPIC -o libwpava.so wpava.c */
#include <stdlib.h>

void wpava_dec_f64(const double *x, const double *w, double *out, long rows, int n) {
    double *sw = (double *)malloc(sizeof(double) * n), *ws = (double *)malloc(sizeof(double) * n);
    int *cnt = (int *)malloc(sizeof(int) * n);
    for (long r = 0; r < rows; r++) {
        const double *xr = x + r * n, *wr = w + r * n; double *o = out + r * n; int k = 0;
        for (int i = 0; i < n; i++) {
            sw[k] = xr[i] * wr[i]; ws[k] = wr[i]; cnt[k] = 1; k++;
            while (k > 1 && sw[k - 2] / ws[k - 2] < sw[k - 1] / ws[k - 1]) {
                sw[k - 2] += sw[k - 1]; ws[k - 2] += ws[k - 1]; cnt[k - 2] += cnt[k - 1]; k--;
            }
        }
        int idx = 0;
        for (int b = 0; b < k; b++) { double v = sw[b] / ws[b]; for (int c = 0; c < cnt[b]; c++) o[idx++] = v; }
    }
    free(sw); free(ws); free(cnt);
}
