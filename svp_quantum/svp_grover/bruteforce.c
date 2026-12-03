/* Classical unstructured search for SVP over a coefficient box.
 *
 * Enumerates every x in prod_i [-c_i, c_i] in reflected mixed-radix Gray-code
 * order, so consecutive candidates differ in one coordinate by +-1 and the
 * lattice vector is updated incrementally: v <- v +- b_j  (n adds), then
 * ||v||^2 is recomputed (n multiply-adds).  This is the classical counterpart
 * of the Grover oracle: same box, same predicate 0 < ||xB||^2 <= R^2.
 *
 * stdin : n R2 max_steps  c_0..c_{n-1}  B (n rows of n int64)
 * stdout: steps hits first_hit_step seconds
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>

int main(void) {
    int n; long long R2, max_steps;
    if (scanf("%d %lld %lld", &n, &R2, &max_steps) != 3) return 1;
    long long *c = malloc(n * sizeof *c);
    int64_t *B = malloc((size_t)n * n * sizeof *B);
    int64_t *v = calloc(n, sizeof *v);
    long long *a = calloc(n, sizeof *a);
    int *o = malloc(n * sizeof *o);
    for (int i = 0; i < n; i++) scanf("%lld", &c[i]);
    for (int i = 0; i < n * n; i++) scanf("%ld", &B[i]);
    for (int i = 0; i < n; i++) {           /* start at x = -c */
        o[i] = 1;
        for (int j = 0; j < n; j++) v[j] -= c[i] * B[i * n + j];
    }
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    long long steps = 0, hits = 0, first = -1;
    for (;;) {
        int64_t s = 0;
        for (int j = 0; j < n; j++) s += v[j] * v[j];
        if (s > 0 && s <= R2) { hits++; if (first < 0) first = steps; }
        steps++;
        if (max_steps > 0 && steps >= max_steps) break;
        int j = 0;                           /* next Gray-code move */
        while (j < n) {
            long long na = a[j] + o[j];
            if (na >= 0 && na <= 2 * c[j]) break;
            o[j] = -o[j];
            j++;
        }
        if (j == n) break;
        a[j] += o[j];
        const int64_t *bj = B + (size_t)j * n;
        if (o[j] > 0) for (int k = 0; k < n; k++) v[k] += bj[k];
        else          for (int k = 0; k < n; k++) v[k] -= bj[k];
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double sec = (t1.tv_sec - t0.tv_sec) + 1e-9 * (t1.tv_nsec - t0.tv_nsec);
    printf("%lld %lld %lld %.9f\n", steps, hits, first, sec);
    return 0;
}
