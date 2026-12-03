/* Fixed-radius Schnorr-Euchner enumeration that only COUNTS the tree.
 *
 * Level k (0-based, enumeration fixes x_{n-1} first, down to x_0):
 *   node at level k = assignment (x_k, ..., x_{n-1}) with
 *   ell_k = sum_{j>=k} (x_j + sum_{i>j} mu_{ij} x_i)^2 r_j  <=  R2.
 * Root (nothing assigned) counts as level n.  Symmetry: x_{n-1} >= 0.
 *
 * stdin : n R2 max_nodes  mu (n x n, row i col j = mu_{ij}, i>j)  r_0..r_{n-1}
 * stdout: N_0 ... N_{n-1}  completed(0/1)     (alive nodes per level)
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

static int n; static double R2; static long long maxn, total = 0;
static double *mu, *r, *ctr_part; static long long *cnt; static long *x;
static int aborted = 0;

static void rec(int k, double ell_above) {
    /* assign x_k given x_{k+1..n-1}; ell_above = ell_{k+1} */
    if (aborted) return;
    double c = 0;
    for (int i = k + 1; i < n; i++) c -= mu[i * n + k] * x[i];
    double rem = R2 - ell_above;
    if (rem < 0) return;
    double rho = sqrt(rem / r[k]);
    long lo = (long)ceil(c - rho - 1e-12), hi = (long)floor(c + rho + 1e-12);
    if (k == n - 1 && lo < 0) lo = 0;                  /* symmetry at the root */
    for (long v = lo; v <= hi; v++) {
        double y = v - c, ell = ell_above + y * y * r[k];
        if (ell > R2 * (1 + 1e-12)) continue;
        x[k] = v; cnt[k]++; total++;
        if (maxn > 0 && total >= maxn) { aborted = 1; return; }
        if (k > 0) rec(k - 1, ell);
        if (aborted) return;
    }
    x[k] = 0;
}

int main(void) {
    if (scanf("%d %lf %lld", &n, &R2, &maxn) != 3) return 1;
    mu = calloc((size_t)n * n, sizeof *mu); r = calloc(n, sizeof *r);
    cnt = calloc(n, sizeof *cnt); x = calloc(n, sizeof *x);
    for (int i = 0; i < n * n; i++) if (scanf("%lf", &mu[i]) != 1) return 1;
    for (int i = 0; i < n; i++) if (scanf("%lf", &r[i]) != 1) return 1;
    rec(n - 1, 0.0);
    for (int k = 0; k < n; k++) printf("%lld ", cnt[k]);
    printf("%d\n", aborted ? 0 : 1);
    return 0;
}
