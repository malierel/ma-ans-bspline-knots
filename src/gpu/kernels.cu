// CUDA port of the knot-placement objective and of MA, ANS, PSO and DE.
// One GPU thread carries out one complete optimisation run. The search rules are
// those of src/algorithms/*.py (same order of moves, evaluations and updates, same
// clipping); only the random number generator differs (xoshiro256++ instead of
// NumPy's PCG64), so runs agree in distribution, not number by number.
// The state is kept in global memory so that a run can be split into many short
// kernel launches (Windows stops kernels that run for more than about 2 s).

#define MAXD 16
#define MAXN 40
#define MAXB (MAXD + 3)
typedef unsigned long long u64;

struct Rng { u64 s[4]; };

struct Run {
    Rng rng;
    int data, D, nfe, max_nfe, init;
    double best_f, best_x[MAXD];
    double x[MAXN][MAXD], v[MAXN][MAXD], fx[MAXN];      // population (MA: males)
    double pb[MAXN][MAXD], fp[MAXN];                    // personal best / superior solutions
    double y[MAXN][MAXD], vy[MAXN][MAXD], fy[MAXN];     // MA: females; DE: next population
    double off[MAXN][MAXD], foff[MAXN];                 // MA: offspring + mutants
    double gb[MAXD], fg;
    double d_t, fl_t;
};

// ------------------------------------------------------------------ random numbers
__device__ inline u64 rotl(u64 x, int k) { return (x << k) | (x >> (64 - k)); }
__device__ inline u64 nextu(Rng &r) {
    u64 res = rotl(r.s[0] + r.s[3], 23) + r.s[0], t = r.s[1] << 17;
    r.s[2] ^= r.s[0]; r.s[3] ^= r.s[1]; r.s[1] ^= r.s[2]; r.s[0] ^= r.s[3];
    r.s[2] ^= t; r.s[3] = rotl(r.s[3], 45);
    return res;
}
__device__ inline double uni(Rng &r) { return (double)(nextu(r) >> 11) * (1.0 / 9007199254740992.0); }
__device__ inline int below(Rng &r, int n) { int k = (int)(uni(r) * n); return k < n ? k : n - 1; }
__device__ inline double gauss(Rng &r) {
    double u = 1.0 - uni(r);
    return sqrt(-2.0 * log(u)) * cos(6.283185307179586 * uni(r));
}
__device__ inline void seed_rng(Rng &r, u64 z) {          // splitmix64
    for (int i = 0; i < 4; i++) {
        z += 0x9E3779B97F4A7C15ULL;
        u64 t = z;
        t = (t ^ (t >> 30)) * 0xBF58476D1CE4E5B9ULL;
        t = (t ^ (t >> 27)) * 0x94D049BB133111EBULL;
        r.s[i] = t ^ (t >> 31);
    }
}
// k distinct indices out of n in idx[0..k-1] (partial Fisher-Yates)
__device__ inline void choose(Rng &r, int n, int k, int *idx) {
    for (int i = 0; i < n; i++) idx[i] = i;
    for (int i = 0; i < k; i++) { int j = i + below(r, n - i); int t = idx[i]; idx[i] = idx[j]; idx[j] = t; }
}
__device__ inline double clamp(double v, double lo, double hi) { return v < lo ? lo : (v > hi ? hi : v); }

// ------------------------------------------------------------------ objective
// three non-zero quadratic basis functions at x in span s (triangular Cox-de Boor scheme)
__device__ inline void basis3(double x, const double *t, int s, double *N) {
    double l1 = x - t[s], r1 = t[s + 1] - x;
    double tmp = 1.0 / (r1 + l1);
    double n0 = r1 * tmp, n1 = l1 * tmp;
    double l2 = x - t[s - 1], r2 = t[s + 2] - x;
    double a = n0 / (r1 + l2), b = n1 / (r2 + l1);
    N[0] = r1 * a; N[1] = l2 * a + r2 * b; N[2] = l1 * b;
}

// SSE of the least-squares quadratic spline: repair, banded normal equations with
// Cholesky factorisation, residual recomputed from the data (not y'y - c'b).
__device__ double sse_knots(const double *z, int D, const double *X, const double *Y, int n) {
    const double a = X[0], b = X[n - 1], delta = 2.0 * (b - a) / (n - 1);
    double t[MAXD + 6];
    double *q = t + 3;
    for (int i = 0; i < D; i++) {                          // insertion sort
        double v = z[i]; int j = i - 1;
        while (j >= 0 && q[j] > v) { q[j + 1] = q[j]; j--; }
        q[j + 1] = v;
    }
    for (int i = 0; i < D; i++) q[i] = clamp(q[i], a + delta, b - delta);
    for (int i = 1; i < D; i++) if (q[i] < q[i - 1] + delta) q[i] = q[i - 1] + delta;
    if (q[D - 1] > b - delta) q[D - 1] = b - delta;
    for (int i = D - 2; i >= 0; i--) if (q[i] > q[i + 1] - delta) q[i] = q[i + 1] - delta;
    for (int i = 0; i < 3; i++) { t[i] = a; t[D + 3 + i] = b; }
    const int m = D + 3;

    double A0[MAXB], A1[MAXB], A2[MAXB], c[MAXB], N[3];
    for (int i = 0; i < m; i++) A0[i] = A1[i] = A2[i] = c[i] = 0.0;
    int s = 2;
    for (int j = 0; j < n; j++) {
        while (s < m - 1 && X[j] >= t[s + 1]) s++;
        basis3(X[j], t, s, N);
        int k = s - 2; double yj = Y[j];
        A0[k] += N[0] * N[0]; A1[k] += N[0] * N[1]; A2[k] += N[0] * N[2];
        A0[k + 1] += N[1] * N[1]; A1[k + 1] += N[1] * N[2]; A0[k + 2] += N[2] * N[2];
        c[k] += N[0] * yj; c[k + 1] += N[1] * yj; c[k + 2] += N[2] * yj;
    }
    for (int i = 0; i < m; i++) {                          // L L' with bandwidth 2
        double d = A0[i];
        if (i > 0) d -= A1[i - 1] * A1[i - 1];
        if (i > 1) d -= A2[i - 2] * A2[i - 2];
        if (!(d > 0.0)) return 1e30;
        d = sqrt(d); A0[i] = d;
        if (i + 1 < m) { double e = A1[i]; if (i > 0) e -= A2[i - 1] * A1[i - 1]; A1[i] = e / d; }
        if (i + 2 < m) A2[i] /= d;
        double w = c[i];
        if (i > 0) w -= A1[i - 1] * c[i - 1];
        if (i > 1) w -= A2[i - 2] * c[i - 2];
        c[i] = w / d;
    }
    for (int i = m - 1; i >= 0; i--) {
        double w = c[i];
        if (i + 1 < m) w -= A1[i] * c[i + 1];
        if (i + 2 < m) w -= A2[i] * c[i + 2];
        c[i] = w / A0[i];
    }
    double sse = 0.0; s = 2;
    for (int j = 0; j < n; j++) {
        while (s < m - 1 && X[j] >= t[s + 1]) s++;
        basis3(X[j], t, s, N);
        double r = N[0] * c[s - 2] + N[1] * c[s - 1] + N[2] * c[s] - Y[j];
        sse += r * r;
    }
    return sse;
}

struct Data { const double *X, *Y; int n; };

// budgeted evaluation: once the budget is used up nothing is evaluated or recorded
__device__ inline double ev(Run &R, const double *z, const Data &P) {
    if (R.nfe >= R.max_nfe) return 1e300;
    double f = sse_knots(z, R.D, P.X, P.Y + (long)R.data * P.n, P.n);
    R.nfe++;
    if (f < R.best_f) { R.best_f = f; for (int j = 0; j < R.D; j++) R.best_x[j] = z[j]; }
    return f;
}
__device__ inline void cpy(double *a, const double *b, int D) { for (int j = 0; j < D; j++) a[j] = b[j]; }
__device__ inline void argsort(const double *f, int n, int *o) {   // stable
    for (int i = 0; i < n; i++) {
        int j = i - 1;
        while (j >= 0 && f[o[j]] > f[i]) { o[j + 1] = o[j]; j--; }
        o[j + 1] = i;
    }
}

extern "C" __global__ void eval_batch(const double *Z, int D, const double *X, const double *Y, int n,
                                      double *out, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = sse_knots(Z + (long)i * D, D, X, Y, n);
}

extern "C" __global__ void init_runs(Run *runs, const int *data, const int *D, const int *budget,
                                     const u64 *seed, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    Run &R = runs[i];
    seed_rng(R.rng, seed[i]);
    R.data = data[i]; R.D = D[i]; R.max_nfe = budget[i]; R.nfe = 0; R.init = 0; R.best_f = 1e300;
}

extern "C" __global__ void collect(const Run *runs, double *f, double *x, int *nfe, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    f[i] = runs[i].best_f; nfe[i] = runs[i].nfe;
    for (int j = 0; j < MAXD; j++) x[(long)i * MAXD + j] = j < runs[i].D ? runs[i].best_x[j] : 0.0;
}

// ------------------------------------------------------------------ PSO
__device__ void pso_gen(Run &R, const Data &P, const double *p) {   // p: c1 c2 wmax wmin vmax_frac
    const int N = 40, D = R.D; const double vm = p[4];
    if (!R.init) {
        for (int i = 0; i < N; i++) for (int j = 0; j < D; j++) {
            R.x[i][j] = uni(R.rng); R.v[i][j] = vm * (2.0 * uni(R.rng) - 1.0); }
        int ib = 0;
        for (int i = 0; i < N; i++) {
            R.fx[i] = ev(R, R.x[i], P); R.fp[i] = R.fx[i]; cpy(R.pb[i], R.x[i], D);
            if (R.fp[i] < R.fp[ib]) ib = i;
        }
        R.fg = R.fp[ib]; cpy(R.gb, R.pb[ib], D); R.init = 1; return;
    }
    double w = p[2] - (p[2] - p[3]) * R.nfe / R.max_nfe;
    for (int i = 0; i < N; i++) for (int j = 0; j < D; j++) {
        double v = w * R.v[i][j] + p[0] * uni(R.rng) * (R.pb[i][j] - R.x[i][j])
                   + p[1] * uni(R.rng) * (R.gb[j] - R.x[i][j]);
        R.v[i][j] = clamp(v, -vm, vm);
        R.x[i][j] = clamp(R.x[i][j] + R.v[i][j], 0.0, 1.0);
    }
    for (int i = 0; i < N; i++) {
        double f = ev(R, R.x[i], P);
        if (f < R.fp[i]) { R.fp[i] = f; cpy(R.pb[i], R.x[i], D);
            if (f < R.fg) { R.fg = f; cpy(R.gb, R.x[i], D); } }
    }
}

// ------------------------------------------------------------------ DE/rand/1/bin
__device__ void de_gen(Run &R, const Data &P, const double *p) {    // p: F CR
    const int N = 40, D = R.D;
    if (!R.init) {
        for (int i = 0; i < N; i++) for (int j = 0; j < D; j++) R.x[i][j] = uni(R.rng);
        for (int i = 0; i < N; i++) R.fx[i] = ev(R, R.x[i], P);
        R.init = 1; return;
    }
    for (int i = 0; i < N; i++) {
        int idx[MAXN]; choose(R.rng, N - 1, 3, idx);
        for (int k = 0; k < 3; k++) if (idx[k] >= i) idx[k]++;
        int jr = below(R.rng, D);
        for (int j = 0; j < D; j++) {
            bool m = uni(R.rng) <= p[1] || j == jr;
            double v = R.x[idx[0]][j] + p[0] * (R.x[idx[1]][j] - R.x[idx[2]][j]);
            R.y[i][j] = clamp(m ? v : R.x[i][j], 0.0, 1.0);
        }
        R.fy[i] = ev(R, R.y[i], P);
    }
    for (int i = 0; i < N; i++) if (R.fy[i] <= R.fx[i]) { R.fx[i] = R.fy[i]; cpy(R.x[i], R.y[i], D); }
}

// ------------------------------------------------------------------ ANS (Algorithm 1)
__device__ void ans_gen(Run &R, const Data &P, const double *p) {   // p: sigma n(0 = D)
    const int N = 20, D = R.D; const double sg = p[0];
    int n = (int)p[1]; if (n <= 0 || n > D) n = D;
    if (!R.init) {
        for (int i = 0; i < N; i++) for (int j = 0; j < D; j++) R.x[i][j] = uni(R.rng);
        for (int i = 0; i < N; i++) { R.fp[i] = ev(R, R.x[i], P); cpy(R.pb[i], R.x[i], D); }
        R.init = 1; return;
    }
    for (int i = 0; i < N; i++) {
        int idx[MAXD]; choose(R.rng, D, n, idx);
        for (int k = 0; k < D; k++) {
            int j = idx[k], h = i;
            if (k < n) { h = below(R.rng, N - 1); if (h >= i) h++; }
            double r = R.pb[h][j];
            R.x[i][j] = clamp(r + sg * gauss(R.rng) * fabs(r - R.x[i][j]), 0.0, 1.0);
        }
        double f = ev(R, R.x[i], P);
        if (f < R.fp[i]) { R.fp[i] = f; cpy(R.pb[i], R.x[i], D); }
    }
}

// ------------------------------------------------------------------ MA (paper version, IMA)
__device__ void ma_gen(Run &R, const Data &P, const double *p) {
    // p: a1 a2 beta d fl g delta_d delta_fl vmax_frac mut_sigma mut_rate
    const int N = 20, NO = 20, D = R.D;                   // 20 offspring (C1), 1 mutant (C3)
    const double a1 = p[0], a2 = p[1], beta = p[2], g = p[5], vm = p[8];
    const int nmu = (int)ceil(p[10] * D);
    if (!R.init) {
        for (int i = 0; i < N; i++) for (int j = 0; j < D; j++) {
            R.x[i][j] = uni(R.rng); R.y[i][j] = uni(R.rng); R.v[i][j] = R.vy[i][j] = 0.0; }
        int ib = 0;
        for (int i = 0; i < N; i++) {
            R.fx[i] = ev(R, R.x[i], P); R.fp[i] = R.fx[i]; cpy(R.pb[i], R.x[i], D);
            if (R.fp[i] < R.fp[ib]) ib = i;
        }
        for (int i = 0; i < N; i++) R.fy[i] = ev(R, R.y[i], P);
        R.fg = R.fp[ib]; cpy(R.gb, R.pb[ib], D);
        R.d_t = p[3]; R.fl_t = p[4]; R.init = 1; return;
    }
    for (int i = 0; i < N; i++) {                         // females
        bool attr = R.fy[i] > R.fx[i]; double q = 0.0;
        if (attr) { for (int j = 0; j < D; j++) { double e = R.x[i][j] - R.y[i][j]; q += e * e; }
                    q = a2 * exp(-beta * q); }
        for (int j = 0; j < D; j++) {
            double e = 2.0 * uni(R.rng) - 1.0;
            double v = g * R.vy[i][j] + (attr ? q * (R.x[i][j] - R.y[i][j]) : R.fl_t * e);
            R.vy[i][j] = clamp(v, -vm, vm);
            R.y[i][j] = clamp(R.y[i][j] + R.vy[i][j], 0.0, 1.0);
        }
        R.fy[i] = ev(R, R.y[i], P);
    }
    for (int i = 0; i < N; i++) {                         // males
        bool attr = R.fx[i] > R.fg; double qp = 0.0, qg = 0.0;
        if (attr) {
            for (int j = 0; j < D; j++) { double e = R.pb[i][j] - R.x[i][j], h = R.gb[j] - R.x[i][j];
                                          qp += e * e; qg += h * h; }
            qp = a1 * exp(-beta * qp); qg = a2 * exp(-beta * qg);
        }
        for (int j = 0; j < D; j++) {
            double e = 2.0 * uni(R.rng) - 1.0, v;
            if (attr) v = g * R.v[i][j] + qp * (R.pb[i][j] - R.x[i][j]) + qg * (R.gb[j] - R.x[i][j]);
            else v = R.v[i][j] + R.d_t * e;               // nuptial dance
            R.v[i][j] = clamp(v, -vm, vm);
            R.x[i][j] = clamp(R.x[i][j] + R.v[i][j], 0.0, 1.0);
        }
        R.fx[i] = ev(R, R.x[i], P);
        if (R.fx[i] < R.fp[i]) { R.fp[i] = R.fx[i]; cpy(R.pb[i], R.x[i], D);
            if (R.fx[i] < R.fg) { R.fg = R.fx[i]; cpy(R.gb, R.x[i], D); } }
    }
    int om[MAXN], of[MAXN];
    argsort(R.fx, N, om); argsort(R.fy, N, of);
    for (int k = 0; k < NO / 2; k++) for (int j = 0; j < D; j++) {   // mating
        double L = uni(R.rng), a = R.x[om[k]][j], b = R.y[of[k]][j];
        R.off[k][j] = clamp(L * a + (1.0 - L) * b, 0.0, 1.0);
        R.off[k + NO / 2][j] = clamp(L * b + (1.0 - L) * a, 0.0, 1.0);
    }
    { int src = below(R.rng, NO), idx[MAXD];              // one mutant
      cpy(R.off[NO], R.off[src], D); choose(R.rng, D, nmu, idx);
      for (int k = 0; k < nmu; k++) R.off[NO][idx[k]] = clamp(R.off[NO][idx[k]] + p[9] * gauss(R.rng), 0.0, 1.0); }
    const int M = NO + 1;
    for (int k = 0; k < M; k++) {
        R.foff[k] = ev(R, R.off[k], P);
        if (R.foff[k] < R.fg) { R.fg = R.foff[k]; cpy(R.gb, R.off[k], D); }
    }
    int perm[MAXN]; choose(R.rng, M, M, perm);            // random split (D5)
    const int half = (M + 1) / 2;
    // Merge: keep the N best of (N adults, new ones). Adults come first on ties. The survivors
    // are written in rank order; adults are moved through a permutation held in local memory.
    for (int sex = 0; sex < 2; sex++) {
        int cnt = sex == 0 ? half : M - half; const int *nw = sex == 0 ? perm : perm + half;
        const int *o = sex == 0 ? om : of;
        double (*X)[MAXD] = sex == 0 ? R.x : R.y, (*V)[MAXD] = sex == 0 ? R.v : R.vy;
        double *F = sex == 0 ? R.fx : R.fy;
        double fa[MAXN + MAXN]; int r[MAXN + MAXN];
        for (int i = 0; i < N; i++) fa[i] = F[o[i]];
        for (int i = 0; i < cnt; i++) fa[N + i] = R.foff[nw[i]];
        argsort(fa, N + cnt, r);
        for (int j = 0; j < D; j++) {
            double tx[MAXN], tv[MAXN], tp[MAXN];
            for (int i = 0; i < N; i++) {
                int s = r[i];
                if (s < N) { tx[i] = X[o[s]][j]; tv[i] = V[o[s]][j]; tp[i] = R.pb[o[s]][j]; }
                else { tx[i] = R.off[nw[s - N]][j]; tv[i] = 0.0; tp[i] = tx[i]; }
            }
            for (int i = 0; i < N; i++) { X[i][j] = tx[i]; V[i][j] = tv[i]; if (sex == 0) R.pb[i][j] = tp[i]; }
        }
        double tf[MAXN], tq[MAXN];
        for (int i = 0; i < N; i++) { int s = r[i]; tf[i] = fa[s]; tq[i] = s < N ? R.fp[o[s]] : fa[s]; }
        for (int i = 0; i < N; i++) { F[i] = tf[i]; if (sex == 0) R.fp[i] = tq[i]; }
    }
    R.d_t *= p[6]; R.fl_t *= p[7];
}

#define DRIVER(NAME, GEN) \
extern "C" __global__ void NAME(Run *runs, const double *X, const double *Y, int n, const double *p, \
                                int gens, int count) { \
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= count) return; \
    Run &R = runs[i]; Data P = {X, Y, n}; \
    for (int k = 0; k < gens && R.nfe < R.max_nfe; k++) GEN(R, P, p); }
DRIVER(run_MA, ma_gen)
DRIVER(run_ANS, ans_gen)
DRIVER(run_PSO, pso_gen)
DRIVER(run_DE, de_gen)

extern "C" __global__ void run_size(int *out) { out[0] = (int)sizeof(Run); }
