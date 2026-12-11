/* Discrete-event simulator of N vLLM replicas behind the Affinity-Router.
 *
 * GPU model (per replica, vLLM-style continuous batching with chunked prefill):
 *   each step schedules running requests first (1 decode token each, or the next prefill chunk),
 *   then admits waiting requests FIFO while the step's token budget, max_num_seqs and KV memory
 *   allow. Step time = c0 + c_tok * scheduled_tokens + c_ctx * (decode context tokens / 1000).
 * Prefix cache: per-replica LRU of finished requests' KV (one entry per session per replica),
 *   using the KV memory not held by running requests. A turn reuses the cached prefix of the
 *   session's most recent turn on that replica.
 * Router: identical decision rules to router/policies.py (static, least_loaded, affinity), with
 *   in-flight counts kept by the router, plus a power-of-two-choices affinity variant.
 * Traffic: identical to bench/loadgen.py (Poisson session arrivals, closed-loop turns with
 *   exponential think time, warmup/measure/drain windows, timeouts at the end of the drain).
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

enum { POL_STATIC = 0, POL_LL = 1, POL_AFF = 2, POL_AFF_P2C = 3 };
enum { EV_ARRIVAL = 0, EV_SEND = 1, EV_STEP = 2 };

typedef struct {               /* simulation parameters */
    int n_gpu, policy, theta, budget, max_seqs, n_fin_pool;  /* static: GPUs [0,n_fin_pool) serve finance */
    double c0, c_tok, c_ctx, overhead, kv_tokens;
    double rate, warmup, duration, drain, think_mean, req_timeout;
    uint64_t seed;
} Params;

typedef struct { double t; int type, id; } Ev;

typedef struct {
    int sess, turn, gpu, P, O, cached, prefill_total, prefill_done, gen, kv, sched, status, has_first;
    double t_send, t_first, t_done;
} Req;

typedef struct { int sess, turn, size, prev, next, gpu; } Node;   /* prefix-cache LRU entry */

typedef struct {
    int *wq; int wq_head, wq_len, wq_cap;     /* waiting deque (ring buffer) */
    int *run; int n_run;                      /* running, in admission order */
    long used, cache_total;                   /* KV tokens: running requests, cached entries */
    int lru_head, lru_tail;                   /* head = least recently used */
    int busy, inflight;
} Gpu;

/* ---------- rng ---------- */
static uint64_t splitmix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL; x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL; return x ^ (x >> 31);
}
static double u01(uint64_t h) { return ((h >> 11) + 0.5) * (1.0 / 9007199254740992.0); }
static double expo(uint64_t h, double mean) { return -mean * log(u01(h)); }

/* ---------- heap ---------- */
static Ev *heap; static int hn, hcap;
static void hpush(double t, int type, int id) {
    if (hn == hcap) { hcap = hcap ? hcap * 2 : 1024; heap = realloc(heap, sizeof(Ev) * hcap); }
    int i = hn++; while (i > 0) { int p = (i - 1) / 2; if (heap[p].t <= t) break; heap[i] = heap[p]; i = p; }
    heap[i].t = t; heap[i].type = type; heap[i].id = id;
}
static Ev hpop(void) {
    Ev top = heap[0], last = heap[--hn]; int i = 0;
    for (;;) { int c = 2 * i + 1; if (c >= hn) break; if (c + 1 < hn && heap[c + 1].t < heap[c].t) c++;
               if (heap[c].t >= last.t) break; heap[i] = heap[c]; i = c; }
    heap[i] = last; return top;
}

/* ---------- globals for one run ---------- */
static Params p;
static Gpu *G; static Req *R; static int nreq, reqcap;
static Node *Nd; static int nnode;
/* sessions: offsets into turn arrays */
static const int *s_off, *s_nt, *s_dom, *s_append; static const int *t_P, *t_O, *t_C;
static int n_sess;
static int *sess_map;      /* router session -> replica, -1 if unknown */
static int *sess_node;     /* per session: up to 8 cache node ids (one per replica visited) */
#define MAXN 8
static int rr;             /* round-robin counter for ties */
static int cold_cached[2]; /* cached tokens with no session entry (shared system prompt) */

static void lru_unlink(Gpu *g, int k) {
    Node *n = &Nd[k];
    if (n->prev >= 0) Nd[n->prev].next = n->next; else g->lru_head = n->next;
    if (n->next >= 0) Nd[n->next].prev = n->prev; else g->lru_tail = n->prev;
    n->prev = n->next = -1;
}
static void lru_push_mru(Gpu *g, int k) {
    Node *n = &Nd[k]; n->prev = g->lru_tail; n->next = -1;
    if (g->lru_tail >= 0) Nd[g->lru_tail].next = k; else g->lru_head = k;
    g->lru_tail = k;
}
static int find_node(int s, int gpu) {
    for (int i = 0; i < MAXN; i++) { int k = sess_node[s * MAXN + i]; if (k >= 0 && Nd[k].gpu == gpu) return k; }
    return -1;
}
static void drop_node(int s, int k) {
    for (int i = 0; i < MAXN; i++) if (sess_node[s * MAXN + i] == k) { sess_node[s * MAXN + i] = -1; return; }
}
static void add_node(int s, int k) {
    for (int i = 0; i < MAXN; i++) if (sess_node[s * MAXN + i] < 0) { sess_node[s * MAXN + i] = k; return; }
    sess_node[s * MAXN] = k;  /* more replicas than slots: overwrite (entry stays in LRU, just unfindable) */
}
static void evict_to_fit(Gpu *g) {
    long cap = (long)p.kv_tokens - g->used; if (cap < 0) cap = 0;
    while (g->cache_total > cap && g->lru_head >= 0) {
        int k = g->lru_head; lru_unlink(g, k); g->cache_total -= Nd[k].size; drop_node(Nd[k].sess, k);
    }
}

/* ---------- waiting deque ---------- */
static void wq_push(Gpu *g, int r, int front) {
    if (g->wq_len == g->wq_cap) {
        int nc = g->wq_cap ? g->wq_cap * 2 : 64; int *nw = malloc(sizeof(int) * nc);
        for (int i = 0; i < g->wq_len; i++) nw[i] = g->wq[(g->wq_head + i) % g->wq_cap];
        free(g->wq); g->wq = nw; g->wq_cap = nc; g->wq_head = 0;
    }
    if (front) { g->wq_head = (g->wq_head - 1 + g->wq_cap) % g->wq_cap; g->wq[g->wq_head] = r; }
    else g->wq[(g->wq_head + g->wq_len) % g->wq_cap] = r;
    g->wq_len++;
}

/* ---------- router (mirrors router/policies.py) ---------- */
static int least_loaded_range(int lo, int hi, int exclude) {
    int low = 1 << 30, ntied = 0;
    for (int i = lo; i < hi; i++) if (i != exclude && G[i].inflight < low) low = G[i].inflight;
    for (int i = lo; i < hi; i++) if (i != exclude && G[i].inflight == low) ntied++;
    int pick = rr % ntied, c = 0; rr++;
    for (int i = lo; i < hi; i++) if (i != exclude && G[i].inflight == low) { if (c == pick) return i; c++; }
    return lo;
}
static int affinity_range(int s, int lo, int hi) {
    int sticky = sess_map[s];
    if (sticky < lo || sticky >= hi) return least_loaded_range(lo, hi, -1);   /* new session (to this pool) */
    if (hi - lo == 1) return sticky;
    int other = least_loaded_range(lo, hi, sticky);
    return (G[sticky].inflight - G[other].inflight > p.theta) ? other : sticky;
}
static int route(int s, int turn) {
    int n = p.n_gpu, d;
    if (p.policy == POL_STATIC) {
        int fin = s_dom[s] == 0, nf = p.n_fin_pool;
        if (n == 1) d = 0;
        else if (n == 2 && nf == 1) d = fin ? 0 : 1;          /* exactly the 2-GPU router */
        else d = fin ? affinity_range(s, 0, nf) : affinity_range(s, nf, n);
    } else if (p.policy == POL_LL) d = least_loaded_range(0, n, -1);
    else if (p.policy == POL_AFF) d = affinity_range(s, 0, n);
    else {  /* power-of-two-choices affinity */
        uint64_t h = splitmix(p.seed * 1000003ULL + (uint64_t)s * 977ULL + (uint64_t)turn * 13ULL + 7);
        int a = (int)(h % n), b = (int)(splitmix(h) % n);
        if (n > 1) while (b == a) { h = splitmix(h); b = (int)(h % n); }
        int sticky = sess_map[s];
        if (sticky < 0) d = (G[a].inflight <= G[b].inflight) ? a : b;
        else { int o = (a == sticky) ? b : a; d = (G[sticky].inflight - G[o].inflight > p.theta) ? o : sticky; }
    }
    sess_map[s] = d;
    return d;
}

/* ---------- GPU stepping ---------- */
static void start_step(int gi, double now) {
    Gpu *g = &G[gi]; int budget = p.budget; long ctx = 0; int tokens = 0;
    for (int i = 0; i < g->n_run; i++) {           /* running first */
        Req *r = &R[g->run[i]]; r->sched = 0;
        if (budget <= 0) continue;
        if (r->prefill_done < r->prefill_total) {   /* next prefill chunk: KV grows as it is computed */
            int c = r->prefill_total - r->prefill_done; if (c > budget) c = budget;
            r->sched = c; budget -= c; tokens += c; r->kv += c; g->used += c;
        } else { r->sched = 1; budget -= 1; tokens += 1; ctx += r->prefill_total + r->gen; }
    }
    while (g->wq_len > 0 && budget > 0 && g->n_run < p.max_seqs) {   /* then admit FIFO */
        int ri = g->wq[g->wq_head]; Req *r = &R[ri];
        int need = r->prefill_total;
        /* reuse this session's cached prefix on this replica, if any */
        int k = find_node(r->sess, gi); int cached = 0, cached_k = -1;
        if (!r->has_first) {
            if (k >= 0) {
                int j = Nd[k].turn, base = s_off[r->sess];
                int ideal = t_C[base + r->turn];
                if (s_append[r->sess]) { int pre = ((t_P[base + j] + t_O[base + j]) / 64) * 64; cached = pre < ideal ? pre : ideal; }
                else cached = ideal;
                cached_k = k;
            }
            if (cached < cold_cached[s_dom[r->sess]]) cached = cold_cached[s_dom[r->sess]];
            if (cached > r->P - 1) cached = r->P - 1; if (cached < 0) cached = 0;
        }
        /* KV is allocated for the cached prefix plus this step's chunk (vLLM allocates blocks
           incrementally as chunks are computed) */
        int done0 = r->has_first ? 0 : cached;
        int c = r->prefill_total - done0; if (c > budget) c = budget;
        need = done0 + c;
        long avail = (long)p.kv_tokens - g->used;
        if (need > avail) break;                    /* not enough KV even after evicting the cache */
        g->wq_head = (g->wq_head + 1) % g->wq_cap; g->wq_len--;
        if (cached_k >= 0) { lru_unlink(g, cached_k); g->cache_total -= Nd[cached_k].size; drop_node(r->sess, cached_k); }
        if (!r->has_first) r->cached = cached;
        r->prefill_done = done0;
        r->kv = need; g->used += need;
        g->run[g->n_run++] = ri;
        r->sched = c; budget -= c; tokens += c;
    }
    evict_to_fit(g);
    if (tokens == 0) { g->busy = 0; return; }
    g->busy = 1;
    double dur = p.c0 + p.c_tok * tokens + p.c_ctx * (ctx / 1000.0);
    hpush(now + dur, EV_STEP, gi);
}

static void finish_req(int ri, double t) {
    Req *r = &R[ri]; Gpu *g = &G[r->gpu];
    r->t_done = t + p.overhead; r->status = 1;
    g->inflight--; g->used -= r->kv;
    /* this turn's KV becomes the session's cache entry on this replica */
    int k = nnode++; Node *n = &Nd[k];
    n->sess = r->sess; n->turn = r->turn; n->gpu = r->gpu; n->size = r->kv; n->prev = n->next = -1;
    int old = find_node(r->sess, r->gpu);
    if (old >= 0) { lru_unlink(g, old); g->cache_total -= Nd[old].size; drop_node(r->sess, old); }
    lru_push_mru(g, k); g->cache_total += n->size; add_node(r->sess, k);
    evict_to_fit(g);
    int s = r->sess;
    if (r->turn + 1 < s_nt[s]) {
        uint64_t h = splitmix(p.seed * 7919ULL + (uint64_t)s * 131ULL + (uint64_t)r->turn + 3);
        double tn = r->t_done + expo(h, p.think_mean);
        if (tn < p.warmup + p.duration) hpush(tn, EV_SEND, s * 16 + r->turn + 1);
    }
}

static void step_end(int gi, double t) {
    Gpu *g = &G[gi]; int w = 0;
    for (int i = 0; i < g->n_run; i++) {
        int ri = g->run[i]; Req *r = &R[ri]; int done = 0;
        if (r->sched > 0) {
            if (r->prefill_done < r->prefill_total) {
                r->prefill_done += r->sched;
                if (r->prefill_done >= r->prefill_total) {
                    if (!r->has_first) { r->has_first = 1; r->t_first = t + p.overhead; }
                    r->gen++; r->kv++; g->used++;
                }
            } else { r->gen++; r->kv++; g->used++; }
            r->sched = 0;
            if (r->has_first && r->gen >= r->O) done = 1;
        }
        if (done) finish_req(ri, t); else g->run[w++] = ri;
    }
    g->n_run = w;
    /* preempt (recompute) the newest running requests if decode growth overflowed KV */
    while (g->used > (long)p.kv_tokens && g->n_run > 1) {
        int ri = g->run[--g->n_run]; Req *r = &R[ri];
        g->used -= r->kv; r->kv = 0;
        r->prefill_total = r->P + r->gen; r->prefill_done = 0;
        wq_push(g, ri, 1);
    }
    evict_to_fit(g);
    start_step(gi, t);
}

static void send_turn(int s, int turn, double t) {
    if (nreq >= reqcap) return;
    int base = s_off[s];
    int ri = nreq++; Req *r = &R[ri]; memset(r, 0, sizeof(Req));
    r->sess = s; r->turn = turn; r->P = t_P[base + turn]; r->O = t_O[base + turn]; if (r->O < 1) r->O = 1;
    r->prefill_total = r->P; r->t_send = t; r->t_first = -1; r->t_done = -1;
    int gi = route(s, turn); r->gpu = gi;
    G[gi].inflight++;
    wq_push(&G[gi], ri, 0);
    if (!G[gi].busy) start_step(gi, t);
}

/* Run one simulation. Sessions are used in order (session i starts at the i-th arrival).
 * Outputs per request: sess, turn, gpu, P, cached, O, status(1 ok, 2 timeout), t_send, t_first, t_done.
 * Returns the number of requests (or -1 if the session list ran out). */
int simulate(const double *dparams, const int *iparams,
             int nsess, const int *off, const int *nturns, const int *dom, const int *append,
             const int *P, const int *O, const int *C, int cold_fin, int cold_cod,
             int max_req, int *o_int, double *o_dbl) {
    memset(&p, 0, sizeof p);
    p.n_gpu = iparams[0]; p.policy = iparams[1]; p.theta = iparams[2]; p.budget = iparams[3];
    p.max_seqs = iparams[4]; p.n_fin_pool = iparams[5]; p.seed = (uint64_t)iparams[6];
    p.c0 = dparams[0]; p.c_tok = dparams[1]; p.c_ctx = dparams[2]; p.overhead = dparams[3];
    p.kv_tokens = dparams[4]; p.rate = dparams[5]; p.warmup = dparams[6]; p.duration = dparams[7];
    p.drain = dparams[8]; p.think_mean = dparams[9]; p.req_timeout = dparams[10];
    s_off = off; s_nt = nturns; s_dom = dom; s_append = append; t_P = P; t_O = O; t_C = C; n_sess = nsess;
    cold_cached[0] = cold_fin; cold_cached[1] = cold_cod;
    G = calloc(p.n_gpu, sizeof(Gpu));
    for (int i = 0; i < p.n_gpu; i++) { G[i].run = malloc(sizeof(int) * (p.max_seqs + 4)); G[i].lru_head = G[i].lru_tail = -1; }
    reqcap = max_req; R = malloc(sizeof(Req) * reqcap); nreq = 0;
    Nd = malloc(sizeof(Node) * (reqcap + 1)); nnode = 0;
    sess_map = malloc(sizeof(int) * nsess); for (int i = 0; i < nsess; i++) sess_map[i] = -1;
    sess_node = malloc(sizeof(int) * nsess * MAXN); for (int i = 0; i < nsess * MAXN; i++) sess_node[i] = -1;
    rr = 0; hn = 0;
    double t_meas_end = p.warmup + p.duration, t_end = t_meas_end + p.drain;
    uint64_t arr_state = splitmix(p.seed * 104729ULL + 11);
    int started = 0, ran_out = 0;
    double ta = expo(arr_state, 1.0 / p.rate);
    if (ta < t_meas_end) hpush(ta, EV_ARRIVAL, 0);
    while (hn > 0) {
        Ev e = hpop();
        if (e.t >= t_end) break;
        if (e.type == EV_ARRIVAL) {
            if (started >= nsess) { ran_out = 1; continue; }
            send_turn(started, 0, e.t); started++;
            arr_state = splitmix(arr_state);
            double tn = e.t + expo(arr_state, 1.0 / p.rate);
            if (tn < t_meas_end) hpush(tn, EV_ARRIVAL, 0);
        } else if (e.type == EV_SEND) {
            send_turn(e.id / 16, e.id % 16, e.t);
        } else step_end(e.id, e.t);
    }
    for (int i = 0; i < nreq; i++) {
        Req *r = &R[i];
        int st = r->status == 1 ? 1 : 2;
        if (st == 1 && r->t_done - r->t_send > p.req_timeout) st = 2;
        o_int[i * 6 + 0] = r->sess; o_int[i * 6 + 1] = r->turn; o_int[i * 6 + 2] = r->gpu;
        o_int[i * 6 + 3] = r->P; o_int[i * 6 + 4] = r->cached; o_int[i * 6 + 5] = st * 100000 + r->O;
        o_dbl[i * 3 + 0] = r->t_send; o_dbl[i * 3 + 1] = r->t_first; o_dbl[i * 3 + 2] = r->t_done;
    }
    int n = nreq;
    for (int i = 0; i < p.n_gpu; i++) { free(G[i].run); free(G[i].wq); }
    free(G); free(R); free(Nd); free(sess_map); free(sess_node); free(heap); heap = NULL; hcap = 0;
    return ran_out ? -n - 1 : n;
}

/* Test hook: replay a sequence of router operations and return the decisions, so the C routing
 * can be checked against router/policies.py. op[i] == 0: choose(session=a[i], domain=b[i]) then
 * start(replica); op[i] == 1: finish(replica=a[i]). out[i] = chosen replica (or -1 for finish). */
int route_ops(int n_gpu, int policy, int theta, int n_sessions, int nops,
              const int *op, const int *a, const int *b, int *out) {
    memset(&p, 0, sizeof p);
    p.n_gpu = n_gpu; p.policy = policy; p.theta = theta; p.n_fin_pool = n_gpu / 2 > 0 ? n_gpu / 2 : 1;
    G = calloc(n_gpu, sizeof(Gpu));
    int *dom = malloc(sizeof(int) * n_sessions);
    for (int i = 0; i < n_sessions; i++) dom[i] = 0;
    sess_map = malloc(sizeof(int) * n_sessions); for (int i = 0; i < n_sessions; i++) sess_map[i] = -1;
    s_dom = dom; rr = 0;
    for (int i = 0; i < nops; i++) {
        if (op[i] == 0) { dom[a[i]] = b[i]; int d = route(a[i], 0); G[d].inflight++; out[i] = d; }
        else { if (G[a[i]].inflight > 0) G[a[i]].inflight--; out[i] = -1; }
    }
    free(G); free(dom); free(sess_map);
    return 0;
}
