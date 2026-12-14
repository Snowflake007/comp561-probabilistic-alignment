# threshold_ks.py
import random
import numpy as np
import gap_extension as ge
import helpers

conf_path = '../data/' + helpers.CONF_FILENAME
seq_path = '../data/' + helpers.SEQ_FILENAME


def solve_lambda(scores, lo=1e-6, hi=10.0):
    # Finds "statisical calibration parameter" 
    # need to solve mean_over_positions( sum_b 0.25*exp(lam*s[j,b]) ) = 1 by bisection. Finding lamda value where equation equals to 1
    # Under a uniform random query, lam = 1 is expected for this scoring scheme.
    def f(lam):
        return np.mean(0.25 * np.exp(lam * scores).sum(axis=1)) - 1.0
    for _ in range(100):
        mid = (lo + hi) / 2
        # f > 0 for lam > true lam (the function is convex with a root at 0 and at lam*) b
        if f(mid) > 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def null_ungapped_scores(extender, index, n_queries, query_len, x_drop):
    # Step 2: simulate the null. Random uniform queries have no true homology,
    # so every seed hit is a chance hit. Score each with the same ungapped procedure as align().
    target_len = len(extender._target)
    out, n_hits = [], 0
    for _ in range(n_queries):
        q = ''.join(random.choices(ge.BASES, k=query_len)) #generates random uniform queries
        qe = ge._encode(q) 
        for qs, ts, L in ge.find_seed_hits(q, index):
            if ts + L > target_len:
                continue
            qe_end, te_end = qs + L, ts + L
            seed = extender._scores[np.arange(ts, te_end), qe[qs:qe_end]].sum() #score seed
            left = ge._ungapped_flank_score(qe[:qs][::-1], extender._scores[:ts][::-1], x_drop)
            right = ge._ungapped_flank_score(qe[qe_end:], extender._scores[te_end:], x_drop)
            out.append(seed + left + right)
        n_hits += 1
    return np.array(out), n_hits


def fit_tail(null, lam, tail_quantile=0.5):
    # Step 3: fit C in P(S >= s) ~ C*exp(-lam*s) using the upper tail only.
    # Anchor at s0 (a quantile of the null), where the tail is well sampled:
    # C = P(S >= s0) * exp(lam*s0).
    s0 = np.quantile(null, tail_quantile)
    return np.mean(null >= s0) * np.exp(lam * s0)


def choose_threshold(null, n_queries, lam, C, expected_false_per_query):
    # Step 4: expected false hits per query passing threshold S is
    # hits_per_query * C * exp(-lam*S). Set that equal to E and solve for S.
    hits_per_query = len(null) / n_queries
    return np.log(hits_per_query * C / expected_false_per_query) / lam #


def true_scores(extender, index, db, query_params, n, length, x_drop):
    # Step 5: ungapped scores of seed hits at the TRUE locus, using
    # realistic queries. The threshold should sit below nearly all of these.
    import testing_functions as t  # testing file
    out = []
    for _ in range(n):
        start = random.randint(0, db.shape[0] - length)
        q = ''.join(t.generate_query(db, start, length, query_params))
        qe = ge._encode(q)
        best = -np.inf
        for qs, ts, L in ge.find_seed_hits(q, index):
            if abs(ts - qs - start) > 20 or ts + L > len(extender._target):
                continue  # keep only hits near the true diagonal
            s = extender._scores[np.arange(ts, ts + L), qe[qs:qs + L]].sum()
            s += ge._ungapped_flank_score(qe[:qs][::-1], extender._scores[:ts][::-1], x_drop)
            s += ge._ungapped_flank_score(qe[qs + L:], extender._scores[ts + L:], x_drop)
            best = max(best, s)
        if np.isfinite(best):
            out.append(best)
    return np.array(out)


if __name__ == '__main__':
    EPS, X_DROP, QLEN, NQ = 0.03, 5.0, 100, 200 #For Kiera change these
    E = 0.01  # accepted expected number of chance hits per query

    ext = ge.GapExtender.from_files(conf_path, seq_path, epsilon=EPS)
    index = ge.load_seed_index('../seed.txt')

    lam = solve_lambda(ext._scores)
    null, nq = null_ungapped_scores(ext, index, NQ, QLEN, X_DROP)
    C = fit_tail(null, lam)
    thr = choose_threshold(null, nq, lam, C, E)

    print(f"lambda={lam:.3f}, null hits/query={len(null)/nq:.1f}, C={C:.3g}")
    print(f"suggested min_ungapped_score = {thr:.2f}")
    # Fraction of chance hits this would reject, i.e. whether the ungapped stage does anything
    print(f"null hits rejected: {np.mean(null < thr):.1%}")