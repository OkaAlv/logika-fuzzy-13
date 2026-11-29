"""Penalaran logika fuzzy untuk prioritas pemulihan layanan digital kampus.
Tugas Individu - Sistem Cerdas Berbasis Logika Fuzzy (Universitas Negeri Medan).

PETUNJUK MENJALANKAN ULANG
  1. Python 3.9+ dengan pustaka: numpy, matplotlib  (pip install numpy matplotlib)
  2. Jalankan:  python fuzzy_prioritas.py [folder_keluaran]
     -> membuat folder 'keluaran/' berisi hasil_prioritas.csv, hasil_eksperimen_B.csv,
        hasil_estimasi_pengguna.csv dan gambar/fig1..fig7 (grafik laporan).
     Seluruh angka pada laporan berasal dari fungsi exp_A ... exp_E, coverage_check,
     conflict_case dan mamdani_exact (centroid eksak untuk perhitungan manual).
  3. Waktu: sekitar 1 menit (eksperimen C memeriksa 1,1 juta pasangan langkah).
Seluruh proses inferensi (keanggotaan, aktivasi, Mamdani, Sugeno) ditulis sendiri;
tidak memakai pustaka fuzzy.
"""
# Inti sistem inferensi fuzzy (Mamdani & Sugeno orde nol)
# Masukan : x1 (% pengguna terdampak), x2 (% transaksi gagal), x3 (menit menuju tenggat),
#           x4 (% terdampak dengan jalur alternatif);  Keluaran: skor prioritas 0-100

import numpy as np

# ----------------------------------------------------------------------------
# Fungsi keanggotaan
# ----------------------------------------------------------------------------
def trap(x, a, b, c, d):
    """Trapesium (a,b,c,d). Bahu kiri: a=b. Bahu kanan: c=d. Vektorisasi."""
    x = np.asarray(x, dtype=float)
    y = np.zeros_like(x)
    # naik
    if b > a:
        m = (x > a) & (x < b)
        y[m] = (x[m] - a) / (b - a)
    # dataran
    y[(x >= b) & (x <= c)] = 1.0
    # turun
    if d > c:
        m = (x > c) & (x < d)
        y[m] = (d - x[m]) / (d - c)
    # bahu kiri (a=b) : x<=b sudah 1 karena x>=b tidak mencakup x<b
    if a == b:
        y[x <= b] = 1.0
    if c == d:
        y[x >= c] = 1.0
    return y


def tri(x, a, b, c):
    return trap(x, a, b, b, c)


# Himpunan linguistik masukan (partisi Ruspini: jumlah keanggotaan = 1)
# x1 : Rendah (R), Sedang (S), Tinggi (T)
# x3 : Mendesak (Md), Menengah (Mn), Longgar (Lg)
SETS = {
    "x1": {"R": (0, 0, 10, 35), "S": (10, 35, 35, 65), "T": (35, 65, 100, 100)},
    "x2": {"R": (0, 0, 10, 40), "S": (10, 40, 40, 70), "T": (40, 70, 100, 100)},
    "x3": {"Md": (0, 0, 15, 60), "Mn": (15, 60, 60, 120), "Lg": (60, 120, 240, 240)},
    "x4": {"R": (0, 0, 15, 50), "S": (15, 50, 50, 85), "T": (50, 85, 100, 100)},
}
DOMAIN = {"x1": (0, 100), "x2": (0, 100), "x3": (0, 240), "x4": (0, 100)}

# Himpunan keluaran Mamdani (domain 0-100) dan konstanta Sugeno
OUT_SETS = {
    "SR": (0, 0, 10, 30),     # Sangat Rendah
    "R": (10, 30, 30, 50),    # Rendah
    "S": (30, 50, 50, 70),    # Sedang
    "T": (50, 70, 70, 90),    # Tinggi
    "ST": (70, 90, 100, 100),  # Sangat Tinggi
}
SUGENO_Z = {"SR": 10.0, "R": 30.0, "S": 50.0, "T": 70.0, "ST": 90.0}
OUT_ORDER = ["SR", "R", "S", "T", "ST"]

# ----------------------------------------------------------------------------
# Basis aturan.  Anteseden = daftar klausa (AND/min); klausa = (variabel, [istilah])
# dengan beberapa istilah digabung OR/max.  Konsekuen = himpunan keluaran.
# ----------------------------------------------------------------------------
RULES = [
    # --- Prinsip P1: grid dasar keparahan (x2) x tenggat (x3)  -> menjamin cakupan
    ("R01", [("x2", ["R"]), ("x3", ["Md"])], "R"),
    ("R02", [("x2", ["R"]), ("x3", ["Mn"])], "SR"),
    ("R03", [("x2", ["R"]), ("x3", ["Lg"])], "SR"),
    ("R04", [("x2", ["S"]), ("x3", ["Md"])], "T"),
    ("R05", [("x2", ["S"]), ("x3", ["Mn"])], "S"),
    ("R06", [("x2", ["S"]), ("x3", ["Lg"])], "R"),
    ("R07", [("x2", ["T"]), ("x3", ["Md"])], "ST"),
    ("R08", [("x2", ["T"]), ("x3", ["Mn"])], "T"),
    ("R09", [("x2", ["T"]), ("x3", ["Lg"])], "S"),
    # --- Prinsip P2: skala (x1) memperkuat
    ("R10", [("x1", ["T"]), ("x2", ["T"]), ("x3", ["Md", "Mn"])], "ST"),
    ("R11", [("x1", ["T"]), ("x2", ["S"]), ("x3", ["Mn"])], "T"),
    ("R12", [("x1", ["R"]), ("x2", ["R"])], "SR"),
    ("R13", [("x1", ["S"]), ("x2", ["S"]), ("x4", ["S"])], "S"),
    ("R14", [("x1", ["T"]), ("x4", ["R"]), ("x3", ["Mn"])], "T"),
    # --- Persentase rendah tetapi prioritas tinggi (kerugian tak terpulihkan)
    ("R15", [("x1", ["R"]), ("x2", ["S", "T"]), ("x3", ["Md"]), ("x4", ["R"])], "ST"),
    ("R16", [("x1", ["R"]), ("x2", ["T"]), ("x3", ["Mn"]), ("x4", ["R"])], "T"),
    # --- Prinsip P3: jalur alternatif memitigasi (maksimal satu tingkat)
    ("R17", [("x4", ["T"]), ("x3", ["Md"]), ("x2", ["T"])], "T"),
    ("R18", [("x4", ["T"]), ("x3", ["Md"]), ("x2", ["S"])], "S"),
    ("R19", [("x4", ["T"]), ("x3", ["Lg"]), ("x2", ["R", "S"])], "SR"),
]
RULE_IDS = [r[0] for r in RULES]
CONSEQ = np.array([r[2] for r in RULES])


def memberships(X):
    """X: array (N,4) kolom x1..x4. Kembalikan dict {var: {term: (N,)}}."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    out = {}
    for j, v in enumerate(["x1", "x2", "x3", "x4"]):
        out[v] = {t: trap(X[:, j], *p) for t, p in SETS[v].items()}
    return out


def rule_strengths(X, mem=None):
    """Kekuatan aktivasi tiap aturan (N, n_rules). AND=min, OR=max."""
    if mem is None:
        mem = memberships(X)
    N = len(next(iter(mem["x1"].values())))
    W = np.zeros((N, len(RULES)))
    for k, (_, ante, _) in enumerate(RULES):
        w = np.ones(N)
        for var, terms in ante:
            g = np.max(np.stack([mem[var][t] for t in terms]), axis=0)  # OR
            w = np.minimum(w, g)                                         # AND
        W[:, k] = w
    return W


# ----------------------------------------------------------------------------
# Sugeno orde nol: rata-rata berbobot
# ----------------------------------------------------------------------------
_Zvec = np.array([SUGENO_Z[c] for c in CONSEQ])


def sugeno(X, W=None):
    X = np.atleast_2d(np.asarray(X, dtype=float))
    if W is None:
        W = rule_strengths(X)
    num = W @ _Zvec
    den = W.sum(axis=1)
    return num / den


# ----------------------------------------------------------------------------
# Mamdani: implikasi min, agregasi max, defuzzifikasi centroid (numerik)
# ----------------------------------------------------------------------------
def class_strengths(W):
    """Agregasi aturan dengan konsekuen sama: max (konsisten dgn agregasi max)."""
    S = np.zeros((W.shape[0], len(OUT_ORDER)))
    for i, c in enumerate(OUT_ORDER):
        idx = np.where(CONSEQ == c)[0]
        S[:, i] = W[:, idx].max(axis=1)
    return S


def out_grid(dz=0.1):
    n = int(round(100 / dz))
    return np.linspace(0, 100, n + 1)


def mamdani(X, dz=0.1, W=None, chunk=4000):
    X = np.atleast_2d(np.asarray(X, dtype=float))
    if W is None:
        W = rule_strengths(X)
    S = class_strengths(W)
    z = out_grid(dz)
    wq = np.ones_like(z)           # bobot aturan trapesium untuk integral numerik
    wq[0] = wq[-1] = 0.5
    MU = np.stack([trap(z, *OUT_SETS[c]) for c in OUT_ORDER])  # (5, nz)
    res = np.empty(X.shape[0])
    for s in range(0, X.shape[0], chunk):
        Sc = S[s:s + chunk]
        agg = np.minimum(Sc[:, :, None], MU[None, :, :]).max(axis=1)  # (n, nz)
        res[s:s + chunk] = (agg * (z * wq)).sum(axis=1) / (agg * wq).sum(axis=1)
    return res


def mamdani_aggregate(x, dz=0.1):
    """Kembalikan z, kurva agregasi, dan kurva terpotong per kelas untuk satu masukan."""
    X = np.atleast_2d(np.asarray(x, dtype=float))
    W = rule_strengths(X)
    S = class_strengths(W)[0]
    z = out_grid(dz)
    clipped = {c: np.minimum(S[i], trap(z, *OUT_SETS[c])) for i, c in enumerate(OUT_ORDER)}
    agg = np.max(np.stack(list(clipped.values())), axis=0)
    return z, agg, clipped, S


# ----------------------------------------------------------------------------
# Centroid eksak (integral per ruas linear) -> untuk perhitungan manual
# ----------------------------------------------------------------------------
def mamdani_exact(x):
    """Centroid eksak: kurva agregasi linear per ruas -> integral analitik.
    Mengembalikan (centroid, luas, momen, daftar_ruas)."""
    X = np.atleast_2d(np.asarray(x, dtype=float))
    S = class_strengths(rule_strengths(X))[0]

    def f(z):
        zz = np.array([z], dtype=float)
        return max(min(S[i], float(trap(zz, *OUT_SETS[c])[0])) for i, c in enumerate(OUT_ORDER))

    pts = {0.0, 100.0}
    lines = [(0.0, float(s)) for s in S if s > 0]       # garis datar y = S_i
    for c in OUT_ORDER:
        a, b, cc, d = OUT_SETS[c]
        pts.update([a, b, cc, d])
        if b > a:
            lines.append((1 / (b - a), -a / (b - a)))      # lereng naik  y = m z + k
        if d > cc:
            lines.append((-1 / (d - cc), d / (d - cc)))    # lereng turun
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            (m1, k1), (m2, k2) = lines[i], lines[j]
            if abs(m1 - m2) > 1e-12:
                zc = (k2 - k1) / (m1 - m2)
                if 0 <= zc <= 100:
                    pts.add(round(zc, 10))
    pts = sorted(pts)
    area = mom = 0.0
    segs = []
    for z0, z1 in zip(pts[:-1], pts[1:]):
        if z1 - z0 < 1e-9:
            continue
        fa, fb = f(z0), f(z1)
        a_seg = 0.5 * (fa + fb) * (z1 - z0)
        m_seg = (z1 - z0) * (fa * (2 * z0 + z1) + fb * (z0 + 2 * z1)) / 6.0
        area += a_seg
        mom += m_seg
        segs.append((z0, z1, fa, fb, a_seg, m_seg))
    return mom / area, area, mom, segs


def score_both(X, dz=0.1):
    X = np.atleast_2d(np.asarray(X, dtype=float))
    W = rule_strengths(X)
    return mamdani(X, dz=dz, W=W), sugeno(X, W=W)


# ============================================================================
# DATA KASUS & EKSPERIMEN
# ============================================================================
INCIDENTS = [
    # id, layanan, pengguna aktif, x1, x2, x3, x4
    ("A", "CBT gagal mengirim jawaban", 240, 18, 42, 2, 0),
    ("B", "Sistem akademik gagal menyimpan KRS", 4000, 55, 35, 90, 65),
    ("C", "LMS gagal membuka materi", 2500, 72, 20, 180, 85),
    ("D", "CBT gagal memuat soal", 800, 35, 55, 10, 5),
    ("E", "Sistem akademik gagal memvalidasi registrasi", 1200, 40, 40, 30, 30),
    ("F", "LMS gagal mengunggah tugas akhir", 300, 25, 48, 5, 10),
    ("G", "Portal akademik gagal menampilkan jadwal", 5000, 12, 10, 240, 95),
    ("H", "CBT gagal melakukan autentikasi", 100, 90, 80, 15, 0),
]
IDS = [i[0] for i in INCIDENTS]
XMAT = np.array([i[3:] for i in INCIDENTS], dtype=float)
NACT = np.array([i[2] for i in INCIDENTS], dtype=float)
VARS = ["x1", "x2", "x3", "x4"]
EPS = 1e-9


def ranks(scores):
    order = np.argsort(-np.asarray(scores), kind="stable")
    r = np.empty(len(scores), dtype=int)
    r[order] = np.arange(1, len(scores) + 1)
    return r


def active_rules(x):
    W = rule_strengths(np.atleast_2d(x))[0]
    return [(RULE_IDS[k], float(W[k]), CONSEQ[k]) for k in range(len(RULES)) if W[k] > 0]


# --- Eksperimen A -----------------------------------------------------------
def exp_A():
    m, s = score_both(XMAT)
    return {"mamdani": m, "sugeno": s, "rank_m": ranks(m), "rank_s": ranks(s)}


# --- Eksperimen B -----------------------------------------------------------
def _sweep_scores(base_id, var, model):
    j = VARS.index(var)
    hi = DOMAIN[var][1]
    vals = np.arange(0, hi + 1, 1.0)
    X = np.tile(XMAT[IDS.index(base_id)], (len(vals), 1))
    X[:, j] = vals
    m, s = score_both(X)
    return vals, (m if model == "mamdani" else s)


def exp_B(top="H", seconds=None):
    """Untuk tiap model: telusuri tiap variabel insiden teratas dan insiden peringkat 2."""
    A = exp_A()
    out = []
    for model in ("mamdani", "sugeno"):
        sc = A[model]
        order = np.argsort(-sc)
        t, sec = IDS[order[0]], IDS[order[1]]
        st, ss = sc[order[0]], sc[order[1]]
        for who in (t, sec):
            for var in VARS:
                vals, arr = _sweep_scores(who, var, model)
                v0 = XMAT[IDS.index(who)][VARS.index(var)]
                if who == t:
                    flip = arr < ss - EPS
                    tie = np.abs(arr - ss) <= 1e-6
                else:
                    flip = arr > st + EPS
                    tie = np.abs(arr - st) <= 1e-6
                rec = dict(model=model, top=t, second=sec, who=who, var=var, v0=v0,
                           score0=float(arr[int(v0)]), min=float(arr.min()), max=float(arr.max()),
                           flip=False, tie=False)
                if flip.any():
                    idx = np.where(flip)[0]
                    k = idx[np.argmin(np.abs(vals[idx] - v0))]
                    rec.update(flip=True, v_flip=float(vals[k]), delta=float(vals[k] - v0),
                               score_flip=float(arr[k]))
                if tie.any():
                    idx = np.where(tie)[0]
                    k = idx[np.argmin(np.abs(vals[idx] - v0))]
                    rec.update(tie=True, v_tie=float(vals[k]), delta_tie=float(vals[k] - v0))
                out.append(rec)
    return out


# --- Eksperimen C -----------------------------------------------------------
def exp_C(dz=0.1):
    g1 = np.arange(0, 101, 5.0)
    g3 = np.arange(0, 241, 10.0)
    g4 = np.arange(0, 101, 5.0)
    g2 = np.arange(0, 101, 1.0)
    G1, G3, G4 = np.meshgrid(g1, g3, g4, indexing="ij")
    base = np.stack([G1.ravel(), G3.ravel(), G4.ravel()], axis=1)     # (11025,3)
    nb = len(base)
    X = np.empty((nb, len(g2), 4))
    X[:, :, 0] = base[:, [0]]
    X[:, :, 1] = g2[None, :]
    X[:, :, 2] = base[:, [1]]
    X[:, :, 3] = base[:, [2]]
    Xf = X.reshape(-1, 4)
    W = rule_strengths(Xf)
    m = mamdani(Xf, dz=dz, W=W).reshape(nb, len(g2))
    s = sugeno(Xf, W=W).reshape(nb, len(g2))
    res = {"n_combo": nb, "n_steps": nb * (len(g2) - 1),
           "range": "x2 = 0..100, langkah 1; x1 = 0..100 langkah 5; x3 = 0..240 langkah 10; x4 = 0..100 langkah 5"}
    for name, arr in (("mamdani", m), ("sugeno", s)):
        d = np.diff(arr, axis=1)
        viol = d < -1e-6
        res[name] = {"violations": int(viol.sum()),
                     "combos_with_violation": int(viol.any(axis=1).sum()),
                     "max_drop": float(-d.min()) if viol.any() else 0.0}
        if viol.any():
            b, k = np.unravel_index(np.argmin(d), d.shape)
            x1, x3, x4 = base[b]
            res[name]["example"] = dict(x1=float(x1), x3=float(x3), x4=float(x4),
                                        x2_from=float(g2[k]), x2_to=float(g2[k + 1]),
                                        score_from=float(arr[b, k]), score_to=float(arr[b, k + 1]),
                                        rules_from=active_rules([x1, g2[k], x3, x4]),
                                        rules_to=active_rules([x1, g2[k + 1], x3, x4]))
    return res


# --- Eksperimen D -----------------------------------------------------------
def exp_D():
    A = exp_A()
    order = np.argsort(-A["mamdani"])
    t, sec = IDS[order[0]], IDS[order[1]]
    d = np.arange(-5, 6)
    out = {"top": t, "second": sec}
    combos = {}
    for who in (t, sec):
        x0 = XMAT[IDS.index(who)]
        rows = []
        for a in d:
            for b in d:
                x = x0.copy()
                x[0] = np.clip(x[0] + a, 0, 100)
                x[1] = np.clip(x[1] + b, 0, 100)
                rows.append((a, b, *x))
        R = np.array(rows)
        m, s = score_both(R[:, 2:])
        combos[who] = dict(dx1=R[:, 0], dx2=R[:, 1], m=m, s=s)
        sub = {}
        for lab, mask in (("x1 saja", R[:, 1] == 0), ("x2 saja", R[:, 0] == 0), ("x1 dan x2", np.ones(len(R), bool))):
            sub[lab] = dict(m=(float(m[mask].min()), float(m[mask].max())),
                            s=(float(s[mask].min()), float(s[mask].max())))
        out[who] = sub
    for model, key in (("mamdani", "m"), ("sugeno", "s")):
        # urutan dibandingkan pada insiden teratas (menurut tiap model) vs peringkat 2 pada model itu
        sc = A[model]
        o = np.argsort(-sc)
        tt, ss_ = IDS[o[0]], IDS[o[1]]
        if (tt, ss_) != (t, sec):
            # pasangan berbeda: bandingkan pasangan (t,sec) tetap, hasil dicatat apa adanya
            pass
        lo_t, hi_t = combos[t][key].min(), combos[t][key].max()
        lo_s, hi_s = combos[sec][key].min(), combos[sec][key].max()
        out[model] = dict(margin_min=float(lo_t - hi_s), top_min=float(lo_t), top_max=float(hi_t),
                          sec_min=float(lo_s), sec_max=float(hi_s),
                          always_keeps=bool(lo_t > hi_s + EPS),
                          tie_possible=bool(lo_t <= hi_s + EPS and hi_t >= lo_s - EPS and abs(lo_t - hi_s) <= EPS),
                          reversal_possible=bool(lo_t < hi_s - EPS))
    out["combos"] = combos
    # tambahan: margin H terhadap semua insiden lain di bawah ketidakpastian +-5 (x1,x2)
    d2 = np.arange(-5, 6)
    rob = {}
    for who in IDS:
        x0 = XMAT[IDS.index(who)]
        R = []
        for a in d2:
            for b in d2:
                x = x0.copy(); x[0] = np.clip(x[0] + a, 0, 100); x[1] = np.clip(x[1] + b, 0, 100)
                R.append(x)
        m, s_ = score_both(np.array(R))
        rob[who] = dict(m=(float(m.min()), float(m.max())), s=(float(s_.min()), float(s_.max())))
    out["robust_all"] = rob
    return out


# --- Eksperimen E -----------------------------------------------------------
def exp_E():
    n_aff = NACT * XMAT[:, 0] / 100.0
    n_noalt = n_aff * (1 - XMAT[:, 3] / 100.0)
    r_pct = ranks(XMAT[:, 0])
    r_cnt = ranks(n_aff)
    pairs = []
    for i in range(8):
        for j in range(i + 1, 8):
            a_pct = XMAT[i, 0] - XMAT[j, 0]
            a_cnt = n_aff[i] - n_aff[j]
            if a_pct * a_cnt < 0:
                pairs.append((IDS[i], IDS[j]))
    # revisi: skala x1 diganti jumlah pengguna terdampak (log) -> x1_rev
    x1_rev = 100 * np.log10(1 + n_aff) / np.log10(1 + NACT.max())
    Xr = XMAT.copy()
    Xr[:, 0] = x1_rev
    mr, sr = score_both(Xr)
    return {"n_aff": n_aff, "n_noalt": n_noalt, "r_pct": r_pct, "r_cnt": r_cnt,
            "pairs": pairs, "x1_rev": x1_rev, "m_rev": mr, "s_rev": sr,
            "rank_m_rev": ranks(mr), "rank_s_rev": ranks(sr)}


# --- Cakupan ----------------------------------------------------------------
def coverage_check(seed=0):
    """Cek numerik: max_k w_k >= 0.5 (bukti analitik: partisi Ruspini pada x2 dan x3)."""
    rng = np.random.default_rng(seed)
    g2 = np.arange(0, 100.001, 0.25)
    g3 = np.arange(0, 240.001, 0.5)
    G2, G3 = np.meshgrid(g2, g3, indexing="ij")
    n = G2.size
    worst = 1.0
    for rep in range(6):                       # x1, x4 diundi + batas domain
        x1 = rng.uniform(0, 100, n)
        x4 = rng.uniform(0, 100, n)
        if rep == 0:
            x1[:] = 0.0; x4[:] = 0.0
        if rep == 1:
            x1[:] = 100.0; x4[:] = 100.0
        X = np.stack([x1, G2.ravel(), G3.ravel(), x4], axis=1)
        W = rule_strengths(X)
        worst = min(worst, float(W.max(axis=1).min()))
    corners = np.array([[a, b, c, d] for a in (0, 100) for b in (0, 100)
                        for c in (0, 240) for d in (0, 100)], float)
    wc = rule_strengths(corners).max(axis=1)
    mem = {}
    for v, (lo, hi) in DOMAIN.items():
        xs = np.linspace(lo, hi, 24001)
        tot = np.stack([trap(xs, *p) for p in SETS[v].values()])
        mem[v] = (float(tot.max(axis=0).min()), float(tot.sum(axis=0).min()), float(tot.sum(axis=0).max()))
    return {"n_points": 6 * n, "min_max_activation": worst, "corner_min": float(wc.min()), "partition": mem}


# --- Konflik ----------------------------------------------------------------
def conflict_case(x=(5, 25, 5, 0)):
    act = active_rules(x)
    m, s = score_both(np.array(x, float))
    return {"x": x, "rules": act, "mamdani": float(m[0]), "sugeno": float(s[0])}


# ============================================================================
# FIGUR, CSV, PROGRAM UTAMA
# ============================================================================
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8.5, "axes.grid": True, "grid.alpha": 0.25,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 150})
    return plt


COL_M, COL_S = "#1f5fa8", "#d9822b"
SET_NAMES = {
    "x1": {"R": "Rendah", "S": "Sedang", "T": "Tinggi"},
    "x2": {"R": "Rendah", "S": "Sedang", "T": "Tinggi"},
    "x3": {"Md": "Mendesak", "Mn": "Menengah", "Lg": "Longgar"},
    "x4": {"R": "Rendah", "S": "Sedang", "T": "Tinggi"},
}
OUT_NAMES = {"SR": "Sangat Rendah", "R": "Rendah", "S": "Sedang", "T": "Tinggi", "ST": "Sangat Tinggi"}
XLAB = {"x1": "x1 pengguna terdampak (%)", "x2": "x2 transaksi gagal (%)",
        "x3": "x3 sisa waktu (menit)", "x4": "x4 punya jalur alternatif (%)"}


def fig_membership(path):
    plt = _plt()
    fig, ax = plt.subplots(2, 3, figsize=(10, 5.2))
    for a, v in zip(ax.ravel()[:4], VARS):
        xs = np.linspace(*DOMAIN[v], 1201)
        for t, p in SETS[v].items():
            a.plot(xs, trap(xs, *p), lw=1.8, label=f"{SET_NAMES[v][t]} {p}")
        a.set_xlabel(XLAB[v]); a.set_ylabel("derajat"); a.set_ylim(-0.03, 1.45)
        a.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        a.legend(fontsize=6, loc="upper center", ncol=1)
    a = ax.ravel()[4]
    z = np.linspace(0, 100, 1001)
    for c in OUT_ORDER:
        a.plot(z, trap(z, *OUT_SETS[c]), lw=1.8, label=f"{OUT_NAMES[c]} {OUT_SETS[c]}")
    a.set_xlabel("skor prioritas (Mamdani)"); a.set_ylim(-0.03, 1.8); a.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    a.legend(fontsize=6, loc="upper center", ncol=2)
    a = ax.ravel()[5]
    for c in OUT_ORDER:
        a.vlines(SUGENO_Z[c], 0, 1, lw=3, color=COL_S)
        a.text(SUGENO_Z[c], 1.04, f"{OUT_NAMES[c]}\n{SUGENO_Z[c]:.0f}", ha="center", fontsize=6.5)
    a.set_xlim(0, 100); a.set_ylim(0, 1.3); a.set_yticks([])
    a.set_xlabel("konstanta Sugeno orde nol")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_trace(x, path):
    plt = _plt()
    X = np.atleast_2d(np.array(x, float))
    W = rule_strengths(X)[0]
    z = out_grid(0.1)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    cols = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    n = 0
    for k, (rid, _, c) in enumerate(RULES):
        if W[k] > 0:
            cl = np.minimum(W[k], trap(z, *OUT_SETS[c]))
            ax[0].plot(z, cl, lw=1.6, color=cols[n % len(cols)], label=f"{rid} → {OUT_NAMES[c]} (w={W[k]:.3f})")
            ax[0].fill_between(z, 0, cl, alpha=0.12, color=cols[n % len(cols)])
            n += 1
    ax[0].set_title("Implikasi minimum tiap aturan aktif"); ax[0].legend(fontsize=6.3)
    zz, agg, _, S = mamdani_aggregate(X[0])
    cen = mamdani_exact(X[0])[0]
    ax[1].plot(zz, agg, color=COL_M, lw=2); ax[1].fill_between(zz, 0, agg, color=COL_M, alpha=0.2)
    ax[1].axvline(cen, color="k", ls="--"); ax[1].text(cen + 1, 0.05, f"centroid = {cen:.2f}", fontsize=8)
    ax[1].set_title("Agregasi maksimum dan centroid")
    for a in ax:
        a.set_xlabel("skor prioritas"); a.set_ylim(0, 1.05)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_ranking(A, path):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.5, 3.3))
    w = 0.38; xs = np.arange(8)
    b1 = ax.bar(xs - w / 2, A["mamdani"], w, color=COL_M, label="Mamdani")
    b2 = ax.bar(xs + w / 2, A["sugeno"], w, color=COL_S, label="Sugeno")
    for b, v in list(zip(b1, A["mamdani"])) + list(zip(b2, A["sugeno"])):
        ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}", ha="center", fontsize=6.5)
    ax.set_xticks(xs); ax.set_xticklabels(IDS); ax.set_ylabel("skor prioritas"); ax.set_ylim(0, 100)
    ax.legend(); fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_reversal(B, path):
    plt = _plt()
    fig, ax = plt.subplots(2, 2, figsize=(9.5, 5.4))
    for r, model in enumerate(("mamdani", "sugeno")):
        recs = [b for b in B if b["model"] == model]
        top, sec = recs[0]["top"], recs[0]["second"]
        ssec = [b for b in recs if b["who"] == sec][0]["score0"]
        for c, var in enumerate(("x2", "x3")):
            vals, arr = _sweep_scores(top, var, model)
            a = ax[r, c]
            a.plot(vals, arr, color=COL_M if model == "mamdani" else COL_S, lw=2, label=f"skor {top} ({model.capitalize()})")
            a.axhline(ssec, color="k", ls="--", lw=1, label=f"skor {sec} = {ssec:.2f}")
            rec = [b for b in recs if b["who"] == top and b["var"] == var][0]
            a.axvline(rec["v0"], color="gray", ls=":", lw=1)
            if rec["flip"]:
                a.plot([rec["v_flip"]], [rec["score_flip"]], "ro")
                a.annotate(f"balik: {var}={rec['v_flip']:.0f}", (rec["v_flip"], rec["score_flip"]),
                           textcoords="offset points", xytext=(8, -14), fontsize=7.5, color="r")
            a.set_xlabel(XLAB[var]); a.set_ylabel("skor"); a.legend(fontsize=6.5, loc="lower right" if var == "x2" else "lower left")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_mono(C, path):
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.2))
    for a, (model, col) in zip(ax, (("mamdani", COL_M), ("sugeno", COL_S))):
        ex = C[model]["example"]
        x2 = np.arange(0, 101, 1.0)
        X = np.tile([ex["x1"], 0, ex["x3"], ex["x4"]], (len(x2), 1)); X[:, 1] = x2
        m, s = score_both(X)
        arr = m if model == "mamdani" else s
        a.plot(x2, arr, color=col, lw=1.8)
        a.plot([ex["x2_from"], ex["x2_to"]], [ex["score_from"], ex["score_to"]], "ro", ms=4)
        lo = max(ex["x2_from"] - 12, 0); hi = min(ex["x2_to"] + 12, 100)
        a.set_xlim(lo, hi)
        sel = (x2 >= lo) & (x2 <= hi)
        a.set_ylim(arr[sel].min() - 0.5, arr[sel].max() + 0.5)
        a.set_title(f"{model.capitalize()}: x1={ex['x1']:.0f}, x3={ex['x3']:.0f}, x4={ex['x4']:.0f}", fontsize=8.5)
        a.set_xlabel("x2 transaksi gagal (%)"); a.set_ylabel("skor")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_uncert(D, path):
    plt = _plt()
    sec = D["second"]
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
    for a, key, nm in zip(ax, ("m", "s"), ("Mamdani", "Sugeno")):
        c = D["combos"][sec]
        G = np.array(c[key]).reshape(11, 11)
        im = a.imshow(G, origin="lower", extent=[-5.5, 5.5, -5.5, 5.5], cmap="viridis", aspect="auto")
        cs = a.contour(np.arange(-5, 6), np.arange(-5, 6), G, colors="w", linewidths=0.6)
        a.clabel(cs, fontsize=6, fmt="%.0f")
        a.set_xlabel(f"perubahan x2 {sec} (poin)"); a.set_ylabel(f"perubahan x1 {sec} (poin)")
        a.set_title(f"Skor {sec} - {nm}", fontsize=9)
        fig.colorbar(im, ax=a, fraction=0.045)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_users(E, path):
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.2))
    o1 = np.argsort(-XMAT[:, 0]); o2 = np.argsort(-E["n_aff"])
    ax[0].bar([IDS[i] for i in o1], XMAT[o1, 0], color="#6c8ebf"); ax[0].set_title("Urutan menurut persentase (x1, %)")
    ax[1].bar([IDS[i] for i in o2], E["n_aff"][o2], color="#c47a5a"); ax[1].set_title("Urutan menurut jumlah terdampak (orang)")
    for a, o, v in ((ax[0], o1, XMAT[o1, 0]), (ax[1], o2, E["n_aff"][o2])):
        for k, val in enumerate(v):
            a.text(k, val * 1.01, f"{val:.0f}", ha="center", fontsize=6.5)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def save_csvs(A, B, E, outdir):
    import csv, os
    with open(os.path.join(outdir, "hasil_prioritas.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ID", "layanan", "skor_mamdani", "peringkat_mamdani", "skor_sugeno", "peringkat_sugeno"])
        for i, inc in enumerate(INCIDENTS):
            w.writerow([inc[0], inc[1], f"{A['mamdani'][i]:.2f}", A["rank_m"][i], f"{A['sugeno'][i]:.2f}", A["rank_s"][i]])
    with open(os.path.join(outdir, "hasil_estimasi_pengguna.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ID", "pengguna_aktif", "x1_persen", "estimasi_terdampak", "peringkat_persen", "peringkat_jumlah",
                    "estimasi_terdampak_tanpa_alternatif"])
        for i, inc in enumerate(INCIDENTS):
            w.writerow([inc[0], inc[2], inc[3], f"{E['n_aff'][i]:.1f}", E["r_pct"][i], E["r_cnt"][i], f"{E['n_noalt'][i]:.1f}"])
    with open(os.path.join(outdir, "hasil_eksperimen_B.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "insiden_diubah", "variabel", "nilai_awal", "skor_awal", "skor_min", "skor_maks",
                    "membalik", "nilai_balik", "perubahan", "seri_pada", "perubahan_seri"])
        for b in B:
            w.writerow([b["model"], b["who"], b["var"], b["v0"], f"{b['score0']:.2f}", f"{b['min']:.2f}", f"{b['max']:.2f}",
                        b["flip"], b.get("v_flip", ""), b.get("delta", ""), b.get("v_tie", ""), b.get("delta_tie", "")])


def run_all(outdir="keluaran"):
    import os
    os.makedirs(os.path.join(outdir, "gambar"), exist_ok=True)
    g = lambda n: os.path.join(outdir, "gambar", n)
    R = {"A": exp_A(), "B": exp_B(), "C": exp_C(), "D": exp_D(), "E": exp_E(),
         "cov": coverage_check(), "conf": conflict_case()}
    save_csvs(R["A"], R["B"], R["E"], outdir)
    fig_membership(g("fig1_keanggotaan.png"))
    fig_trace(XMAT[IDS.index("E")], g("fig2_jejak_E.png"))
    fig_ranking(R["A"], g("fig3_peringkat.png"))
    fig_reversal(R["B"], g("fig4_pembalikan.png"))
    fig_mono(R["C"], g("fig5_monotonisitas.png"))
    fig_uncert(R["D"], g("fig6_ketidakpastian.png"))
    fig_users(R["E"], g("fig7_pengguna.png"))
    return R


if __name__ == "__main__":
    import sys
    R = run_all(sys.argv[1] if len(sys.argv) > 1 else "keluaran")
    A = R["A"]
    print("ID  Mamdani(rank)  Sugeno(rank)")
    for i, k in enumerate(IDS):
        print(f"{k}   {A['mamdani'][i]:6.2f} ({A['rank_m'][i]})   {A['sugeno'][i]:6.2f} ({A['rank_s'][i]})")
