package com.tinygen.v1.engine;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Future;

/**
 * Tinygen engine: a tiny text-conditioned flow-matching diffusion model, written in plain Java
 * with hand-written backprop so it trains and samples on a phone CPU with no native libraries.
 *
 * Efficient architecture ("DS-Mixer"):
 *  - 4x4 space-to-depth patchify: 128x128x3 image -> 32x32 grid with 48 channels (16x fewer positions)
 *  - every block = RMSNorm -> FiLM(time+text) -> dilated depthwise 3x3 -> pointwise expand -> SiLU -> pointwise project, residual
 *  - dilations 1,2,4,8,16 give a large receptive field for almost no parameters
 *  - objective: rectified-flow noising x_t=(1-t)x0+t*eps, x-prediction (net outputs the clean image), Euler flow sampler,
 *    classifier-free guidance (12% text dropout while training)
 *  - text: hashed word + char-trigram bag-of-embeddings (no vocabulary file, handles typos)
 */
public final class TinyDiffusion {

    public static final int PATCH = 4;
    public static final int PC = 3 * PATCH * PATCH; // 48 channels after patchify
    static final int TF = 16;                        // time feature size
    static final int[] DIL = {1, 2, 4, 8, 16, 1, 2, 4, 8, 16};
    static final int MAGIC = 0x54475631;             // "TGV1"

    public final int G, N, IMG, C, B, E, D, V;

    // parameter offsets
    private int total;
    private int oStemW, oStemB, oTimeW, oTimeB, oEmb, oHeadW, oHeadB;
    private final int[] oDwW, oDwB, oP1W, oP1B, oP2W, oP2B, oFW, oFB;

    public final float[] params;
    public final float[] ema;
    private final float[] adamM, adamV, grad;
    public long step = 0;

    private Work[] trainWorks;
    private Work[] sampleWorks;

    public TinyDiffusion(int g, int c, int blocks, int expand, int d, int vocab, long seed) {
        G = g; N = g * g; IMG = g * PATCH; C = c; B = blocks; E = expand; D = d; V = vocab;
        oDwW = new int[B]; oDwB = new int[B]; oP1W = new int[B]; oP1B = new int[B];
        oP2W = new int[B]; oP2B = new int[B]; oFW = new int[B]; oFB = new int[B];
        oStemW = alloc(C * PC); oStemB = alloc(C);
        oTimeW = alloc(D * TF); oTimeB = alloc(D);
        oEmb = alloc(V * D);
        for (int b = 0; b < B; b++) {
            oDwW[b] = alloc(C * 9); oDwB[b] = alloc(C);
            oP1W[b] = alloc(E * C); oP1B[b] = alloc(E);
            oP2W[b] = alloc(C * E); oP2B[b] = alloc(C);
            oFW[b] = alloc(2 * C * D); oFB[b] = alloc(2 * C);
        }
        oHeadW = alloc(PC * C); oHeadB = alloc(PC);
        params = new float[total];
        ema = new float[total];
        adamM = new float[total];
        adamV = new float[total];
        grad = new float[total];
        initParams(seed);
        System.arraycopy(params, 0, ema, 0, total);
    }

    public static TinyDiffusion create(String preset, long seed) {
        if ("balanced".equals(preset)) return new TinyDiffusion(32, 48, 8, 96, 48, 2048, seed);
        return new TinyDiffusion(32, 32, 6, 64, 32, 2048, seed); // "fast"
    }

    public String presetName() { return C >= 48 ? "balanced" : "fast"; }
    public int paramCount() { return total; }

    private int alloc(int n) { int o = total; total += n; return o; }

    private void initParams(long seed) {
        Random r = new Random(seed);
        Arrays.fill(params, 0f);
        gauss(r, oStemW, C * PC, (float) Math.sqrt(1.0 / PC));
        gauss(r, oTimeW, D * TF, (float) Math.sqrt(1.0 / TF));
        gauss(r, oEmb, V * D, 0.5f);
        for (int b = 0; b < B; b++) {
            gauss(r, oDwW[b], C * 9, (float) Math.sqrt(1.0 / 9));
            gauss(r, oP1W[b], E * C, (float) Math.sqrt(2.0 / C));
            gauss(r, oP2W[b], C * E, 0.2f * (float) Math.sqrt(1.0 / E));
            gauss(r, oFW[b], 2 * C * D, 0.02f);
        }
        // head stays zero: the net starts by predicting 0 velocity
    }

    /** Test helper: randomise every parameter so gradient checks are not degenerate. */
    public void randomizeAll(long seed, float std) {
        Random r = new Random(seed);
        for (int i = 0; i < total; i++) params[i] = (float) (r.nextGaussian() * std);
    }

    private void gauss(Random r, int off, int n, float std) {
        for (int i = 0; i < n; i++) params[off + i] = (float) (r.nextGaussian() * std);
    }

    // ---------------------------------------------------------------- workspace

    final class Work {
        final float[] xin = new float[PC * N];
        final float[][] hs = new float[B + 1][C * N];
        final float[][] nrm = new float[B][C * N];
        final float[][] inv = new float[B][N];
        final float[][] mod = new float[B][C * N];
        final float[][] dwo = new float[B][C * N];
        final float[][] z1 = new float[B][E * N];
        final float[][] s1 = new float[B][E * N];
        final float[][] gb = new float[B][2 * C];
        final float[] hn = new float[C * N];
        final float[] invF = new float[N];
        final float[] out = new float[PC * N];
        final float[] tf = new float[TF];
        final float[] c0 = new float[D];
        final float[] sc = new float[D];
        final float[] txt = new float[D];
        // backward scratch
        final float[] dout = new float[PC * N];
        final float[] dh = new float[C * N];
        final float[] bufA = new float[C * N];
        final float[] bufB = new float[C * N];
        final float[] bufE = new float[E * N];
        final float[] dotbuf = new float[N];
        final float[] dgb = new float[2 * C];
        final float[] dsc = new float[D];
        final float[] g = new float[total];
        double raw;
        int[] tok = new int[0];
        int nt = 0;
    }

    private static float silu(float x) { return x / (1f + (float) Math.exp(-x)); }

    private static float siluGrad(float x) {
        float s = 1f / (1f + (float) Math.exp(-x));
        return s * (1f + x * (1f - s));
    }

    // ---------------------------------------------------------------- primitive ops

    private void pw(float[] p, int wo, int bo, float[] in, int cin, float[] out, int cout) {
        final int n = N;
        for (int o = 0; o < cout; o++) {
            final int ro = o * n;
            final float bias = p[bo + o];
            for (int q = 0; q < n; q++) out[ro + q] = bias;
            final int wr = wo + o * cin;
            int i = 0;
            for (; i + 3 < cin; i += 4) {
                final float w0 = p[wr + i], w1 = p[wr + i + 1], w2 = p[wr + i + 2], w3 = p[wr + i + 3];
                final int r0 = i * n, r1 = r0 + n, r2 = r1 + n, r3 = r2 + n;
                for (int q = 0; q < n; q++)
                    out[ro + q] += w0 * in[r0 + q] + w1 * in[r1 + q] + w2 * in[r2 + q] + w3 * in[r3 + q];
            }
            for (; i < cin; i++) {
                final float w = p[wr + i];
                final int r = i * n;
                for (int q = 0; q < n; q++) out[ro + q] += w * in[r + q];
            }
        }
    }

    private void pwBack(float[] p, float[] g, int wo, int bo, float[] in, int cin,
                        float[] dout, int cout, float[] din) {
        final int n = N;
        if (din != null) Arrays.fill(din, 0, cin * n, 0f);
        for (int o = 0; o < cout; o++) {
            final int ro = o * n;
            float sb = 0f;
            for (int q = 0; q < n; q++) sb += dout[ro + q];
            g[bo + o] += sb;
            final int wr = wo + o * cin;
            for (int i = 0; i < cin; i++) {
                final int ri = i * n;
                float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                int q = 0;
                for (; q + 3 < n; q += 4) {
                    s0 += dout[ro + q] * in[ri + q];
                    s1 += dout[ro + q + 1] * in[ri + q + 1];
                    s2 += dout[ro + q + 2] * in[ri + q + 2];
                    s3 += dout[ro + q + 3] * in[ri + q + 3];
                }
                for (; q < n; q++) s0 += dout[ro + q] * in[ri + q];
                g[wr + i] += s0 + s1 + s2 + s3;
                if (din != null) {
                    final float w = p[wr + i];
                    for (int k = 0; k < n; k++) din[ri + k] += w * dout[ro + k];
                }
            }
        }
    }

    private void dw(float[] p, int wo, int bo, float[] in, float[] out, int dil) {
        for (int c = 0; c < C; c++) {
            final int base = c * N;
            final float b = p[bo + c];
            for (int q = 0; q < N; q++) out[base + q] = b;
            for (int ky = 0; ky < 3; ky++) {
                final int dy = (ky - 1) * dil;
                final int ylo = Math.max(0, -dy), yhi = Math.min(G, G - dy);
                for (int kx = 0; kx < 3; kx++) {
                    final int dx = (kx - 1) * dil;
                    final int xlo = Math.max(0, -dx), xhi = Math.min(G, G - dx);
                    final float w = p[wo + c * 9 + ky * 3 + kx];
                    for (int y = ylo; y < yhi; y++) {
                        final int o = base + y * G;
                        final int s = base + (y + dy) * G + dx;
                        for (int x = xlo; x < xhi; x++) out[o + x] += w * in[s + x];
                    }
                }
            }
        }
    }

    private void dwBack(float[] p, float[] g, int wo, int bo, float[] in, float[] dout, float[] din, int dil) {
        Arrays.fill(din, 0, C * N, 0f);
        for (int c = 0; c < C; c++) {
            final int base = c * N;
            float sb = 0f;
            for (int q = 0; q < N; q++) sb += dout[base + q];
            g[bo + c] += sb;
            for (int ky = 0; ky < 3; ky++) {
                final int dy = (ky - 1) * dil;
                final int ylo = Math.max(0, -dy), yhi = Math.min(G, G - dy);
                for (int kx = 0; kx < 3; kx++) {
                    final int dx = (kx - 1) * dil;
                    final int xlo = Math.max(0, -dx), xhi = Math.min(G, G - dx);
                    final int wi = wo + c * 9 + ky * 3 + kx;
                    final float w = p[wi];
                    float acc = 0f;
                    for (int y = ylo; y < yhi; y++) {
                        final int o = base + y * G;
                        final int s = base + (y + dy) * G + dx;
                        for (int x = xlo; x < xhi; x++) {
                            final float d = dout[o + x];
                            acc += d * in[s + x];
                            din[s + x] += w * d;
                        }
                    }
                    g[wi] += acc;
                }
            }
        }
    }

    private void rms(float[] x, float[] y, float[] inv) {
        Arrays.fill(inv, 0f);
        for (int c = 0; c < C; c++) {
            final int b = c * N;
            for (int q = 0; q < N; q++) inv[q] += x[b + q] * x[b + q];
        }
        for (int q = 0; q < N; q++) inv[q] = 1f / (float) Math.sqrt(inv[q] / C + 1e-6f);
        for (int c = 0; c < C; c++) {
            final int b = c * N;
            for (int q = 0; q < N; q++) y[b + q] = x[b + q] * inv[q];
        }
    }

    /** dx = inv * (dy - y * mean_c(dy*y)) */
    private void rmsBack(float[] y, float[] inv, float[] dy, float[] dx, float[] dot) {
        Arrays.fill(dot, 0f);
        for (int c = 0; c < C; c++) {
            final int b = c * N;
            for (int q = 0; q < N; q++) dot[q] += dy[b + q] * y[b + q];
        }
        for (int q = 0; q < N; q++) dot[q] /= C;
        for (int c = 0; c < C; c++) {
            final int b = c * N;
            for (int q = 0; q < N; q++) dx[b + q] = inv[q] * (dy[b + q] - y[b + q] * dot[q]);
        }
    }

    // ---------------------------------------------------------------- forward / backward

    private void forward(Work w, float[] p, float t) {
        // conditioning
        for (int k = 0; k < TF / 2; k++) {
            final double a = t * Math.PI * (1 << k);
            w.tf[2 * k] = (float) Math.sin(a);
            w.tf[2 * k + 1] = (float) Math.cos(a);
        }
        Arrays.fill(w.txt, 0f);
        if (w.nt > 0) {
            final float s = 1f / w.nt;
            for (int j = 0; j < w.nt; j++) {
                final int row = oEmb + w.tok[j] * D;
                for (int d = 0; d < D; d++) w.txt[d] += p[row + d] * s;
            }
        }
        for (int d = 0; d < D; d++) {
            float a = p[oTimeB + d] + w.txt[d];
            final int r = oTimeW + d * TF;
            for (int k = 0; k < TF; k++) a += p[r + k] * w.tf[k];
            w.c0[d] = a;
            w.sc[d] = silu(a);
        }
        pw(p, oStemW, oStemB, w.xin, PC, w.hs[0], C);
        for (int b = 0; b < B; b++) {
            rms(w.hs[b], w.nrm[b], w.inv[b]);
            for (int j = 0; j < 2 * C; j++) {
                float a = p[oFB[b] + j];
                final int r = oFW[b] + j * D;
                for (int d = 0; d < D; d++) a += p[r + d] * w.sc[d];
                w.gb[b][j] = a;
            }
            final float[] nm = w.nrm[b], md = w.mod[b], gbb = w.gb[b];
            for (int c = 0; c < C; c++) {
                final float sc = 1f + gbb[c], sh = gbb[C + c];
                final int base = c * N;
                for (int q = 0; q < N; q++) md[base + q] = nm[base + q] * sc + sh;
            }
            dw(p, oDwW[b], oDwB[b], md, w.dwo[b], DIL[b % DIL.length]);
            pw(p, oP1W[b], oP1B[b], w.dwo[b], C, w.z1[b], E);
            final float[] z = w.z1[b], s = w.s1[b];
            for (int i = 0; i < E * N; i++) s[i] = silu(z[i]);
            pw(p, oP2W[b], oP2B[b], s, E, w.bufA, C);
            final float[] hin = w.hs[b], hout = w.hs[b + 1], o = w.bufA;
            for (int i = 0; i < C * N; i++) hout[i] = hin[i] + o[i];
        }
        rms(w.hs[B], w.hn, w.invF);
        pw(p, oHeadW, oHeadB, w.hn, C, w.out, PC);
    }

    /** Needs w.dout filled. Accumulates parameter gradients into w.g. */
    private void backward(Work w, float[] p) {
        final float[] g = w.g;
        Arrays.fill(w.dsc, 0f);
        pwBack(p, g, oHeadW, oHeadB, w.hn, C, w.dout, PC, w.bufA);
        rmsBack(w.hn, w.invF, w.bufA, w.dh, w.dotbuf);
        for (int b = B - 1; b >= 0; b--) {
            pwBack(p, g, oP2W[b], oP2B[b], w.s1[b], E, w.dh, C, w.bufE);
            final float[] z = w.z1[b], de = w.bufE;
            for (int i = 0; i < E * N; i++) de[i] *= siluGrad(z[i]);
            pwBack(p, g, oP1W[b], oP1B[b], w.dwo[b], C, de, E, w.bufA);
            dwBack(p, g, oDwW[b], oDwB[b], w.mod[b], w.bufA, w.bufB, DIL[b % DIL.length]);
            // FiLM backward: bufB = dmod
            final float[] dm = w.bufB, nm = w.nrm[b], gbb = w.gb[b], dn = w.bufA;
            for (int c = 0; c < C; c++) {
                final int base = c * N;
                float sg = 0f, sbv = 0f;
                final float sc = 1f + gbb[c];
                for (int q = 0; q < N; q++) {
                    final float d = dm[base + q];
                    sg += d * nm[base + q];
                    sbv += d;
                    dn[base + q] = d * sc;
                }
                w.dgb[c] = sg;
                w.dgb[C + c] = sbv;
            }
            for (int j = 0; j < 2 * C; j++) {
                final float dj = w.dgb[j];
                g[oFB[b] + j] += dj;
                final int r = oFW[b] + j * D;
                for (int d = 0; d < D; d++) {
                    g[r + d] += dj * w.sc[d];
                    w.dsc[d] += p[r + d] * dj;
                }
            }
            rmsBack(nm, w.inv[b], dn, w.bufB, w.dotbuf);
            final float[] dh = w.dh, add = w.bufB;
            for (int i = 0; i < C * N; i++) dh[i] += add[i];
        }
        pwBack(p, g, oStemW, oStemB, w.xin, PC, w.dh, C, null);
        // conditioning backward
        final float inv = w.nt > 0 ? 1f / w.nt : 0f;
        for (int d = 0; d < D; d++) {
            final float dc = w.dsc[d] * siluGrad(w.c0[d]);
            g[oTimeB + d] += dc;
            final int r = oTimeW + d * TF;
            for (int k = 0; k < TF; k++) g[r + k] += dc * w.tf[k];
            for (int j = 0; j < w.nt; j++) g[oEmb + w.tok[j] * D + d] += dc * inv;
        }
    }

    /**
     * One sample. The network predicts the clean image x0 directly (x-prediction, which suits pixel-space
     * patches far better than predicting noise), with x_t = (1-t) x0 + t eps.
     * Loss = scale * wt * mean((x0_hat - x0)^2), wt = min(16, 1/t^2)  (equals the flow-matching v-loss, clamped).
     * Gradients accumulate into w.g. Returns the weighted loss; w.raw holds the plain MSE of x0.
     */
    double lossAndGrad(Work w, float[] p, float[] x0, float[] eps, float t, int[] tok, int nt, float scale) {
        w.tok = tok; w.nt = nt;
        final int n = PC * N;
        for (int i = 0; i < n; i++) w.xin[i] = (1f - t) * x0[i] + t * eps[i];
        forward(w, p, t);
        final float wt = Math.min(16f, 1f / (t * t));
        double loss = 0;
        final float k = 2f * scale * wt / n;
        for (int i = 0; i < n; i++) {
            final float d = w.out[i] - x0[i];
            loss += (double) d * d;
            w.dout[i] = k * d;
        }
        w.raw = loss / n;
        backward(w, p);
        return wt * loss / n;
    }

    // ---------------------------------------------------------------- text

    public int[] tokenize(String text) {
        if (text == null) return new int[0];
        String s = text.toLowerCase().replaceAll("[^\\p{L}\\p{N}]+", " ").trim();
        if (s.isEmpty()) return new int[0];
        List<Integer> out = new ArrayList<>();
        for (String word : s.split(" ")) {
            if (word.isEmpty()) continue;
            out.add(hash(word));
            out.add(hash(word)); // words count double vs. trigrams
            String padded = "<" + word + ">";
            for (int i = 0; i + 3 <= padded.length(); i++) out.add(hash("#" + padded.substring(i, i + 3)));
        }
        int[] r = new int[out.size()];
        for (int i = 0; i < r.length; i++) r[i] = out.get(i);
        return r;
    }

    private int hash(String s) {
        int h = 0x811c9dc5;
        for (int i = 0; i < s.length(); i++) { h ^= s.charAt(i); h *= 16777619; }
        return (h & 0x7fffffff) % V;
    }

    // ---------------------------------------------------------------- image layout helpers

    /** rgb: IMG*IMG*3 bytes (HWC). out: PC*N floats in [-1,1], patch layout. */
    public void rgbToPatch(byte[] rgb, boolean flip, float[] out) {
        for (int gy = 0; gy < G; gy++)
            for (int gx = 0; gx < G; gx++)
                for (int dy = 0; dy < PATCH; dy++)
                    for (int dx = 0; dx < PATCH; dx++) {
                        final int yy = gy * PATCH + dy;
                        int xx = gx * PATCH + dx;
                        if (flip) xx = IMG - 1 - xx;
                        final int src = (yy * IMG + xx) * 3;
                        for (int c = 0; c < 3; c++)
                            out[(c * PATCH * PATCH + dy * PATCH + dx) * N + gy * G + gx] =
                                    ((rgb[src + c] & 0xff) - 127.5f) / 127.5f;
                    }
    }

    /** xp: PC*N floats (patch layout). out: IMG*IMG ARGB ints. */
    public void patchToArgb(float[] xp, int[] out) {
        for (int gy = 0; gy < G; gy++)
            for (int gx = 0; gx < G; gx++)
                for (int dy = 0; dy < PATCH; dy++)
                    for (int dx = 0; dx < PATCH; dx++) {
                        int px = 0xff000000;
                        for (int c = 0; c < 3; c++) {
                            float v = xp[(c * PATCH * PATCH + dy * PATCH + dx) * N + gy * G + gx];
                            int u = (int) ((v * 0.5f + 0.5f) * 255f + 0.5f);
                            if (u < 0) u = 0; else if (u > 255) u = 255;
                            px |= u << (16 - 8 * c);
                        }
                        out[(gy * PATCH + dy) * IMG + gx * PATCH + dx] = px;
                    }
    }

    // ---------------------------------------------------------------- training

    public static int defaultThreads() {
        return Math.max(1, Math.min(4, Runtime.getRuntime().availableProcessors()));
    }

    /**
     * One optimiser step on a batch. x0s are patch-layout images in [-1,1].
     * Returns the mean (unweighted) squared error of the batch.
     */
    public double trainStep(float[][] x0s, int[][] toks, float[] weights, float lr,
                            ExecutorService pool, int threads, Random rnd) throws Exception {
        final int bs = x0s.length;
        threads = Math.max(1, Math.min(threads, bs));
        if (trainWorks == null || trainWorks.length < threads) {
            trainWorks = new Work[threads];
            for (int i = 0; i < threads; i++) trainWorks[i] = new Work();
        }
        final long[] seeds = new long[bs];
        for (int i = 0; i < bs; i++) seeds[i] = rnd.nextLong();
        final boolean[] drop = new boolean[bs];
        for (int i = 0; i < bs; i++) drop[i] = rnd.nextFloat() < 0.12f; // text dropout for classifier-free guidance
        final double[] losses = new double[threads];
        List<Future<?>> fs = new ArrayList<>();
        final float[] p = params;
        for (int ti = 0; ti < threads; ti++) {
            final int tIdx = ti, nThreads = threads;
            final Work w = trainWorks[ti];
            Arrays.fill(w.g, 0f);
            Callable<Object> job = () -> {
                double l = 0;
                for (int i = tIdx; i < bs; i += nThreads) {
                    Random r = new Random(seeds[i]);
                    final int n = PC * N;
                    float[] eps = new float[n];
                    for (int k = 0; k < n; k++) eps[k] = (float) r.nextGaussian();
                    float t = 0.002f + 0.996f * r.nextFloat(); // uniform: keeps low-noise steps well trained (crisp final detail)
                    int[] tk = drop[i] ? new int[0] : toks[i];
                    lossAndGrad(w, p, x0s[i], eps, t, tk, tk.length, weights[i] / bs);
                    l += w.raw;
                }
                losses[tIdx] = l;
                return null;
            };
            if (pool == null || threads == 1) { try { job.call(); } catch (Exception e) { throw e; } }
            else fs.add(pool.submit(job));
        }
        for (Future<?> f : fs) f.get();
        Arrays.fill(grad, 0f);
        for (int ti = 0; ti < threads; ti++) {
            final float[] gw = trainWorks[ti].g;
            for (int i = 0; i < total; i++) grad[i] += gw[i];
        }
        double sq = 0;
        for (int i = 0; i < total; i++) sq += (double) grad[i] * grad[i];
        final double norm = Math.sqrt(sq);
        final float clip = norm > 1.0 ? (float) (1.0 / norm) : 1f;
        step++;
        final float lrEff = lr * Math.min(1f, step / 100f);
        final float b1 = 0.9f, b2 = 0.99f;
        final float bc1 = 1f - (float) Math.pow(b1, step), bc2 = 1f - (float) Math.pow(b2, step);
        final float decay = (float) Math.min(0.995, (1.0 + step) / (10.0 + step));
        for (int i = 0; i < total; i++) {
            final float gi = grad[i] * clip;
            adamM[i] = b1 * adamM[i] + (1 - b1) * gi;
            adamV[i] = b2 * adamV[i] + (1 - b2) * gi * gi;
            params[i] -= lrEff * (adamM[i] / bc1) / ((float) Math.sqrt(adamV[i] / bc2) + 1e-8f);
            ema[i] = decay * ema[i] + (1 - decay) * params[i];
        }
        double l = 0;
        for (double v : losses) l += v;
        return l / bs;
    }

    // ---------------------------------------------------------------- sampling

    public interface StepCallback {
        /** i = steps done (0..n), t = current time (1=noise, 0=clean), xt = current latent, x0 = predicted clean. Return false to cancel. */
        boolean onStep(int i, int n, float t, float[] xt, float[] x0);
    }

    /** Euler sampler for the flow ODE with classifier-free guidance. Uses EMA weights. */
    public synchronized float[] sample(String prompt, int steps, float cfg, long seed,
                          ExecutorService pool, StepCallback cb) throws Exception {
        if (sampleWorks == null) sampleWorks = new Work[]{new Work(), new Work()};
        final int[] tok = tokenize(prompt);
        final boolean useCfg = tok.length > 0 && cfg > 1.01f;
        final int n = PC * N;
        Random r = new Random(seed);
        float[] x = new float[n];
        for (int i = 0; i < n; i++) x[i] = (float) r.nextGaussian();
        float[] x0 = new float[n];
        float[] v = new float[n];
        if (cb != null && !cb.onStep(0, steps, 1f, x, x)) return x;
        final float dt = 1f / steps;
        for (int s = 0; s < steps; s++) {
            final float t = 1f - s * dt;
            final Work wc = sampleWorks[0], wu = sampleWorks[1];
            System.arraycopy(x, 0, wc.xin, 0, n);
            wc.tok = tok; wc.nt = tok.length;
            if (useCfg) {
                System.arraycopy(x, 0, wu.xin, 0, n);
                wu.tok = new int[0]; wu.nt = 0;
                if (pool != null) {
                    Future<?> f = pool.submit(() -> { forward(wu, ema, t); });
                    forward(wc, ema, t);
                    f.get();
                } else { forward(wc, ema, t); forward(wu, ema, t); }
                for (int i = 0; i < n; i++) v[i] = wu.out[i] + cfg * (wc.out[i] - wu.out[i]);
            } else {
                forward(wc, ema, t);
                System.arraycopy(wc.out, 0, v, 0, n);
            }
            // v now holds the (guided) clean-image prediction
            for (int i = 0; i < n; i++) {
                final float e = v[i] < -1f ? -1f : (v[i] > 1f ? 1f : v[i]);
                x0[i] = e;
                x[i] -= dt * (x[i] - e) / t;   // Euler step of the flow ODE, v = (x_t - x0_hat) / t
            }
            final float tn = 1f - (s + 1) * dt;
            if (cb != null && !cb.onStep(s + 1, steps, tn, x, s + 1 == steps ? x : x0)) return x;
        }
        return x;
    }

    // ---------------------------------------------------------------- persistence

    public void save(OutputStream os) throws IOException {
        DataOutputStream out = new DataOutputStream(os);
        out.writeInt(MAGIC);
        out.writeInt(G); out.writeInt(C); out.writeInt(B); out.writeInt(E); out.writeInt(D); out.writeInt(V);
        out.writeLong(step);
        writeFloats(out, params);
        writeFloats(out, ema);
        out.flush();
    }

    public static TinyDiffusion load(InputStream is) throws IOException {
        DataInputStream in = new DataInputStream(is);
        if (in.readInt() != MAGIC) throw new IOException("Not a Tinygen model file");
        int g = in.readInt(), c = in.readInt(), b = in.readInt(), e = in.readInt(), d = in.readInt(), v = in.readInt();
        long st = in.readLong();
        if (g < 4 || g > 64 || c < 1 || c > 256 || b < 1 || b > 32 || e < 1 || e > 1024 || d < 1 || d > 256
                || v < 1 || v > 65536) throw new IOException("Bad model header");
        TinyDiffusion m = new TinyDiffusion(g, c, b, e, d, v, 1);
        readFloats(in, m.params);
        readFloats(in, m.ema);
        m.step = st;
        return m;
    }

    private static void writeFloats(DataOutputStream out, float[] a) throws IOException {
        ByteBuffer bb = ByteBuffer.allocate(a.length * 4).order(ByteOrder.BIG_ENDIAN);
        bb.asFloatBuffer().put(a);
        out.write(bb.array());
    }

    private static void readFloats(DataInputStream in, float[] a) throws IOException {
        byte[] buf = new byte[a.length * 4];
        in.readFully(buf);
        ByteBuffer.wrap(buf).order(ByteOrder.BIG_ENDIAN).asFloatBuffer().get(a);
    }

    // test access
    Work newWork() { return new Work(); }
}
