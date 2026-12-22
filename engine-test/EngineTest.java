package com.tinygen.v1.engine;

import java.util.*;
import java.util.concurrent.*;

/** Developer check, no Android needed:  see engine-test/run.sh */
public class EngineTest {

    public static void main(String[] a) throws Exception {
        String mode = a.length > 0 ? a[0] : "grad";
        if (mode.equals("grad")) gradCheck();
        else if (mode.equals("learn")) learn(a.length > 1 ? Integer.parseInt(a[1]) : 400);
        else if (mode.equals("speed")) speed();
    }

    static void gradCheck() {
        // tiny config so it is quick; G=8 means dilations 8,16 fall completely outside the image (edge case)
        TinyDiffusion m = new TinyDiffusion(8, 4, 6, 8, 4, 32, 7);
        m.randomizeAll(11, Float.parseFloat(System.getProperty("std","0.1")));
        TinyDiffusion.Work w = m.newWork();
        Random r = new Random(5);
        int n = TinyDiffusion.PC * m.N;
        float[] x0 = new float[n], eps = new float[n];
        for (int i = 0; i < n; i++) { x0[i] = (float) r.nextGaussian() * 0.5f; eps[i] = (float) r.nextGaussian(); }
        int[] tok = {3, 3, 17, 9};
        float t = 0.37f;
        float scale = n; // sum of squares: bigger numbers, less float noise
        Arrays.fill(w.g, 0f);
        double l0 = m.lossAndGrad(w, m.params, x0, eps, t, tok, tok.length, scale);
        float[] ga = w.g.clone();
        System.out.println("loss(mean sq) = " + l0 + "   params = " + m.paramCount());
        double worst = 0; int worstI = -1, checked = 0;
        Random pr = new Random(1);
        List<Integer> idx = new ArrayList<>();
        for (int i = 0; i < 700; i++) idx.add(pr.nextInt(m.paramCount()));
        for (int i = 0; i < m.paramCount(); i++) if (Math.abs(ga[i]) > 0) { if (pr.nextInt(6) == 0) idx.add(i); }
        for (int i : idx) {
            float orig = m.params[i];
            float h = Float.parseFloat(System.getProperty("h","3e-3"));
            m.params[i] = orig + h;
            Arrays.fill(w.g, 0f);
            double lp = m.lossAndGrad(w, m.params, x0, eps, t, tok, tok.length, scale) * scale;
            m.params[i] = orig - h;
            Arrays.fill(w.g, 0f);
            double lm = m.lossAndGrad(w, m.params, x0, eps, t, tok, tok.length, scale) * scale;
            m.params[i] = orig;
            double num = (lp - lm) / (2 * h);
            double an = ga[i];
            double denom = Math.max(Math.max(Math.abs(num), Math.abs(an)), 1.0);
            double err = Math.abs(num - an) / denom;
            checked++;
            if (err > worst) { worst = err; worstI = i; }
            if (err > 0.005) System.out.printf("  MISMATCH idx %d analytic %.5f numeric %.5f%n", i, an, num);
        }
        System.out.printf("checked %d params, worst relative error %.5f (idx %d)%n", checked, worst, worstI);
        System.out.println(worst < 0.03 ? "GRADIENT CHECK PASSED" : "GRADIENT CHECK FAILED");
        // also the sum of analytic grad magnitudes should be non-trivial
        double s = 0; for (float v : ga) s += Math.abs(v);
        System.out.println("sum |grad| = " + s);
    }

    static byte[] shape(int color, int shapeId, int seedv) {
        int S = 128;
        byte[] b = new byte[S * S * 3];
        int[][] cols = {{230, 40, 40}, {40, 90, 230}, {40, 190, 70}, {240, 210, 40}};
        Random r = new Random(seedv);
        int cx = 64 + r.nextInt(21) - 10, cy = 64 + r.nextInt(21) - 10, rad = 34 + r.nextInt(9);
        for (int y = 0; y < S; y++) for (int x = 0; x < S; x++) {
            boolean in;
            if (shapeId == 0) in = (x - cx) * (x - cx) + (y - cy) * (y - cy) < rad * rad;
            else in = Math.abs(x - cx) < rad && Math.abs(y - cy) < rad;
            int[] c = in ? cols[color] : new int[]{245, 245, 245};
            for (int k = 0; k < 3; k++) b[(y * S + x) * 3 + k] = (byte) c[k];
        }
        return b;
    }

    static void learn(int steps) throws Exception {
        TinyDiffusion m = TinyDiffusion.create("fast", 42);
        String[] cn = {"red", "blue", "green", "yellow"};
        String[] sn = {"circle", "square"};
        List<float[]> imgs = new ArrayList<>(); List<int[]> toks = new ArrayList<>(); List<String> caps = new ArrayList<>();
        for (int c = 0; c < 4; c++) for (int s = 0; s < 2; s++) for (int v = 0; v < 3; v++) {
            float[] x = new float[TinyDiffusion.PC * m.N];
            m.rgbToPatch(shape(c, s, c * 100 + s * 10 + v), v == 2, x);
            imgs.add(x); String cap = cn[c] + " " + sn[s]; caps.add(cap); toks.add(m.tokenize(cap));
        }
        ExecutorService pool = Executors.newFixedThreadPool(TinyDiffusion.defaultThreads());
        Random rnd = new Random(3);
        int bs = 8;
        long t0 = System.currentTimeMillis();
        double avg = 0; int cnt = 0;
        for (int s = 1; s <= steps; s++) {
            float[][] xs = new float[bs][]; int[][] ts = new int[bs][]; float[] ws = new float[bs];
            for (int i = 0; i < bs; i++) { int k = rnd.nextInt(imgs.size()); xs[i] = imgs.get(k); ts[i] = toks.get(k); ws[i] = 1; }
            double l = m.trainStep(xs, ts, ws, 2e-3f, pool, TinyDiffusion.defaultThreads(), rnd);
            avg += l; cnt++;
            if (s % 50 == 0) {
                System.out.printf("step %d  loss %.4f  (%.2f s/step)%n", s, avg / cnt, (System.currentTimeMillis() - t0) / 1000.0 / s);
                avg = 0; cnt = 0;
            }
        }
        // does the prompt steer the output? mean colour of the generated image vs the prompt
        String[] prompts = {"red circle", "blue square", "green circle", "yellow square", "blue circle"};
        for (String p : prompts) {
            float[] out = m.sample(p, 16, 2.0f, 99, pool, null);
            int[] argb = new int[m.IMG * m.IMG];
            m.patchToArgb(out, argb);
            // centre region mean colour
            long R = 0, Gc = 0, Bc = 0; int n = 0;
            for (int y = 54; y < 74; y++) for (int x = 54; x < 74; x++) {
                int px = argb[y * m.IMG + x]; R += (px >> 16) & 255; Gc += (px >> 8) & 255; Bc += px & 255; n++;
            }
            // corner mean (background)
            long cr = 0, cg = 0, cb = 0; int cn2 = 0;
            for (int y = 0; y < 10; y++) for (int x = 0; x < 10; x++) {
                int px = argb[y * m.IMG + x]; cr += (px >> 16) & 255; cg += (px >> 8) & 255; cb += px & 255; cn2++;
            }
            System.out.printf("prompt '%s' -> centre RGB (%d,%d,%d)  corner RGB (%d,%d,%d)%n", p, R / n, Gc / n, Bc / n, cr / cn2, cg / cn2, cb / cn2);
        }
        // save/load roundtrip
        java.io.ByteArrayOutputStream bo = new java.io.ByteArrayOutputStream();
        m.save(bo);
        TinyDiffusion m2 = TinyDiffusion.load(new java.io.ByteArrayInputStream(bo.toByteArray()));
        float[] o1 = m.sample("red circle", 6, 2f, 5, pool, null), o2 = m2.sample("red circle", 6, 2f, 5, pool, null);
        double d = 0; for (int i = 0; i < o1.length; i++) d += Math.abs(o1[i] - o2[i]);
        System.out.println("save/load roundtrip diff = " + d + "  file bytes = " + bo.size());
        // dump one image as ppm for eyeballing
        float[] out = m.sample("red circle", 20, 2f, 1, pool, null);
        int[] argb = new int[m.IMG * m.IMG]; m.patchToArgb(out, argb);
        try (java.io.OutputStream os = new java.io.FileOutputStream("/tmp/tg_red_circle.ppm")) {
            os.write(("P6\n" + m.IMG + " " + m.IMG + "\n255\n").getBytes());
            for (int px : argb) { os.write((px >> 16) & 255); os.write((px >> 8) & 255); os.write(px & 255); }
        }
        pool.shutdown();
    }

    static void speed() throws Exception {
        for (String preset : new String[]{"fast", "balanced"}) {
            TinyDiffusion m = TinyDiffusion.create(preset, 1);
            ExecutorService pool = Executors.newFixedThreadPool(TinyDiffusion.defaultThreads());
            Random rnd = new Random(1);
            float[][] xs = new float[8][]; int[][] ts = new int[8][]; float[] ws = new float[8];
            for (int i = 0; i < 8; i++) { xs[i] = new float[TinyDiffusion.PC * m.N]; ts[i] = m.tokenize("red circle"); ws[i] = 1; }
            m.trainStep(xs, ts, ws, 1e-3f, pool, TinyDiffusion.defaultThreads(), rnd);
            long t0 = System.nanoTime();
            for (int i = 0; i < 3; i++) m.trainStep(xs, ts, ws, 1e-3f, pool, TinyDiffusion.defaultThreads(), rnd);
            double tr = (System.nanoTime() - t0) / 3e9;
            t0 = System.nanoTime();
            m.sample("red circle", 10, 2f, 1, pool, null);
            double sm = (System.nanoTime() - t0) / 1e9;
            System.out.printf("%s: params=%d  train step (batch 8) %.2fs   sample 10 steps w/ CFG %.2fs%n", preset, m.paramCount(), tr, sm);
            pool.shutdown();
        }
    }
}
