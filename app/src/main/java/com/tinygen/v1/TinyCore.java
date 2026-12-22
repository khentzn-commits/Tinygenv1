package com.tinygen.v1;

import android.content.Context;

import com.tinygen.v1.data.Dataset;
import com.tinygen.v1.engine.TinyDiffusion;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.util.List;
import java.util.Random;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.ThreadFactory;

/** Owns the model, the dataset, the worker pool and the background training loop. */
public final class TinyCore {

    public interface TrainListener {
        void onProgress(long step, double loss, double stepsPerSec, int doneInRun);
        void onPreview(int[] argb, String caption);
        void onStopped(String reason);
    }

    public final Dataset data;
    public final ExecutorService pool;
    public final int threads = TinyDiffusion.defaultThreads();
    public volatile TinyDiffusion model;
    public volatile TrainListener listener;

    private final File modelFile;
    private Thread trainThread;
    private volatile boolean stopFlag;

    public TinyCore(Context ctx) {
        data = new Dataset(new File(ctx.getFilesDir(), "dataset"));
        modelFile = new File(ctx.getFilesDir(), "model.tgv");
        pool = Executors.newFixedThreadPool(threads, new ThreadFactory() {
            @Override public Thread newThread(Runnable r) {
                Thread t = new Thread(r, "tinygen-worker");
                t.setDaemon(true);
                return t;
            }
        });
    }

    /** Loads the dataset and the saved model (or makes a fresh one). Call off the UI thread. */
    public void init() {
        data.load();
        TinyDiffusion m = null;
        if (modelFile.exists()) {
            try (InputStream in = new BufferedInputStream(new FileInputStream(modelFile))) {
                m = TinyDiffusion.load(in);
            } catch (IOException ignored) { }
        }
        if (m == null) m = TinyDiffusion.create("fast", System.nanoTime());
        model = m;
    }

    public synchronized boolean isTraining() {
        return trainThread != null && trainThread.isAlive();
    }

    public void saveModel() {
        TinyDiffusion m = model;
        if (m == null) return;
        File tmp = new File(modelFile.getPath() + ".tmp");
        try (BufferedOutputStream os = new BufferedOutputStream(new FileOutputStream(tmp))) {
            m.save(os);
        } catch (IOException e) {
            return;
        }
        //noinspection ResultOfMethodCallIgnored
        tmp.renameTo(modelFile);
    }

    public void stopAndWait() {
        Thread t;
        synchronized (this) { t = trainThread; }
        stopFlag = true;
        if (t != null) {
            try { t.join(15000); } catch (InterruptedException ignored) { }
        }
    }

    public void replaceModel(TinyDiffusion m) {
        stopAndWait();
        model = m;
        saveModel();
    }

    public synchronized void startTraining(final int batch, final float lr, final int limit, final boolean flip) {
        if (isTraining()) return;
        stopFlag = false;
        trainThread = new Thread(new Runnable() {
            @Override public void run() { trainLoop(batch, lr, limit, flip); }
        }, "tinygen-train");
        trainThread.setPriority(Thread.NORM_PRIORITY - 1);
        trainThread.start();
    }

    public void stopTraining() { stopFlag = true; }

    private void trainLoop(int batch, float lr, int limit, boolean flip) {
        final TinyDiffusion m = model;
        String reason = "stopped";
        try {
            final Random rnd = new Random(System.nanoTime());
            final int n = TinyDiffusion.PC * m.N;
            final float[][] xs = new float[batch][n];
            final int[][] toks = new int[batch][];
            final float[] ws = new float[batch];
            long t0 = System.nanoTime();
            double ema = -1;
            int done = 0;
            while (!stopFlag && (limit <= 0 || done < limit)) {
                List<Dataset.Item> snap = data.snapshot();
                double total = 0;
                for (Dataset.Item it : snap) total += Math.max(0f, it.weight);
                if (snap.isEmpty() || total <= 0) { reason = "dataset is empty - add images first"; break; }
                for (int i = 0; i < batch; i++) {
                    double r = rnd.nextDouble() * total;
                    Dataset.Item pick = snap.get(snap.size() - 1);
                    for (Dataset.Item it : snap) {
                        r -= Math.max(0f, it.weight);
                        if (r <= 0) { pick = it; break; }
                    }
                    m.rgbToPatch(pick.rgb, flip && rnd.nextBoolean(), xs[i]);
                    toks[i] = m.tokenize(pick.caption);
                    ws[i] = 1f;
                }
                double loss = m.trainStep(xs, toks, ws, lr, pool, threads, rnd);
                done++;
                ema = ema < 0 ? loss : 0.95 * ema + 0.05 * loss;
                double sps = done / Math.max(1e-3, (System.nanoTime() - t0) / 1e9);
                TrainListener l = listener;
                if (l != null) l.onProgress(m.step, ema, sps, done);
                if (m.step % 100 == 0) {
                    saveModel();
                    if (l != null && !snap.isEmpty()) {
                        Dataset.Item pv = snap.get(rnd.nextInt(snap.size()));
                        float[] out = m.sample(pv.caption, 12, 2f, 7, pool, null);
                        int[] argb = new int[m.IMG * m.IMG];
                        m.patchToArgb(out, argb);
                        l.onPreview(argb, pv.caption);
                    }
                }
            }
            if (limit > 0 && done >= limit) reason = "finished " + done + " steps";
        } catch (Exception e) {
            reason = "error: " + e;
        }
        saveModel();
        TrainListener l = listener;
        if (l != null) l.onStopped(reason);
    }
}
