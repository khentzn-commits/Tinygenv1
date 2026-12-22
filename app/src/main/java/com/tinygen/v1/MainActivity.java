package com.tinygen.v1;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.ClipData;
import android.content.ContentResolver;
import android.content.ContentValues;
import android.content.DialogInterface;
import android.content.Intent;
import android.database.Cursor;
import android.graphics.Bitmap;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.provider.MediaStore;
import android.provider.OpenableColumns;
import android.text.InputType;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.WindowManager;
import android.widget.ArrayAdapter;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.HorizontalScrollView;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.SeekBar;
import android.widget.Spinner;
import android.widget.TextView;
import android.widget.Toast;

import com.tinygen.v1.data.Dataset;
import com.tinygen.v1.data.DemoData;
import com.tinygen.v1.data.ImageUtil;
import com.tinygen.v1.engine.TinyDiffusion;
import com.tinygen.v1.ui.LossChartView;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;

public class MainActivity extends Activity {

    private static final int REQ_IMAGES = 1, REQ_ZIP = 2, REQ_EXPORT = 3, REQ_IMPORT = 4;

    // palette
    private static final int BG = 0xFF0E1014, CARD = 0xFF181B22, ACCENT = 0xFF7C5CFF, TEXT = 0xFFE9EBF2,
            MUTED = 0xFF8E93A3, GOOD = 0xFF2FBF71, BAD = 0xFFE5484D;

    private final Handler ui = new Handler(Looper.getMainLooper());
    private final Random rnd = new Random();
    private TinyCore core;
    private volatile boolean ready = false;

    private View[] pages;
    private Button[] tabs;

    // generate tab
    private EditText promptBox, seedBox;
    private SeekBar stepsSeek, cfgSeek;
    private TextView stepsLabel, cfgLabel, genStatus, feedbackInfo;
    private Button genBtn, likeBtn, dislikeBtn, saveBtn;
    private CheckBox loopCheck, autoLearnCheck;
    private ImageView noisyView, cleanView;
    private Bitmap noisyBmp, cleanBmp;
    private LinearLayout filmstrip;
    private HorizontalScrollView filmScroll;
    private volatile boolean genRunning = false, genCancel = false;
    private byte[] lastRgb;
    private String lastPrompt = "";
    private int liked = 0, disliked = 0, pendingLikes = 0;

    // train tab
    private TextView trainInfo, trainStatus, previewCaption;
    private SeekBar batchSeek, lrSeek;
    private TextView batchLabel, lrLabel;
    private CheckBox flipCheck;
    private Button trainBtn;
    private LossChartView chart;
    private ImageView previewView;
    private Bitmap previewBmp;

    // data tab
    private TextView dataInfo, importStatus;
    private EditText captionBox;
    private LinearLayout dataList;

    // model tab
    private TextView modelInfo;
    private Spinner presetSpinner;

    // ------------------------------------------------------------------ lifecycle

    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        core = new TinyCore(this);
        setContentView(buildRoot());
        showTab(0);
        setBusyText("Loading model and dataset...");
        new Thread(new Runnable() {
            @Override public void run() {
                core.init();
                ready = true;
                ui.post(new Runnable() {
                    @Override public void run() {
                        setBusyText(null);
                        refreshAll();
                    }
                });
            }
        }).start();
    }

    @Override protected void onStop() {
        super.onStop();
        if (ready && !core.isTraining()) {
            new Thread(new Runnable() {
                @Override public void run() { core.saveModel(); }
            }).start();
        }
    }

    @Override protected void onDestroy() {
        super.onDestroy();
        genCancel = true;
        core.listener = null;
        core.stopTraining();
    }

    // ------------------------------------------------------------------ ui helpers

    private int dp(int v) { return (int) (v * getResources().getDisplayMetrics().density + 0.5f); }

    private GradientDrawable rounded(int color, int radiusDp) {
        GradientDrawable g = new GradientDrawable();
        g.setColor(color);
        g.setCornerRadius(dp(radiusDp));
        return g;
    }

    private TextView text(String s, int sp, int color, boolean bold) {
        TextView t = new TextView(this);
        t.setText(s);
        t.setTextSize(sp);
        t.setTextColor(color);
        if (bold) t.setTypeface(Typeface.DEFAULT, Typeface.BOLD);
        return t;
    }

    private Button button(String s, int color) {
        Button b = new Button(this);
        b.setText(s);
        b.setAllCaps(false);
        b.setTextColor(Color.WHITE);
        b.setBackground(rounded(color, 10));
        b.setPadding(dp(14), dp(8), dp(14), dp(8));
        return b;
    }

    private EditText edit(String hint) {
        EditText e = new EditText(this);
        e.setHint(hint);
        e.setHintTextColor(MUTED);
        e.setTextColor(TEXT);
        e.setTextSize(15);
        e.setBackground(rounded(CARD, 10));
        e.setPadding(dp(12), dp(10), dp(12), dp(10));
        return e;
    }

    private LinearLayout column() {
        LinearLayout l = new LinearLayout(this);
        l.setOrientation(LinearLayout.VERTICAL);
        l.setPadding(dp(16), dp(10), dp(16), dp(24));
        return l;
    }

    private LinearLayout row() {
        LinearLayout l = new LinearLayout(this);
        l.setOrientation(LinearLayout.HORIZONTAL);
        l.setGravity(Gravity.CENTER_VERTICAL);
        return l;
    }

    private LinearLayout.LayoutParams lp(int w, int h, int top) {
        LinearLayout.LayoutParams p = new LinearLayout.LayoutParams(w, h);
        p.topMargin = dp(top);
        return p;
    }

    private LinearLayout.LayoutParams weight(int leftMarginDp) {
        LinearLayout.LayoutParams p = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        p.leftMargin = dp(leftMarginDp);
        return p;
    }

    private CheckBox check(String s, boolean on) {
        CheckBox c = new CheckBox(this);
        c.setText(s);
        c.setTextColor(TEXT);
        c.setChecked(on);
        return c;
    }

    private SeekBar seek(int max, int progress, final Runnable onChange) {
        SeekBar s = new SeekBar(this);
        s.setMax(max);
        s.setProgress(progress);
        s.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override public void onProgressChanged(SeekBar sb, int p, boolean fromUser) { onChange.run(); }
            @Override public void onStartTrackingTouch(SeekBar sb) { }
            @Override public void onStopTrackingTouch(SeekBar sb) { }
        });
        return s;
    }

    private ScrollView scroll(View content) {
        ScrollView sv = new ScrollView(this);
        sv.setFillViewport(true);
        sv.addView(content);
        return sv;
    }

    private void toast(final String s) {
        ui.post(new Runnable() { @Override public void run() { Toast.makeText(MainActivity.this, s, Toast.LENGTH_SHORT).show(); } });
    }

    private void setBusyText(String s) {
        if (genStatus == null) return;
        genStatus.setText(s == null ? "Ready. Type a prompt and press Generate." : s);
    }

    // ------------------------------------------------------------------ root + tabs

    private View buildRoot() {
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(BG);

        LinearLayout header = column();
        header.setPadding(dp(16), dp(14), dp(16), dp(6));
        header.addView(text("Tinygenv1", 24, TEXT, true));
        header.addView(text("on-device diffusion  -  128x128  -  trains on your phone", 12, MUTED, false));
        root.addView(header);

        FrameLayout content = new FrameLayout(this);
        pages = new View[]{buildGenerate(), buildTrain(), buildData(), buildModel()};
        for (View p : pages) content.addView(p, new FrameLayout.LayoutParams(-1, -1));
        root.addView(content, new LinearLayout.LayoutParams(-1, 0, 1f));

        LinearLayout bar = row();
        bar.setBackgroundColor(CARD);
        String[] names = {"Generate", "Train", "Data", "Model"};
        tabs = new Button[4];
        for (int i = 0; i < 4; i++) {
            final int idx = i;
            Button t = new Button(this);
            t.setText(names[i]);
            t.setAllCaps(false);
            t.setTextSize(14);
            t.setBackgroundColor(Color.TRANSPARENT);
            t.setOnClickListener(new View.OnClickListener() {
                @Override public void onClick(View v) { showTab(idx); }
            });
            tabs[i] = t;
            bar.addView(t, new LinearLayout.LayoutParams(0, dp(52), 1f));
        }
        root.addView(bar, new LinearLayout.LayoutParams(-1, -2));
        return root;
    }

    private void showTab(int i) {
        for (int k = 0; k < pages.length; k++) {
            pages[k].setVisibility(k == i ? View.VISIBLE : View.GONE);
            tabs[k].setTextColor(k == i ? ACCENT : MUTED);
            tabs[k].setTypeface(Typeface.DEFAULT, k == i ? Typeface.BOLD : Typeface.NORMAL);
        }
        if (ready) refreshAll();
    }

    private void refreshAll() {
        int n = core.data.size();
        TinyDiffusion m = core.model;
        String mi = m == null ? "no model" : String.format(Locale.US, "%s model, %,d parameters, %,d steps trained",
                m.presetName(), m.paramCount(), m.step);
        trainInfo.setText(String.format(Locale.US, "Dataset: %d images   |   %s", n, mi));
        dataInfo.setText(String.format(Locale.US, "%d images (%d liked from feedback). Max %d.", n, core.data.likedCount(), Dataset.MAX_ITEMS));
        modelInfo.setText(mi + "\n\nThreads: " + core.threads + "\nImage size: 128 x 128 (32 x 32 grid of 4x4 patches)");
        if (m != null) presetSpinner.setSelection("balanced".equals(m.presetName()) ? 1 : 0);
        updateFeedbackInfo();
        refreshDataList();
    }

    // ------------------------------------------------------------------ GENERATE tab

    private View buildGenerate() {
        LinearLayout col = column();

        promptBox = edit("Describe the image, e.g.  red circle");
        promptBox.setInputType(InputType.TYPE_CLASS_TEXT);
        promptBox.setText("red circle");
        col.addView(promptBox, lp(-1, -2, 0));

        stepsLabel = text("", 13, MUTED, false);
        stepsSeek = seek(46, 16, new Runnable() { @Override public void run() { stepsLabel.setText("Denoising steps: " + (4 + stepsSeek.getProgress())); } });
        col.addView(stepsLabel, lp(-2, -2, 12));
        col.addView(stepsSeek, lp(-1, -2, 0));
        stepsLabel.setText("Denoising steps: 20");

        cfgLabel = text("", 13, MUTED, false);
        cfgSeek = seek(80, 20, new Runnable() { @Override public void run() { cfgLabel.setText(String.format(Locale.US, "Prompt strength (guidance): %.1f", cfgSeek.getProgress() / 10f)); } });
        col.addView(cfgLabel, lp(-2, -2, 6));
        col.addView(cfgSeek, lp(-1, -2, 0));
        cfgLabel.setText("Prompt strength (guidance): 2.0");

        seedBox = edit("Seed (blank = random)");
        seedBox.setInputType(InputType.TYPE_CLASS_NUMBER);
        col.addView(seedBox, lp(-1, -2, 8));

        genBtn = button("Generate", ACCENT);
        genBtn.setOnClickListener(new View.OnClickListener() { @Override public void onClick(View v) { onGenerateClicked(); } });
        col.addView(genBtn, lp(-1, -2, 10));

        loopCheck = check("Always-on loop: generate the next image after each rating", false);
        autoLearnCheck = check("Auto-learn: fine-tune after every 3 likes", true);
        col.addView(loopCheck, lp(-2, -2, 4));
        col.addView(autoLearnCheck, lp(-2, -2, 0));

        int side = (getResources().getDisplayMetrics().widthPixels - dp(32) - dp(10)) / 2;
        noisyBmp = Bitmap.createBitmap(128, 128, Bitmap.Config.ARGB_8888);
        cleanBmp = Bitmap.createBitmap(128, 128, Bitmap.Config.ARGB_8888);
        noisyBmp.eraseColor(0xFF20242C);
        cleanBmp.eraseColor(0xFF20242C);
        noisyView = new ImageView(this);
        cleanView = new ImageView(this);
        noisyView.setImageBitmap(noisyBmp);
        cleanView.setImageBitmap(cleanBmp);
        noisyView.setScaleType(ImageView.ScaleType.FIT_CENTER);
        cleanView.setScaleType(ImageView.ScaleType.FIT_CENTER);

        LinearLayout labels = row();
        labels.addView(text("Current (noisy)", 12, MUTED, false), weight(0));
        labels.addView(text("Model's guess of the final image", 12, MUTED, false), weight(10));
        col.addView(labels, lp(-1, -2, 12));
        LinearLayout imgs = row();
        imgs.addView(noisyView, new LinearLayout.LayoutParams(side, side));
        LinearLayout.LayoutParams p2 = new LinearLayout.LayoutParams(side, side);
        p2.leftMargin = dp(10);
        imgs.addView(cleanView, p2);
        col.addView(imgs, lp(-1, -2, 4));

        genStatus = text("Loading...", 13, TEXT, false);
        col.addView(genStatus, lp(-1, -2, 8));

        col.addView(text("Denoising timeline (model's guess at every step)", 12, MUTED, false), lp(-2, -2, 10));
        filmScroll = new HorizontalScrollView(this);
        filmstrip = row();
        filmScroll.addView(filmstrip);
        col.addView(filmScroll, lp(-1, dp(84), 4));

        col.addView(text("Teach it (feedback loop)", 14, TEXT, true), lp(-2, -2, 14));
        LinearLayout fb = row();
        likeBtn = button("Like", GOOD);
        dislikeBtn = button("Dislike", BAD);
        saveBtn = button("Save PNG", 0xFF3A3F4C);
        likeBtn.setOnClickListener(new View.OnClickListener() { @Override public void onClick(View v) { onFeedback(true); } });
        dislikeBtn.setOnClickListener(new View.OnClickListener() { @Override public void onClick(View v) { onFeedback(false); } });
        saveBtn.setOnClickListener(new View.OnClickListener() { @Override public void onClick(View v) { saveImage(); } });
        fb.addView(likeBtn, weight(0));
        fb.addView(dislikeBtn, weight(8));
        fb.addView(saveBtn, weight(8));
        col.addView(fb, lp(-1, -2, 4));
        setFeedbackEnabled(false);
        feedbackInfo = text("", 12, MUTED, false);
        col.addView(feedbackInfo, lp(-1, -2, 4));
        col.addView(text("Like = the image + prompt joins the training set (counted double) and the model is fine-tuned on it. "
                + "Dislike = it is thrown away and never learned.", 11, MUTED, false), lp(-1, -2, 2));
        return scroll(col);
    }

    private void setFeedbackEnabled(boolean on) {
        likeBtn.setEnabled(on);
        dislikeBtn.setEnabled(on);
        saveBtn.setEnabled(on);
        likeBtn.setAlpha(on ? 1f : 0.4f);
        dislikeBtn.setAlpha(on ? 1f : 0.4f);
        saveBtn.setAlpha(on ? 1f : 0.4f);
    }

    private void updateFeedbackInfo() {
        if (feedbackInfo == null) return;
        feedbackInfo.setText(String.format(Locale.US, "Liked %d   Disliked %d   |   likes waiting for next fine-tune: %d/3",
                liked, disliked, pendingLikes));
    }

    private void onGenerateClicked() {
        if (!ready) { toast("Still loading"); return; }
        if (genRunning) { genCancel = true; return; }
        startGenerate();
    }

    private void startGenerate() {
        final TinyDiffusion m = core.model;
        final String prompt = promptBox.getText().toString().trim();
        final int steps = 4 + stepsSeek.getProgress();
        final float cfg = cfgSeek.getProgress() / 10f;
        long sd;
        String s = seedBox.getText().toString().trim();
        try { sd = s.isEmpty() ? rnd.nextLong() : Long.parseLong(s); } catch (NumberFormatException e) { sd = rnd.nextLong(); }
        final long seed = sd;
        genRunning = true;
        genCancel = false;
        genBtn.setText("Stop");
        setFeedbackEnabled(false);
        filmstrip.removeAllViews();
        lastRgb = null;
        new Thread(new Runnable() {
            @Override public void run() {
                final int[] tmp = new int[m.IMG * m.IMG];
                final long[] last = {System.nanoTime()};
                final float[][] finalX = new float[1][];
                try {
                    m.sample(prompt, steps, cfg, seed, core.pool, new TinyDiffusion.StepCallback() {
                        @Override public boolean onStep(final int i, final int n, final float t, float[] xt, float[] x0) {
                            final int[] noisy = new int[tmp.length];
                            final int[] clean = new int[tmp.length];
                            m.patchToArgb(xt, noisy);
                            m.patchToArgb(x0, clean);
                            long now = System.nanoTime();
                            final double ms = (now - last[0]) / 1e6;
                            last[0] = now;
                            if (i == n) finalX[0] = xt.clone();
                            ui.post(new Runnable() {
                                @Override public void run() {
                                    noisyBmp.setPixels(noisy, 0, 128, 0, 0, 128, 128);
                                    cleanBmp.setPixels(clean, 0, 128, 0, 0, 128, 128);
                                    noisyView.invalidate();
                                    cleanView.invalidate();
                                    genStatus.setText(String.format(Locale.US, "Step %d / %d    noise level %.0f%%    %.0f ms/step",
                                            i, n, t * 100f, i == 0 ? 0 : ms));
                                    if (i > 0) addThumb(clean);
                                }
                            });
                            return !genCancel;
                        }
                    });
                } catch (final Exception e) {
                    toast("Generation failed: " + e);
                }
                final boolean ok = !genCancel && finalX[0] != null;
                if (ok) {
                    int[] argb = new int[m.IMG * m.IMG];
                    m.patchToArgb(finalX[0], argb);
                    lastRgb = ImageUtil.argbToRgb(argb);
                    lastPrompt = prompt;
                }
                ui.post(new Runnable() {
                    @Override public void run() {
                        genRunning = false;
                        genBtn.setText("Generate");
                        if (ok) {
                            setFeedbackEnabled(true);
                            genStatus.setText("Done. Rate it to teach the model.");
                        } else {
                            genStatus.setText("Stopped.");
                        }
                    }
                });
            }
        }, "tinygen-sample").start();
    }

    private void addThumb(int[] argb) {
        ImageView iv = new ImageView(this);
        iv.setImageBitmap(Bitmap.createBitmap(argb, 128, 128, Bitmap.Config.ARGB_8888));
        LinearLayout.LayoutParams p = new LinearLayout.LayoutParams(dp(72), dp(72));
        p.rightMargin = dp(6);
        filmstrip.addView(iv, p);
        filmScroll.post(new Runnable() { @Override public void run() { filmScroll.fullScroll(View.FOCUS_RIGHT); } });
    }

    private void onFeedback(boolean like) {
        if (lastRgb == null) return;
        if (like) {
            core.data.add(lastRgb, lastPrompt, 2f, true);
            liked++;
            pendingLikes++;
            toast("Added to training set");
            if (autoLearnCheck.isChecked() && pendingLikes >= 3 && !core.isTraining()) {
                pendingLikes = 0;
                core.listener = trainListener;
                core.startTraining(8, 4e-4f, 60, true);
                trainBtn.setText("Stop training");
                getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
                toast("Fine-tuning on your likes (60 steps)");
            }
        } else {
            disliked++;
        }
        lastRgb = null;
        setFeedbackEnabled(false);
        updateFeedbackInfo();
        refreshDataList();
        if (loopCheck.isChecked() && !genRunning) startGenerate();
    }

    private void saveImage() {
        if (lastRgb == null) return;
        try {
            Bitmap bmp = ImageUtil.rgbToBitmap(lastRgb);
            Bitmap big = Bitmap.createScaledBitmap(bmp, 512, 512, false);
            ContentValues cv = new ContentValues();
            cv.put(MediaStore.Images.Media.DISPLAY_NAME, "tinygen_" + System.currentTimeMillis() + ".png");
            cv.put(MediaStore.Images.Media.MIME_TYPE, "image/png");
            cv.put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/Tinygen");
            Uri uri = getContentResolver().insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, cv);
            if (uri == null) throw new IOException("no uri");
            try (OutputStream os = getContentResolver().openOutputStream(uri)) {
                big.compress(Bitmap.CompressFormat.PNG, 100, os);
            }
            toast("Saved to Pictures/Tinygen (512px upscaled)");
        } catch (Exception e) {
            toast("Save failed: " + e);
        }
    }

    // ------------------------------------------------------------------ TRAIN tab

    private final TinyCore.TrainListener trainListener = new TinyCore.TrainListener() {
        @Override public void onProgress(final long step, final double loss, final double sps, final int done) {
            ui.post(new Runnable() {
                @Override public void run() {
                    chart.add((float) loss);
                    trainStatus.setText(String.format(Locale.US, "step %d    loss %.4f    %.2f steps/s", step, loss, sps));
                }
            });
        }

        @Override public void onPreview(final int[] argb, final String caption) {
            ui.post(new Runnable() {
                @Override public void run() {
                    previewBmp.setPixels(argb, 0, 128, 0, 0, 128, 128);
                    previewView.invalidate();
                    previewCaption.setText("Preview for: \"" + caption + "\"  (refreshes every 100 steps)");
                }
            });
        }

        @Override public void onStopped(final String reason) {
            ui.post(new Runnable() {
                @Override public void run() {
                    trainBtn.setText("Start training");
                    getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
                    trainStatus.setText("Training " + reason + ". Model saved.");
                    refreshAll();
                }
            });
        }
    };

    private View buildTrain() {
        LinearLayout col = column();
        trainInfo = text("", 13, TEXT, false);
        col.addView(trainInfo, lp(-1, -2, 0));

        batchLabel = text("Batch size: 8", 13, MUTED, false);
        batchSeek = seek(15, 7, new Runnable() { @Override public void run() { batchLabel.setText("Batch size: " + (1 + batchSeek.getProgress())); } });
        col.addView(batchLabel, lp(-2, -2, 12));
        col.addView(batchSeek, lp(-1, -2, 0));

        lrLabel = text("", 13, MUTED, false);
        lrSeek = seek(100, 55, new Runnable() { @Override public void run() { lrLabel.setText(String.format(Locale.US, "Learning rate: %.5f", currentLr())); } });
        col.addView(lrLabel, lp(-2, -2, 6));
        col.addView(lrSeek, lp(-1, -2, 0));
        lrLabel.setText(String.format(Locale.US, "Learning rate: %.5f", currentLr()));

        flipCheck = check("Random horizontal flip (more variety from few images)", true);
        col.addView(flipCheck, lp(-2, -2, 4));

        trainBtn = button("Start training", ACCENT);
        trainBtn.setOnClickListener(new View.OnClickListener() { @Override public void onClick(View v) { onTrainClicked(); } });
        col.addView(trainBtn, lp(-1, -2, 8));

        trainStatus = text("Idle. Add images in the Data tab (or the demo shapes) and press Start.", 13, TEXT, false);
        col.addView(trainStatus, lp(-1, -2, 8));

        chart = new LossChartView(this);
        chart.setBackground(rounded(CARD, 10));
        col.addView(chart, lp(-1, dp(150), 8));

        previewBmp = Bitmap.createBitmap(128, 128, Bitmap.Config.ARGB_8888);
        previewBmp.eraseColor(0xFF20242C);
        previewView = new ImageView(this);
        previewView.setImageBitmap(previewBmp);
        col.addView(previewView, lp(dp(200), dp(200), 10));
        previewCaption = text("Sample previews appear here while training.", 12, MUTED, false);
        col.addView(previewCaption, lp(-1, -2, 4));
        col.addView(text("Keep the app open while training (the screen stays on). The model auto-saves every 100 steps, "
                + "so you can stop any time. Expect roughly 1 to 2 seconds per step at batch 8 on a mid-range phone.", 11, MUTED, false), lp(-1, -2, 8));
        return scroll(col);
    }

    private float currentLr() {
        return (float) (2e-4 * Math.pow(20.0, lrSeek.getProgress() / 100.0));
    }

    private void onTrainClicked() {
        if (!ready) return;
        if (core.isTraining()) {
            core.stopTraining();
            trainBtn.setText("Stopping...");
            return;
        }
        if (core.data.size() == 0) { toast("Add images first (Data tab)"); return; }
        chart.clear();
        core.listener = trainListener;
        core.startTraining(1 + batchSeek.getProgress(), currentLr(), 0, flipCheck.isChecked());
        trainBtn.setText("Stop training");
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
    }

    // ------------------------------------------------------------------ DATA tab

    private View buildData() {
        LinearLayout col = column();
        dataInfo = text("", 13, TEXT, false);
        col.addView(dataInfo, lp(-1, -2, 0));

        captionBox = edit("Caption for this import (blank = use file names)");
        col.addView(captionBox, lp(-1, -2, 10));

        LinearLayout r1 = row();
        Button addImg = button("Add images", ACCENT);
        Button addZip = button("Import ZIP", ACCENT);
        addImg.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) {
                Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
                i.addCategory(Intent.CATEGORY_OPENABLE);
                i.setType("image/*");
                i.putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true);
                startActivityForResult(i, REQ_IMAGES);
            }
        });
        addZip.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) {
                Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
                i.addCategory(Intent.CATEGORY_OPENABLE);
                i.setType("*/*");
                i.putExtra(Intent.EXTRA_MIME_TYPES, new String[]{"application/zip", "application/x-zip-compressed", "application/octet-stream"});
                startActivityForResult(i, REQ_ZIP);
            }
        });
        r1.addView(addImg, weight(0));
        r1.addView(addZip, weight(8));
        col.addView(r1, lp(-1, -2, 8));

        LinearLayout r2 = row();
        Button demo = button("Add demo shapes", 0xFF3A3F4C);
        Button clear = button("Clear all", BAD);
        demo.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) {
                if (!ready) return;
                new Thread(new Runnable() {
                    @Override public void run() {
                        int n = DemoData.addTo(core.data);
                        toast("Added " + n + " demo images (captions like \"red circle\")");
                        ui.post(new Runnable() { @Override public void run() { refreshAll(); } });
                    }
                }).start();
            }
        });
        clear.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) {
                new AlertDialog.Builder(MainActivity.this).setTitle("Delete all training images?")
                        .setPositiveButton("Delete", new DialogInterface.OnClickListener() {
                            @Override public void onClick(DialogInterface d, int w) { core.data.clear(); refreshAll(); }
                        }).setNegativeButton("Cancel", null).show();
            }
        });
        r2.addView(demo, weight(0));
        r2.addView(clear, weight(8));
        col.addView(r2, lp(-1, -2, 6));

        importStatus = text("", 12, MUTED, false);
        col.addView(importStatus, lp(-1, -2, 6));
        col.addView(text("Captions teach the model what words mean. Name files like  red_circle_01.png  or put a "
                + "captions.csv (filename,caption) inside a ZIP. Pictures are centre-cropped to a square and shrunk to 128x128.", 11, MUTED, false), lp(-1, -2, 2));

        col.addView(text("Latest images (tap to edit caption or delete)", 13, TEXT, true), lp(-2, -2, 12));
        dataList = new LinearLayout(this);
        dataList.setOrientation(LinearLayout.VERTICAL);
        col.addView(dataList, lp(-1, -2, 4));
        return scroll(col);
    }

    private void refreshDataList() {
        if (dataList == null || !ready) return;
        dataList.removeAllViews();
        List<Dataset.Item> all = core.data.snapshot();
        int from = Math.max(0, all.size() - 60);
        for (int i = all.size() - 1; i >= from; i--) {
            final Dataset.Item it = all.get(i);
            LinearLayout r = row();
            r.setBackground(rounded(CARD, 10));
            r.setPadding(dp(8), dp(8), dp(8), dp(8));
            ImageView iv = new ImageView(this);
            iv.setImageBitmap(ImageUtil.rgbToBitmap(it.rgb));
            r.addView(iv, new LinearLayout.LayoutParams(dp(56), dp(56)));
            String cap = it.caption.isEmpty() ? "(no caption)" : it.caption;
            TextView tv = text(cap + (it.liked ? "   [liked x2]" : ""), 14, TEXT, false);
            LinearLayout.LayoutParams tp = new LinearLayout.LayoutParams(0, -2, 1f);
            tp.leftMargin = dp(12);
            r.addView(tv, tp);
            r.setOnClickListener(new View.OnClickListener() { @Override public void onClick(View v) { editItem(it); } });
            dataList.addView(r, lp(-1, -2, 6));
        }
    }

    private void editItem(final Dataset.Item it) {
        final EditText e = new EditText(this);
        e.setText(it.caption);
        new AlertDialog.Builder(this).setTitle("Caption").setView(e)
                .setPositiveButton("Save", new DialogInterface.OnClickListener() {
                    @Override public void onClick(DialogInterface d, int w) { core.data.update(it, e.getText().toString()); refreshDataList(); }
                })
                .setNeutralButton("Delete", new DialogInterface.OnClickListener() {
                    @Override public void onClick(DialogInterface d, int w) { core.data.remove(it.id); refreshAll(); }
                })
                .setNegativeButton("Cancel", null).show();
    }

    // ------------------------------------------------------------------ MODEL tab

    private View buildModel() {
        LinearLayout col = column();
        modelInfo = text("", 13, TEXT, false);
        col.addView(modelInfo, lp(-1, -2, 0));

        col.addView(text("New model size", 13, MUTED, false), lp(-2, -2, 14));
        presetSpinner = new Spinner(this);
        presetSpinner.setAdapter(new ArrayAdapter<>(this, android.R.layout.simple_spinner_dropdown_item,
                new String[]{"Fast  (109k params, quicker)", "Balanced  (220k params, more detail)"}));
        col.addView(presetSpinner, lp(-1, -2, 0));

        Button fresh = button("Create new model (erases learning)", BAD);
        fresh.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) {
                new AlertDialog.Builder(MainActivity.this).setTitle("Replace the current model with an untrained one?")
                        .setPositiveButton("Replace", new DialogInterface.OnClickListener() {
                            @Override public void onClick(DialogInterface d, int w) {
                                final String preset = presetSpinner.getSelectedItemPosition() == 1 ? "balanced" : "fast";
                                new Thread(new Runnable() {
                                    @Override public void run() {
                                        core.replaceModel(TinyDiffusion.create(preset, System.nanoTime()));
                                        toast("New " + preset + " model created");
                                        ui.post(new Runnable() { @Override public void run() { chart.clear(); refreshAll(); } });
                                    }
                                }).start();
                            }
                        }).setNegativeButton("Cancel", null).show();
            }
        });
        col.addView(fresh, lp(-1, -2, 8));

        LinearLayout r = row();
        Button exp = button("Export model", ACCENT);
        Button imp = button("Import model", ACCENT);
        exp.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) {
                Intent i = new Intent(Intent.ACTION_CREATE_DOCUMENT);
                i.addCategory(Intent.CATEGORY_OPENABLE);
                i.setType("application/octet-stream");
                i.putExtra(Intent.EXTRA_TITLE, "tinygenv1.tgv");
                startActivityForResult(i, REQ_EXPORT);
            }
        });
        imp.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) {
                Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
                i.addCategory(Intent.CATEGORY_OPENABLE);
                i.setType("*/*");
                startActivityForResult(i, REQ_IMPORT);
            }
        });
        r.addView(exp, weight(0));
        r.addView(imp, weight(8));
        col.addView(r, lp(-1, -2, 14));

        col.addView(text("How it works", 14, TEXT, true), lp(-2, -2, 18));
        col.addView(text(
                "Architecture: a tiny rectified-flow diffusion model built for CPUs.\n"
              + "- 4x4 space-to-depth patchify: 128x128x3 becomes a 32x32 grid with 48 channels, so every layer is 16x cheaper than working on raw pixels.\n"
              + "- Blocks use dilated depthwise 3x3 convolutions plus small pointwise MLPs (MobileNet style) with dilations 1-2-4-8-16 for a wide view at very low cost.\n"
              + "- Time and your prompt steer every block through FiLM scale and shift.\n"
              + "- Prompts are hashed words and letter-triplets, so there is no vocabulary file and typos still work.\n"
              + "- The network predicts the clean image; sampling is an Euler flow solver with classifier-free guidance. You watch each step live.\n"
              + "- Training uses Adam with an EMA copy of the weights for sampling.\n\n"
              + "It learns only from what you give it, so it will draw things like your training images, not anything on the internet. "
              + "Start with the demo shapes to see it work in a few minutes, then train on your own pictures with captions.",
                12, MUTED, false), lp(-1, -2, 4));
        return scroll(col);
    }

    // ------------------------------------------------------------------ import / export

    @Override protected void onActivityResult(int req, int res, final Intent data) {
        super.onActivityResult(req, res, data);
        if (res != RESULT_OK || data == null || !ready) return;
        if (req == REQ_IMAGES) {
            final String cap = captionBox.getText().toString().trim();
            final java.util.ArrayList<Uri> uris = new java.util.ArrayList<>();
            ClipData cd = data.getClipData();
            if (cd != null) { for (int i = 0; i < cd.getItemCount(); i++) uris.add(cd.getItemAt(i).getUri()); }
            else if (data.getData() != null) uris.add(data.getData());
            runImport(new Runnable() { @Override public void run() { importImages(uris, cap); } });
        } else if (req == REQ_ZIP) {
            final Uri uri = data.getData();
            final String cap = captionBox.getText().toString().trim();
            if (uri != null) runImport(new Runnable() { @Override public void run() { importZip(uri, cap); } });
        } else if (req == REQ_EXPORT) {
            final Uri uri = data.getData();
            if (uri == null) return;
            new Thread(new Runnable() {
                @Override public void run() {
                    try (OutputStream os = new BufferedOutputStream(getContentResolver().openOutputStream(uri))) {
                        core.model.save(os);
                        toast("Model exported");
                    } catch (Exception e) { toast("Export failed: " + e); }
                }
            }).start();
        } else if (req == REQ_IMPORT) {
            final Uri uri = data.getData();
            if (uri == null) return;
            new Thread(new Runnable() {
                @Override public void run() {
                    try (InputStream in = new BufferedInputStream(getContentResolver().openInputStream(uri))) {
                        TinyDiffusion m = TinyDiffusion.load(in);
                        core.replaceModel(m);
                        toast("Model imported (" + m.presetName() + ", " + m.step + " steps)");
                        ui.post(new Runnable() { @Override public void run() { refreshAll(); } });
                    } catch (Exception e) { toast("Import failed: " + e.getMessage()); }
                }
            }).start();
        }
    }

    private void runImport(final Runnable job) {
        importStatus.setText("Importing...");
        new Thread(new Runnable() {
            @Override public void run() {
                job.run();
                ui.post(new Runnable() { @Override public void run() { refreshAll(); } });
            }
        }).start();
    }

    private void setImportStatus(final String s) {
        ui.post(new Runnable() { @Override public void run() { importStatus.setText(s); } });
    }

    private String displayName(Uri uri) {
        try (Cursor c = getContentResolver().query(uri, new String[]{OpenableColumns.DISPLAY_NAME}, null, null, null)) {
            if (c != null && c.moveToFirst()) return c.getString(0);
        } catch (Exception ignored) { }
        return uri.getLastPathSegment();
    }

    private void importImages(List<Uri> uris, String fixedCaption) {
        int ok = 0, bad = 0;
        ContentResolver cr = getContentResolver();
        for (Uri u : uris) {
            try {
                byte[] rgb = ImageUtil.decodeToRgb(cr, u);
                String cap = fixedCaption.isEmpty() ? ImageUtil.captionFromName(displayName(u)) : fixedCaption;
                if (rgb != null && core.data.add(rgb, cap, 1f, false) != null) ok++; else bad++;
            } catch (Exception e) { bad++; }
            setImportStatus("Imported " + ok + " / " + uris.size() + (bad > 0 ? "  (" + bad + " skipped)" : ""));
        }
        setImportStatus("Done: " + ok + " images added" + (bad > 0 ? ", " + bad + " could not be read" : ""));
    }

    private void importZip(Uri uri, String fixedCaption) {
        ContentResolver cr = getContentResolver();
        Map<String, String> caps = new HashMap<>();
        // pass 1: look for a captions file (captions.csv / captions.tsv / captions.txt)
        try (ZipInputStream zin = new ZipInputStream(new BufferedInputStream(cr.openInputStream(uri)))) {
            ZipEntry e;
            while ((e = zin.getNextEntry()) != null) {
                String low = e.getName().toLowerCase(Locale.US);
                String base = low.substring(low.lastIndexOf('/') + 1);
                if (!e.isDirectory() && (base.equals("captions.csv") || base.equals("captions.tsv") || base.equals("captions.txt"))) {
                    String content = new String(ImageUtil.readAll(zin, 8 * 1024 * 1024), "UTF-8");
                    for (String line : content.split("\r?\n")) {
                        int cut = line.indexOf('\t');
                        if (cut < 0) cut = line.indexOf(',');
                        if (cut <= 0) continue;
                        String f = line.substring(0, cut).trim().toLowerCase(Locale.US);
                        f = f.substring(f.lastIndexOf('/') + 1);
                        String c = line.substring(cut + 1).trim();
                        if (c.length() > 1 && c.startsWith("\"") && c.endsWith("\"")) c = c.substring(1, c.length() - 1);
                        caps.put(f, c);
                    }
                }
            }
        } catch (Exception e) {
            setImportStatus("Could not read ZIP: " + e.getMessage());
            return;
        }
        // pass 2: images
        int ok = 0, bad = 0;
        try (ZipInputStream zin = new ZipInputStream(new BufferedInputStream(cr.openInputStream(uri)))) {
            ZipEntry e;
            while ((e = zin.getNextEntry()) != null) {
                if (e.isDirectory()) continue;
                String name = e.getName();
                String low = name.toLowerCase(Locale.US);
                if (!(low.endsWith(".png") || low.endsWith(".jpg") || low.endsWith(".jpeg") || low.endsWith(".webp") || low.endsWith(".bmp") || low.endsWith(".gif"))) continue;
                if (low.contains("__macosx") || low.substring(low.lastIndexOf('/') + 1).startsWith("._")) continue;
                if (core.data.size() >= Dataset.MAX_ITEMS) { setImportStatus("Dataset is full (" + Dataset.MAX_ITEMS + ")"); break; }
                try {
                    byte[] rgb = ImageUtil.decodeToRgb(ImageUtil.readAll(zin, ImageUtil.MAX_BYTES));
                    String base = low.substring(low.lastIndexOf('/') + 1);
                    String cap;
                    if (!fixedCaption.isEmpty()) cap = fixedCaption;
                    else if (caps.containsKey(base)) cap = caps.get(base);
                    else {
                        cap = ImageUtil.captionFromName(name);
                        if (cap.isEmpty() && name.contains("/")) {
                            String parent = name.substring(0, name.lastIndexOf('/'));
                            cap = ImageUtil.captionFromName(parent);
                        }
                    }
                    if (rgb != null && core.data.add(rgb, cap, 1f, false) != null) ok++; else bad++;
                } catch (Exception ex) { bad++; }
                setImportStatus("Imported " + ok + " images from ZIP" + (bad > 0 ? "  (" + bad + " skipped)" : ""));
            }
        } catch (Exception e) {
            setImportStatus("ZIP error after " + ok + " images: " + e.getMessage());
            return;
        }
        setImportStatus("Done: " + ok + " images added from ZIP" + (bad > 0 ? ", " + bad + " skipped" : ""));
    }
}
