package com.tinygen.v1.ui;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Path;
import android.view.View;

import java.util.ArrayList;

/** Minimal live line chart of the training loss. */
public class LossChartView extends View {

    private final ArrayList<Float> pts = new ArrayList<>();
    private final Paint line = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint grid = new Paint();
    private final Paint text = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Path path = new Path();

    public LossChartView(Context c) {
        super(c);
        line.setColor(Color.rgb(124, 92, 255));
        line.setStyle(Paint.Style.STROKE);
        line.setStrokeWidth(4f);
        grid.setColor(Color.argb(60, 255, 255, 255));
        grid.setStrokeWidth(1.5f);
        text.setColor(Color.rgb(142, 147, 163));
        text.setTextSize(28f);
    }

    public void add(float v) {
        pts.add(v);
        if (pts.size() > 600) pts.remove(0);
        invalidate();
    }

    public void clear() { pts.clear(); invalidate(); }

    @Override protected void onDraw(Canvas c) {
        super.onDraw(c);
        final float w = getWidth(), h = getHeight(), pad = 36f;
        for (int i = 0; i <= 3; i++) {
            float y = pad + (h - 2 * pad) * i / 3f;
            c.drawLine(pad, y, w - 8, y, grid);
        }
        if (pts.size() < 2) {
            c.drawText("loss curve appears when training starts", pad + 8, h / 2, text);
            return;
        }
        float lo = Float.MAX_VALUE, hi = -Float.MAX_VALUE;
        for (float v : pts) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
        if (hi - lo < 1e-6f) hi = lo + 1e-6f;
        path.reset();
        for (int i = 0; i < pts.size(); i++) {
            float x = pad + (w - pad - 8) * i / (pts.size() - 1f);
            float y = pad + (h - 2 * pad) * (1f - (pts.get(i) - lo) / (hi - lo));
            if (i == 0) path.moveTo(x, y); else path.lineTo(x, y);
        }
        c.drawPath(path, line);
        c.drawText(String.format("%.4f", hi), 4, pad - 8, text);
        c.drawText(String.format("%.4f", lo), 4, h - 8, text);
    }
}
