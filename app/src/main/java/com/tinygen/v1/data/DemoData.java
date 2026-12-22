package com.tinygen.v1.data;

import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Path;

import java.util.Random;

/** Built-in starter set so you can test training immediately: 6 colours x 4 shapes x 2 variants. */
public final class DemoData {

    private DemoData() { }

    static final String[] COLOR_NAMES = {"red", "blue", "green", "yellow", "purple", "orange"};
    static final int[] COLORS = {
            Color.rgb(230, 40, 40), Color.rgb(40, 90, 230), Color.rgb(40, 190, 70),
            Color.rgb(240, 210, 40), Color.rgb(150, 60, 210), Color.rgb(250, 140, 30)};
    static final String[] SHAPES = {"circle", "square", "triangle", "diamond"};

    public static int addTo(Dataset ds) {
        int n = 0;
        Random r = new Random(1234);
        for (int c = 0; c < COLORS.length; c++)
            for (int s = 0; s < SHAPES.length; s++)
                for (int v = 0; v < 2; v++) {
                    byte[] rgb = render(c, s, r);
                    if (ds.add(rgb, COLOR_NAMES[c] + " " + SHAPES[s], 1f, false) != null) n++;
                }
        return n;
    }

    private static byte[] render(int color, int shape, Random r) {
        final int S = Dataset.IMG;
        Bitmap b = Bitmap.createBitmap(S, S, Bitmap.Config.ARGB_8888);
        Canvas cv = new Canvas(b);
        cv.drawColor(Color.rgb(245, 245, 245));
        Paint p = new Paint(Paint.ANTI_ALIAS_FLAG);
        p.setColor(COLORS[color]);
        float cx = 64 + r.nextInt(17) - 8, cy = 64 + r.nextInt(17) - 8, rad = 32 + r.nextInt(9);
        switch (shape) {
            case 0:
                cv.drawCircle(cx, cy, rad, p);
                break;
            case 1:
                cv.drawRect(cx - rad, cy - rad, cx + rad, cy + rad, p);
                break;
            case 2: {
                Path t = new Path();
                t.moveTo(cx, cy - rad); t.lineTo(cx + rad, cy + rad); t.lineTo(cx - rad, cy + rad); t.close();
                cv.drawPath(t, p);
                break;
            }
            default: {
                Path d = new Path();
                d.moveTo(cx, cy - rad); d.lineTo(cx + rad, cy); d.lineTo(cx, cy + rad); d.lineTo(cx - rad, cy); d.close();
                cv.drawPath(d, p);
            }
        }
        byte[] rgb = ImageUtil.bitmapToRgb(b);
        b.recycle();
        return rgb;
    }
}
