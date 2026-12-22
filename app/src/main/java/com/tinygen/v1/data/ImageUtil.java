package com.tinygen.v1.data;

import android.content.ContentResolver;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.net.Uri;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;

/** Decoding / cropping helpers: any picture -> 128x128 RGB bytes (centre crop). */
public final class ImageUtil {

    private ImageUtil() { }

    public static final int MAX_BYTES = 30 * 1024 * 1024;

    public static byte[] readAll(InputStream in, int limit) throws IOException {
        ByteArrayOutputStream bo = new ByteArrayOutputStream();
        byte[] buf = new byte[32768];
        int n, total = 0;
        while ((n = in.read(buf)) > 0) {
            total += n;
            if (total > limit) throw new IOException("file too large");
            bo.write(buf, 0, n);
        }
        return bo.toByteArray();
    }

    public static byte[] decodeToRgb(ContentResolver cr, Uri uri) throws IOException {
        try (InputStream in = cr.openInputStream(uri)) {
            if (in == null) return null;
            return decodeToRgb(readAll(in, MAX_BYTES));
        }
    }

    public static byte[] decodeToRgb(byte[] data) {
        if (data == null || data.length == 0) return null;
        final int size = Dataset.IMG;
        BitmapFactory.Options o = new BitmapFactory.Options();
        o.inJustDecodeBounds = true;
        BitmapFactory.decodeByteArray(data, 0, data.length, o);
        if (o.outWidth <= 0 || o.outHeight <= 0) return null;
        int s = 1;
        while (o.outWidth / (s * 2) >= size * 2 && o.outHeight / (s * 2) >= size * 2) s *= 2;
        BitmapFactory.Options o2 = new BitmapFactory.Options();
        o2.inSampleSize = s;
        o2.inPreferredConfig = Bitmap.Config.ARGB_8888;
        Bitmap b = BitmapFactory.decodeByteArray(data, 0, data.length, o2);
        if (b == null) return null;
        byte[] rgb = bitmapToRgb(b);
        b.recycle();
        return rgb;
    }

    /** Centre-crops to a square, scales to 128x128, composites transparency over white. */
    public static byte[] bitmapToRgb(Bitmap src) {
        final int size = Dataset.IMG;
        int w = src.getWidth(), h = src.getHeight();
        int side = Math.min(w, h);
        Bitmap crop = Bitmap.createBitmap(src, (w - side) / 2, (h - side) / 2, side, side);
        Bitmap sc = Bitmap.createScaledBitmap(crop, size, size, true);
        int[] px = new int[size * size];
        sc.getPixels(px, 0, size, 0, 0, size, size);
        if (crop != src) crop.recycle();
        if (sc != crop) sc.recycle();
        return argbToRgb(px);
    }

    public static byte[] argbToRgb(int[] px) {
        byte[] rgb = new byte[px.length * 3];
        for (int i = 0; i < px.length; i++) {
            int p = px[i];
            int a = (p >>> 24) & 255;
            int r = (p >> 16) & 255, g = (p >> 8) & 255, b = p & 255;
            if (a < 255) {
                r = (r * a + 255 * (255 - a)) / 255;
                g = (g * a + 255 * (255 - a)) / 255;
                b = (b * a + 255 * (255 - a)) / 255;
            }
            rgb[i * 3] = (byte) r; rgb[i * 3 + 1] = (byte) g; rgb[i * 3 + 2] = (byte) b;
        }
        return rgb;
    }

    public static Bitmap rgbToBitmap(byte[] rgb) {
        final int size = Dataset.IMG;
        int[] px = new int[size * size];
        for (int i = 0; i < px.length; i++) {
            px[i] = 0xff000000 | ((rgb[i * 3] & 255) << 16) | ((rgb[i * 3 + 1] & 255) << 8) | (rgb[i * 3 + 2] & 255);
        }
        return Bitmap.createBitmap(px, size, size, Bitmap.Config.ARGB_8888);
    }

    /** "red_circle_03.png" -> "red circle" */
    public static String captionFromName(String name) {
        if (name == null) return "";
        String n = name;
        int slash = Math.max(n.lastIndexOf('/'), n.lastIndexOf('\\'));
        if (slash >= 0) n = n.substring(slash + 1);
        int dot = n.lastIndexOf('.');
        if (dot > 0) n = n.substring(0, dot);
        n = n.replaceAll("[_\\-.()\\[\\]]+", " ").replaceAll("\\d+", " ").replaceAll("\\s+", " ").trim();
        return n;
    }
}
