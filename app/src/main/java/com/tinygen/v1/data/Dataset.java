package com.tinygen.v1.data;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.FileReader;
import java.io.FileWriter;
import java.io.IOException;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.Iterator;
import java.util.List;
import java.util.zip.GZIPInputStream;
import java.util.zip.GZIPOutputStream;

/** Persistent training set: 128x128 RGB images (gzip files) + captions + weights in a small TSV index. */
public final class Dataset {

    public static final int IMG = 128;
    public static final int RGB_BYTES = IMG * IMG * 3;
    public static final int MAX_ITEMS = 1500;

    public static final class Item {
        public final long id;
        public volatile String caption;
        public volatile float weight;
        public volatile boolean liked;
        public final byte[] rgb;

        Item(long id, String caption, float weight, boolean liked, byte[] rgb) {
            this.id = id; this.caption = caption; this.weight = weight; this.liked = liked; this.rgb = rgb;
        }
    }

    private final File dir;
    private final File index;
    private final ArrayList<Item> items = new ArrayList<>();
    private long nextId = 1;

    public Dataset(File dir) {
        this.dir = dir;
        this.index = new File(dir, "index.tsv");
        //noinspection ResultOfMethodCallIgnored
        dir.mkdirs();
    }

    public synchronized void load() {
        items.clear();
        if (!index.exists()) return;
        try (BufferedReader br = new BufferedReader(new FileReader(index))) {
            String line;
            while ((line = br.readLine()) != null) {
                String[] p = line.split("\t", 4);
                if (p.length < 3) continue;
                try {
                    long id = Long.parseLong(p[0]);
                    float w = Float.parseFloat(p[1]);
                    boolean liked = "1".equals(p[2]);
                    String cap = p.length > 3 ? p[3] : "";
                    byte[] rgb = readImage(id);
                    if (rgb == null) continue;
                    items.add(new Item(id, cap, w, liked, rgb));
                    if (id >= nextId) nextId = id + 1;
                } catch (NumberFormatException ignored) { }
            }
        } catch (IOException ignored) { }
    }

    public synchronized List<Item> snapshot() { return new ArrayList<>(items); }

    public synchronized int size() { return items.size(); }

    public synchronized int likedCount() {
        int n = 0;
        for (Item it : items) if (it.liked) n++;
        return n;
    }

    public synchronized Item add(byte[] rgb, String caption, float weight, boolean liked) {
        if (rgb == null || rgb.length != RGB_BYTES) return null;
        // keep the set bounded: drop the oldest image that was not liked
        if (items.size() >= MAX_ITEMS) {
            Iterator<Item> it = items.iterator();
            while (it.hasNext()) {
                Item old = it.next();
                if (!old.liked) { deleteImage(old.id); it.remove(); rewriteIndex(); break; }
            }
            if (items.size() >= MAX_ITEMS) return null;
        }
        Item item = new Item(nextId++, clean(caption), weight, liked, rgb);
        try {
            writeImage(item.id, rgb);
        } catch (IOException e) {
            return null;
        }
        items.add(item);
        try (BufferedWriter bw = new BufferedWriter(new FileWriter(index, true))) {
            bw.write(line(item));
            bw.newLine();
        } catch (IOException ignored) { }
        return item;
    }

    public synchronized void remove(long id) {
        for (Iterator<Item> it = items.iterator(); it.hasNext(); ) {
            if (it.next().id == id) { it.remove(); break; }
        }
        deleteImage(id);
        rewriteIndex();
    }

    public synchronized void update(Item item, String caption) {
        item.caption = clean(caption);
        rewriteIndex();
    }

    public synchronized void clear() {
        for (Item it : items) deleteImage(it.id);
        items.clear();
        //noinspection ResultOfMethodCallIgnored
        index.delete();
    }

    // ------------------------------------------------------------------ helpers

    private static String clean(String s) {
        if (s == null) return "";
        return s.replace('\t', ' ').replace('\n', ' ').replace('\r', ' ').trim();
    }

    private static String line(Item it) {
        return it.id + "\t" + it.weight + "\t" + (it.liked ? "1" : "0") + "\t" + it.caption;
    }

    private void rewriteIndex() {
        try (BufferedWriter bw = new BufferedWriter(new FileWriter(index, false))) {
            for (Item it : items) { bw.write(line(it)); bw.newLine(); }
        } catch (IOException ignored) { }
    }

    private File imageFile(long id) { return new File(dir, id + ".rgz"); }

    private void deleteImage(long id) {
        //noinspection ResultOfMethodCallIgnored
        imageFile(id).delete();
    }

    private void writeImage(long id, byte[] rgb) throws IOException {
        try (GZIPOutputStream gz = new GZIPOutputStream(new FileOutputStream(imageFile(id)))) {
            gz.write(rgb);
        }
    }

    private byte[] readImage(long id) {
        File f = imageFile(id);
        if (!f.exists()) return null;
        try (InputStream in = new GZIPInputStream(new FileInputStream(f))) {
            ByteArrayOutputStream bo = new ByteArrayOutputStream(RGB_BYTES);
            byte[] buf = new byte[16384];
            int n;
            while ((n = in.read(buf)) > 0) bo.write(buf, 0, n);
            byte[] r = bo.toByteArray();
            return r.length == RGB_BYTES ? r : null;
        } catch (IOException e) {
            return null;
        }
    }
}
