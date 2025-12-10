/******************************************************************************
 *   Compile:  javac HueCompare.java
 *   Run:      java HueCompare img1.png img2.png
 *
 *   Requires: StdDraw.java, Picture.java  (from algs4)
 ******************************************************************************/

import java.awt.Color;

public class leafHistogram {

    public static double[] hueHistogram(String filename) {

        Picture pic = new Picture(filename);
        int w = pic.width();
        int h = pic.height();

        int[] counts = new int[360];
        int total = w * h;

        // ---- Extract hues ----
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                Color c = pic.get(x, y);
                float[] hsv = Color.RGBtoHSB(
                        c.getRed(), c.getGreen(), c.getBlue(), null);

                int hue = (int) (hsv[0] * 360);
                if (hue == 360) hue = 359;

                counts[hue]++;
            }
        }

        // ---- Relative frequency ----
        double[] rel = new double[360];
        for (int i = 0; i < 360; i++) {
            rel[i] = (double) counts[i] / total;
        }

        // ---- log1p transform ----
        double[] logt = new double[360];
        double max = Double.NEGATIVE_INFINITY;

        for (int i = 0; i < 360; i++) {
            logt[i] = Math.log1p(rel[i]);  // log(1 + p)
            if (logt[i] > max) max = logt[i];
        }

        // ---- Normalize curve to [0,1] ----
        for (int i = 0; i < 360; i++) {
            if (max > 0) logt[i] /= max;
        }

        return logt;
    }



    public static void main(String[] args) {    

       

        // Histogram curves for two images
        double[] A = hueHistogram("histogram.png");
        double[] B = hueHistogram("histogram1.png");

        // ---- Setup canvas ----
        StdDraw.setCanvasSize(1200, 500);
        StdDraw.setXscale(0, 360);
        StdDraw.setYscale(-0.1, 1.05);

        StdDraw.clear(Color.WHITE);

        // Axes
        StdDraw.setPenColor(Color.BLACK);
        StdDraw.line(0, 0, 360, 0);

        // ---- Draw smoothed connecting curves ----
        StdDraw.setPenRadius(0.005);

        // Curve A (blue)
        StdDraw.setPenColor(new Color(0, 80, 255));
        for (int i = 1; i < 360; i++) {
            StdDraw.line(i - 1, A[i - 1], i, A[i]);
        }

        // Curve B (red)
        StdDraw.setPenColor(new Color(255, 60, 60));
        for (int i = 1; i < 360; i++) {
            StdDraw.line(i - 1, B[i - 1], i, B[i]);
        }

        // ---- Draw hue band at bottom (0 to 360) ----
            for (int i = 0; i < 360; i++) {
                float hue = i / 360f;
            Color c = Color.getHSBColor(hue, 1f, 1f);

                StdDraw.setPenColor(c);
                StdDraw.filledRectangle(i + 0.5, -0.03, 0.5, 0.03);
        }


        System.out.println("Plotted hue curves for both images.");
    }
}
