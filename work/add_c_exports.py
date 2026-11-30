from pathlib import Path

p = Path("web/pbr_kernels.c")
s = p.read_text(encoding="utf-8")

add = r'''
// ---------------------------------------------------------------- stats and helpers for JS
// Whole-image statistics: for each level the mean and standard deviation of each channel over the
// core region (the reference's stats_from_image).
EXPORT void image_stats(int out) {
    float *o = fp(out);
    const int n = g_img_w * g_img_h;
    float sum[3], sq[3];
    float rgb[3];
    for (int k = 0; k < 9; k++) {
        sum[0] = sum[1] = sum[2] = 0.0f;
        sq[0] = sq[1] = sq[2] = 0.0f;
        for (int y = 0; y < g_img_h; y++) {
            for (int x = 0; x < g_img_w; x++) {
                fetch_level(k, y + g_ext, x + g_ext, rgb);
                for (int c = 0; c < 3; c++) {
                    sum[c] += rgb[c];
                    sq[c] += rgb[c] * rgb[c];
                }
            }
        }
        for (int c = 0; c < 3; c++) {
            float mean = sum[c] / (float)n;
            float varr = sq[c] / (float)n - mean * mean;
            o[6 * k + c] = mean;
            o[6 * k + 3 + c] = vart > 0.0f ? vart : 0.0f;
        }
    }
}

EXPORT void fetch(int k, int fy, int fx, int out) {
    fetch_level(k, fy, fx, fp(out));
}

EXPORT void leaky_inplace(int ptr, int n) {
    float *p = fp(ptr);
    for (int i = 0; i < n; i++) p[i] = p[i] > 0.0f ? p[i] : 0.1f * p[i];
}
'''

s = s.replace("// ---------------------------------------------------------------- batch matmul", add + "\n// ---------------------------------------------------------------- batch matmul")
p.write_text(s, encoding="utf-8")
print("added image_stats, fetch, leaky_inplace")
