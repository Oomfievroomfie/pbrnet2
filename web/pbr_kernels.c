// pbr_kernels.c - extended image, compact pyramid, descriptor, chroma and the local operator.
//
// Sizes are arguments, not constants: this compiles once and serves any model in the family.
// JS owns the weights and runs the dense trunk; everything per-pixel is here, so no per-pixel work
// happens in JavaScript.

#define EXPORT __attribute__((visibility("default")))
#include <wasm_simd128.h>
extern unsigned char __heap_base;

static int g_top = 0, g_mark = 0, g_up2_scratch = 0;

// Grow linear memory if needed. wasm exposes this as an instruction, so the allocator can own it
// instead of JS guessing sizes.
static int ensure(int end) {
    int have = (int)__builtin_wasm_memory_size(0) * 65536;
    if (end <= have) return 1;
    int pages = (end - have + 65535) / 65536;
    return __builtin_wasm_memory_grow(0, pages) >= 0;
}

EXPORT int alloc(int bytes) {
    int aligned = (bytes + 15) & ~15;
    int base = (int)((unsigned long)&__heap_base) + g_top;
    int end = base + aligned;
    if (!ensure(end)) return 0;
    g_top += aligned;
    return base;
}
EXPORT void mark(void) { g_mark = g_top; }
EXPORT void reset(void) { g_top = g_mark; }
EXPORT void reset_all(void) {
    g_top = 0;
    g_up2_scratch = 0;   // otherwise the next image overwrites the previous scratch
}

typedef struct { int p, w, h; } Buf;
static float *fp(int off) { return (float *)off; }

static float sqrtf_js(float x) {
    if (x <= 0.0f) return 1e-6f;
    union { float f; int i; } u;
    u.f = x;
    u.i = (u.i >> 1) + 0x1fbd1df5;
    float r = u.f;
    r = 0.5f * (r + x / r);
    r = 0.5f * (r + x / r);
    return r;
}

// ---------------------------------------------------------------- boundary rules
static int wrapi(int i, int n, int mode) {
    if (mode) {
        if (i < 0) return 0;
        if (i > n - 1) return n - 1;
        return i;
    }
    int r = i % n;
    return r < 0 ? r + n : r;
}

// ---------------------------------------------------------------- extended image
static Buf ext;
static int g_mode = 0;

EXPORT void set_image(int rgba, int w, int h, int mode, int e) {
    g_mode = mode;
    ext.w = w + 2 * e;
    ext.h = h + 2 * e;
    ext.p = alloc(3 * ext.w * ext.h * 4);
    float *dst = fp(ext.p);
    const unsigned char *src = (const unsigned char *)rgba;
    const int plane = ext.w * ext.h;
    for (int y = 0; y < ext.h; y++) {
        int sy = wrapi(y - e, h, mode);
        for (int x = 0; x < ext.w; x++) {
            int sx = wrapi(x - e, w, mode);
            const int s = (sy * w + sx) * 4, d = y * ext.w + x;
            dst[d] = src[s] / 255.0f;
            dst[plane + d] = src[s + 1] / 255.0f;
            dst[2 * plane + d] = src[s + 2] / 255.0f;
        }
    }
}

// ---------------------------------------------------------------- decimate by two
// The reference pads by one when a dimension is odd, then a surplus pair, then box-averages 2x2.
// Sampling straight through the boundary rule is equivalent and needs no temporaries.
static Buf down2(Buf a) {
    Buf o;
    o.w = (a.w + (a.w & 1) + 2) / 2;
    o.h = (a.h + (a.h & 1) + 2) / 2;
    o.p = alloc(3 * o.w * o.h * 4);
    float *d = fp(o.p), *s = fp(a.p);
    const int ap = a.w * a.h, op = o.w * o.h;
    for (int ch = 0; ch < 3; ch++) {
        const float *src = s + ch * ap;
        float *dst = d + ch * op;
        for (int y = 0; y < o.h; y++) {
            int y0 = wrapi(2 * y, a.h, g_mode), y1 = wrapi(2 * y + 1, a.h, g_mode);
            for (int x = 0; x < o.w; x++) {
                int x0 = wrapi(2 * x, a.w, g_mode), x1 = wrapi(2 * x + 1, a.w, g_mode);
                dst[y * o.w + x] = 0.25f * (src[y0 * a.w + x0] + src[y0 * a.w + x1] +
                                            src[y1 * a.w + x0] + src[y1 * a.w + x1]);
            }
        }
    }
    return o;
}

// phase-0 upsample, rows then columns, truncated to (tw, th): the reference's _up2.
// The result is consumed immediately to build the next decimation, so one scratch buffer serves every
// level - otherwise the bump allocator would keep a full-size buffer per level alive.
static Buf up2(Buf a, int tw, int th) {
    Buf o;
    o.w = tw;
    o.h = th;
    if (!g_up2_scratch) g_up2_scratch = alloc(3 * tw * th * 4);
    o.p = g_up2_scratch;
    float *d = fp(o.p), *s = fp(a.p);
    const int ap = a.w * a.h, op = tw * th;
    for (int ch = 0; ch < 3; ch++) {
        const float *src = s + ch * ap;
        float *dst = d + ch * op;
        for (int y = 0; y < th; y++) {
            int iy = y >> 1, iy1 = iy + 1 < a.h ? iy + 1 : a.h - 1;
            int odd_y = y & 1;
            for (int x = 0; x < tw; x++) {
                int ix = x >> 1, ix1 = ix + 1 < a.w ? ix + 1 : a.w - 1;
                int odd_x = x & 1;
                float r0 = src[iy * a.w + ix], r1 = src[iy * a.w + ix1];
                float r2 = src[iy1 * a.w + ix], r3 = src[iy1 * a.w + ix1];
                float left = odd_y ? 0.5f * (r0 + r2) : r0;
                float right = odd_y ? 0.5f * (r1 + r3) : r1;
                dst[y * tw + x] = odd_x ? 0.5f * (left + right) : left;
            }
        }
    }
    return o;
}

// ---------------------------------------------------------------- pyramid
#define MAX_LEVELS 9
static Buf lev[MAX_LEVELS];

EXPORT void build_pyramid(void) {
    Buf cur = ext;
    lev[0] = ext;
    for (int k = 1; k < MAX_LEVELS; k++) {
        Buf d = down2(cur);
        lev[k] = d;
        if (k + 1 < MAX_LEVELS) cur = up2(d, ext.w, ext.h);
    }
}

EXPORT int level_w(int k) { return lev[k].w; }
EXPORT int level_h(int k) { return lev[k].h; }
EXPORT int ext_w(void) { return ext.w; }
EXPORT int ext_h(void) { return ext.h; }
EXPORT int ext_ptr(void) { return ext.p; }

static void fetch_level(int k, int fy, int fx, float *out3) {
    const Buf *b = &lev[k];
    const int plane = b->w * b->h;
    const float *p = fp(b->p);
    if (k == 0) {
        const int i = fy * b->w + fx;
        out3[0] = p[i]; out3[1] = p[plane + i]; out3[2] = p[2 * plane + i];
        return;
    }
    const int iy = fy >> 1, ix = fx >> 1;
    const int odd_y = fy & 1, odd_x = fx & 1;
    const int iy1 = iy + 1 < b->h ? iy + 1 : b->h - 1;
    const int ix1 = ix + 1 < b->w ? ix + 1 : b->w - 1;
    const int a = iy * b->w + ix, c = iy * b->w + ix1;
    const int d = iy1 * b->w + ix, e = iy1 * b->w + ix1;
    for (int ch = 0; ch < 3; ch++) {
        const float *q = p + ch * plane;
        float left = odd_y ? 0.5f * (q[a] + q[d]) : q[a];
        float right = odd_y ? 0.5f * (q[c] + q[e]) : q[c];
        out3[ch] = odd_x ? 0.5f * (left + right) : left;
    }
}

// ---------------------------------------------------------------- descriptor tables
static int t_off = 0, t_start = 0, t_count = 0, t_zero = 0;
static int g_img_w = 0, g_img_h = 0, g_ext = 0;

EXPORT void set_tables(int off, int start, int count, int zero, int w, int h, int e) {
    t_off = off; t_start = start; t_count = count; t_zero = zero;
    g_img_w = w; g_img_h = h; g_ext = e;
}

// ---------------------------------------------------------------- conv + batch norm + relu
static int c1_p, c1_in, c1_out, bn1_p, bn1_b, bn1_m, bn1_v;
static float bn1_eps;
static int c2_p, c2_in, c2_out, bn2_p, bn2_b, bn2_m, bn2_v;
static float bn2_eps;

EXPORT void set_conv(int which, int w, int cin, int cout,
                     int bw, int bb, int bm, int bv, float eps) {
    if (which == 1) {
        c1_p = w; c1_in = cin; c1_out = cout;
        bn1_p = bw; bn1_b = bb; bn1_m = bm; bn1_v = bv; bn1_eps = eps;
    } else {
        c2_p = w; c2_in = cin; c2_out = cout;
        bn2_p = bw; bn2_b = bb; bn2_m = bm; bn2_v = bv; bn2_eps = eps;
    }
}

static void conv_bn_relu(const float *in, int cin, int ih, int iw, const float *w, int cout,
                         const float *g, const float *b, const float *m, const float *v,
                         float eps, float *out) {
    const int oh = ih - 2, ow = iw - 2;
    float inv[32];
    for (int o = 0; o < cout; o++) inv[o] = 1.0f / sqrtf_js(v[o] + eps);
    for (int o = 0; o < cout; o++) {
        float *dst = out + o * oh * ow;
        for (int i = 0; i < oh * ow; i++) dst[i] = 0.0f;
        for (int c = 0; c < cin; c++) {
            const float *src = in + c * ih * iw;
            const float *kk = w + (o * cin + c) * 9;
            for (int y = 0; y < oh; y++) {
                for (int x = 0; x < ow; x++) {
                    float acc = dst[y * ow + x];
                    acc += kk[0] * src[y * iw + x];
                    acc += kk[1] * src[y * iw + x + 1];
                    acc += kk[2] * src[y * iw + x + 2];
                    acc += kk[3] * src[(y + 1) * iw + x];
                    acc += kk[4] * src[(y + 1) * iw + x + 1];
                    acc += kk[5] * src[(y + 1) * iw + x + 2];
                    acc += kk[6] * src[(y + 2) * iw + x];
                    acc += kk[7] * src[(y + 2) * iw + x + 1];
                    acc += kk[8] * src[(y + 2) * iw + x + 2];
                    dst[y * ow + x] = acc;
                }
            }
        }
        for (int i = 0; i < oh * ow; i++) {
            float t = (dst[i] - m[o]) * inv[o] * g[o] + b[o];
            dst[i] = t > 0.0f ? t : 0.0f;
        }
    }
}

// ---------------------------------------------------------------- one row of features
// Per pixel: [0..671] descriptor with the hint in slots 0..2, [672..698] chroma, [699..746] local.
EXPORT void row_features(int y, int x0, int nw, int rate, float hint, int desc_cw, int out_ptr, int s9_ptr) {
    float *out = fp(out_ptr);
    float rgb[3], centres[27], grid[243];
    float h1[12 * 49], h2[12 * 25];
    const int *offs = (int *)fp(t_off), *start = (int *)fp(t_start);
    const int *count = (int *)fp(t_count), *zero = (int *)fp(t_zero);
    for (int i = 0; i < nw; i++) {
        float *dst = out + (long)i * desc_cw;
        const int x = x0 + i * rate;
        dst[0] = hint; dst[1] = hint; dst[2] = hint;
        int idx = 3;
        for (int k = 0; k < 9; k++) {
            const int s0 = start[k], cnt = count[k], zs = zero[k];
            for (int j = 0; j < cnt; j++) {
                const int dy = offs[2 * (s0 + j)], dx = offs[2 * (s0 + j) + 1];
                const int sy = wrapi(y + dy, g_img_h, g_mode);
                const int sx = wrapi(x + dx, g_img_w, g_mode);
                fetch_level(k, sy + g_ext, sx + g_ext, rgb);
                dst[idx] = rgb[0]; dst[idx + 1] = rgb[1]; dst[idx + 2] = rgb[2];
                idx += 3;
                if (s0 + j == zs) {
                    centres[3 * k] = rgb[0]; centres[3 * k + 1] = rgb[1]; centres[3 * k + 2] = rgb[2];
                }
            }
        }
        for (int k = 0; k < 9; k++) {
            float r = centres[3 * k], g = centres[3 * k + 1], b = centres[3 * k + 2];
            float mx = r > g ? (r > b ? r : b) : (g > b ? g : b);
            float mn = r < g ? (r < b ? r : b) : (g < b ? g : b);
            dst[672 + 3 * k] = mx - mn;
            dst[672 + 3 * k + 1] = r - b;
            dst[672 + 3 * k + 2] = g - b;
        }
        // channel-planar: the conv kernels index planes as src[c * ih * iw + ...]
        for (int p = 0; p < 81; p++)
            for (int c = 0; c < 3; c++) grid[c * 81 + p] = dst[3 + p * 3 + c];
        conv_bn_relu(grid, c1_in, 9, 9, fp(c1_p), c1_out, fp(bn1_p), fp(bn1_b), fp(bn1_m), fp(bn1_v),
                     bn1_eps, h1);
        conv_bn_relu(h1, c2_in, 7, 7, fp(c2_p), c2_out, fp(bn2_p), fp(bn2_b), fp(bn2_m), fp(bn2_v),
                     bn2_eps, h2);
        for (int o = 0; o < c1_out; o++) {
            const float c1c = h1[o * 49 + 3 * 7 + 3];
            dst[699 + o] = c1c;
            dst[699 + 12 + o] = h2[o * 25 + 2 * 5 + 2];
            float mad = 0.0f, mean = 0.0f;
            for (int p = 0; p < 49; p++) {
                float t = h1[o * 49 + p];
                mad += t > c1c ? t - c1c : c1c - t;
                mean += t;
            }
            dst[699 + 24 + o] = mad / 49.0f;
            dst[699 + 36 + o] = mean / 49.0f;
        }
        // the nine statistics the statistics head produced for the whole image
        if (s9_ptr) {
            const float *s9 = fp(s9_ptr);
            for (int i9 = 0; i9 < 9; i9++) dst[747 + i9] = s9[i9];
        }
    }
}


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
            float sd = varr > 0.0f ? sqrtf_js(varr) : 0.0f;
            o[6 * k + 3 + c] = sd > 1e-4f ? sd : 1e-4f;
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

// ---------------------------------------------------------------- batch matmul (scalar, reference)
EXPORT void matmul_batch(int hin, int n, int hinlen, int w, int b, int out, int houtlen) {
    const float *x = fp(hin), *ww = fp(w), *bb = fp(b);
    float *y = fp(out);
    for (int k = 0; k < n; k++) {
        const float *src = x + (long)k * hinlen;
        float *dst = y + (long)k * houtlen;
        for (int o = 0; o < houtlen; o++) {
            float v = bb[o];
            const float *row = ww + (long)o * hinlen;
            for (int i = 0; i < hinlen; i++) v += row[i] * src[i];
            dst[o] = v;
        }
    }
}

// ---------------------------------------------------------------- batch matmul, SIMD, transposed
// Weights are stored transposed: wt[i * houtlen + o]. One broadcast of x[i] then four outputs are
// accumulated at once, which is what a dot-product formulation cannot do. Hand-written f32x4, four
// vectors (16 outputs) per iteration, scalar remainder.
EXPORT void matmul_simd(int hin, int n, int hinlen, int wt, int b, int out, int houtlen) {
    const float *x = fp(hin), *w = fp(wt), *bb = fp(b);
    float *y = fp(out);
    for (int k = 0; k < n; k++) {
        const float *src = x + (long)k * hinlen;
        float *dst = y + (long)k * houtlen;
        for (int o = 0; o < houtlen; o++) dst[o] = bb[o];
        int o = 0;
        for (; o + 16 <= houtlen; o += 16) {
            v128_t a0 = wasm_v128_load(dst + o);
            v128_t a1 = wasm_v128_load(dst + o + 4);
            v128_t a2 = wasm_v128_load(dst + o + 8);
            v128_t a3 = wasm_v128_load(dst + o + 12);
            for (int i = 0; i < hinlen; i++) {
                const float *row = w + (long)i * houtlen + o;
                v128_t xv = wasm_f32x4_splat(src[i]);
                a0 = wasm_f32x4_add(a0, wasm_f32x4_mul(wasm_v128_load(row), xv));
                a1 = wasm_f32x4_add(a1, wasm_f32x4_mul(wasm_v128_load(row + 4), xv));
                a2 = wasm_f32x4_add(a2, wasm_f32x4_mul(wasm_v128_load(row + 8), xv));
                a3 = wasm_f32x4_add(a3, wasm_f32x4_mul(wasm_v128_load(row + 12), xv));
            }
            wasm_v128_store(dst + o, a0);
            wasm_v128_store(dst + o + 4, a1);
            wasm_v128_store(dst + o + 8, a2);
            wasm_v128_store(dst + o + 12, a3);
        }
        for (; o + 4 <= houtlen; o += 4) {
            v128_t a0 = wasm_v128_load(dst + o);
            for (int i = 0; i < hinlen; i++) {
                v128_t xv = wasm_f32x4_splat(src[i]);
                a0 = wasm_f32x4_add(a0, wasm_f32x4_mul(wasm_v128_load(w + (long)i * houtlen + o), xv));
            }
            wasm_v128_store(dst + o, a0);
        }
        for (; o < houtlen; o++) {
            float v = dst[o];
            for (int i = 0; i < hinlen; i++) v += w[(long)i * houtlen + o] * src[i];
            dst[o] = v;
        }
    }
}
