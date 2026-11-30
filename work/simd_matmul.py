from pathlib import Path

p = Path("web/pbr_kernels.c")
s = p.read_text(encoding="utf-8")

# include the SIMD intrinsics header
s = s.replace('#define EXPORT __attribute__((visibility("default")))',
              '#define EXPORT __attribute__((visibility("default")))\n#include <wasm_simd128.h>')

old = """// ---------------------------------------------------------------- batch matmul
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
}"""
assert s.count(old) == 1
new = """// ---------------------------------------------------------------- batch matmul (scalar, reference)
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
}"""
s = s.replace(old, new)
p.write_text(s, encoding="utf-8")
print("matmul_simd added")

p = Path("web/build_kernels.ps1")
s = p.read_text(encoding="utf-8")
if "--export=matmul_simd" not in s:
    s = s.replace("'-Wl,--export=matmul_batch',",
                  "'-Wl,--export=matmul_batch', '-Wl,--export=matmul_simd',")
    p.write_text(s, encoding="utf-8")
    print("matmul_simd exported")
