// Dense layer for the web frontend: out = b + W * hin, W row-major [houtlen][hinlen].
// Compiled to wasm32 with no libc; memory is exported so JS can write inputs and read outputs.

__attribute__((visibility("default")))
void matmul(const float *hin, int hinlen, const float *w, const float *b, float *out, int houtlen) {
    for (int i = 0; i < houtlen; i++) {
        float v = b[i];
        const float *row = w + (long)i * hinlen;
        for (int j = 0; j < hinlen; j++) {
            v += row[j] * hin[j];
        }
        out[i] = v;
    }
}

// Batch form: `n` independent vectors sharing the same weights, so the weight stream is read once.
__attribute__((visibility("default")))
void matmul_batch(const float *hin, int n, int hinlen, const float *w, const float *b,
                  float *out, int houtlen) {
    for (int k = 0; k < n; k++) {
        const float *src = hin + (long)k * hinlen;
        float *dst = out + (long)k * houtlen;
        for (int i = 0; i < houtlen; i++) {
            float v = b[i];
            const float *row = w + (long)i * hinlen;
            for (int j = 0; j < hinlen; j++) {
                v += row[j] * src[j];
            }
            dst[i] = v;
        }
    }
}
