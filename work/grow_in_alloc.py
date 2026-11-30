from pathlib import Path

p = Path("web/pbr_kernels.c")
s = p.read_text(encoding="utf-8")
old = """EXPORT int alloc(int bytes) {
    int aligned = (bytes + 15) & ~15;
    int base = (int)((unsigned long)&__heap_base) + g_top;
    g_top += aligned;
    return base;
}"""
assert s.count(old) == 1
new = """// Grow linear memory if needed. wasm exposes this as an instruction, so the allocator can own it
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
}"""
s = s.replace(old, new)
p.write_text(s, encoding="utf-8")
print("alloc grows memory itself")
