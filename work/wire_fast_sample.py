"""Make the fast assembly the one `sample_exact`, keeping the row-wise version for verification."""
from pathlib import Path

W = Path(__file__).parent
p = W / "pbrnet" / "descriptor.py"
s = p.read_text()

old_fast_sig = "def sample_exact_fast(pyr, ys, xs, H, W, mode, hint=None, ext=EXT):"
assert s.count(old_fast_sig) == 1
s = s.replace(old_fast_sig, "def sample_exact(pyr, ys, xs, H, W, mode, hint=None, ext=EXT):")

old_row_sig = "def sample_exact(pyr, ys, xs, H, W, mode, hint=None, ext: int = EXT) -> torch.Tensor:"
assert s.count(old_row_sig) == 1
s = s.replace(old_row_sig, "def sample_exact_rowwise(pyr, ys, xs, H, W, mode, hint=None, ext: int = EXT) -> torch.Tensor:")

old_doc = '''    """Descriptor at *original* coordinates (ys, xs) from a pyramid built on `extend_img`.

    Indexes each level with 2-D coordinates directly.  Flattening a level per call
    (`permute(1,2,0).reshape(-1,3)`) copies the whole level because the permute is not
    contiguous - on a 1024^2 set that is 9 x 19 MB of pointless copying per image and it used to
    dominate the cost of building the evaluation cache.
    """'''
new_doc = '''    """Row-by-row reference assembly, kept for equality tests against the fast path.

    Indexes each level with 2-D coordinates directly.  Flattening a level per call
    (`permute(1,2,0).reshape(-1,3)`) copies the whole level because the permute is not
    contiguous - on a 1024^2 set that is 9 x 19 MB of pointless copying per image and it used to
    dominate the cost of building the evaluation cache.
    """'''
assert s.count(old_doc) == 1
s = s.replace(old_doc, new_doc)
p.write_text(s)
print("sample_exact is now the fast assembly; row-wise kept as sample_exact_rowwise")

# the equality test must compare the two implementations
p = W / "test_fast_sample.py"
s = p.read_text()
s = s.replace("a = D.sample_exact(pyr, ys, xs, H, W, mode, hint)", "a = D.sample_exact_rowwise(pyr, ys, xs, H, W, mode, hint)")
s = s.replace("b = D.sample_exact_fast(pyr, ys, xs, H, W, mode, hint)", "b = D.sample_exact(pyr, ys, xs, H, W, mode, hint)")
s = s.replace("D.sample_exact(pyr, ys, xs, H, W, \"circular\", hint)\n        ta", "D.sample_exact_rowwise(pyr, ys, xs, H, W, \"circular\", hint)\n        ta")
s = s.replace("D.sample_exact_fast(pyr, ys, xs, H, W, \"circular\", hint)\n        tb", "D.sample_exact(pyr, ys, xs, H, W, \"circular\", hint)\n        tb")
p.write_text(s)
print("test_fast_sample.py compares row-wise against fast")
