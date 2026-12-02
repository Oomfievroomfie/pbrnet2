# MACHINE.md - this workstation's environment

Everything here is a property of *this* machine, not a rule about the work. It is split out of `AGENTS.md`
so that the rules there stay portable and this file can be rewritten when the hardware or the toolchain
changes. Numbers measured on this machine belong in `REPORT.md`; this file only says what the machine is and
which paths/quirk/backends apply.

## The audit workstation (not this one)

Everything in this section belongs to the external audit that produced REPORT.md sections 8.31 and the
`descrconvgate_thumb8prior` arms; the numbers in 8.31 were measured there, and 8.32 reproduced them here
on CPU. The material-family experiments used an i7-8700K and a Radeon RX 7900 XT
(`gfx1100`) on Arch Linux. The CPU environment used Python 3.13 and PyTorch 2.15 CPU. The GPU
environment used Python 3.13 and PyTorch 2.13 with ROCm 7.1. `work/train_thumb.py --device cuda`
uses PyTorch's GPU API on this backend. Its default device is CPU.

The GPU is exposed on the host through `/dev/kfd` and `/dev/dri/renderD128`. They were absent in
the sandbox. A host HIP allocation and the PyTorch batch self-test passed. Tinygrad's direct AMD
backend returned an error when allocating host-visible VRAM on the same hardware. The host's
firmware configuration was not changed.

Keep PyTorch's Linux GPU caches under the checkout by setting `XDG_CACHE_HOME`,
`MIOPEN_USER_DB_PATH` and `MIOPEN_CUSTOM_CACHE_DIR` to directories under `ignore/`.

## Original Windows workstation

### Python environment

* The working environment is `work/.venv`. Always call it explicitly:
  `work\.venv\Scripts\python.exe work\script.py`.
* **Set `UV_CACHE_DIR` to the repo's `.uvcache` before any `uv` command.** uv's default cache at
  `%LOCALAPPDATA%\uv\cache` is not writable here and every uv command fails with `os error 5` until it is
  redirected. `.uvcache/` is git-ignored.
* `uv venv` / `uv pip install --python <env>\Scripts\python.exe` are the working forms. `python -m venv`
  dies at `ensurepip` here: the sandbox blocks piped subprocess stdio, which leaves an env with no pip, after
  which the obvious retry is `pip install`, which is the wrong tool twice over. That is the local reason for
  the `uv`-only rule in `AGENTS.md` section 7, not a justification for it - the rule holds everywhere.
* PyTorch in `work/.venv` is **CPU only** (torch 2.15). There are no Windows ROCm wheels. GPU training goes
  through tinygrad (`work/tg_train.py`) on its OpenCL backend.

### GPU and backend

* Windows AMD desktop with an **RX 6800**.
* The AMD HIP SDK is installed (`C:\Program Files\AMD\ROCm\6.1`, `6.2`) and Vulkan is present, but **no
  OpenCL ICD is registered** (`HKLM\SOFTWARE\Khronos\OpenCL\Vendors` does not exist) - an OpenCL-based GPU
  backend needs AMD's OpenCL component installed first. Check the backend before claiming a GPU works.
* GPU runs need `DEV=CL`, `PARALLEL=0` and `XDG_CACHE_HOME=<repo>\.tgc` in the environment. Without
  `PARALLEL=0` tinygrad tries to build a worker pool and dies with `PermissionError: [WinError 5]` on a
  named pipe.
* Measured throughputs, batch ceilings and memory figures are in `REPORT.md` sections 4, 8.11 and 8.23, not
  here - they are results, and they belong with the runs that produced them.
* **A bounds-violating gather on the device returns 0 rather than raising.** A 4-element device tensor
  indexed at position 10 gives `[0, 1]`; there is no error. That is why every auxiliary table's length is
  asserted at load instead of trusted.
* Wall-clock on this machine, at 32 768 px/step (`work/tg_train.py`, 196 k-parameter models):
  33 M px / 1017 steps ~ **2.5 min**; 240 M px / 7324 steps ~ **16 min**; 960 M px / 29 297 steps
  ~ **50 min**. Roughly 120-140 ms/step once the jit has traced.

### Shell

* Use `C:\Program Files\Git\cmd\git.exe`. msys git fails here with
  `CreateFileMapping ... Win32 error 5`.
* `cmd` on PATH is the msys shim and cannot run in a pipeline; use `C:\Windows\System32\cmd.exe`, or set
  `$env:NAME` directly in PowerShell.
* PowerShell is for running commands, not for editing files: no `&&`, no heredocs, no multi-line inline
  Python - write a script file instead. (The *rule* that text files are edited with the file tools is in
  `AGENTS.md` section 4; it applies everywhere.)
* `pwsh` is not on PATH inside the tool shell; the available host is
  `C:\WINDOWS\System32\WindowsPowerShell\v1.0\powershell.exe`. A `.ps1` can be started with
  `powershell.exe -NoProfile -ExecutionPolicy Bypass -File work\<script>.ps1`.
* `work/runs.ps1 "<prefix>" "<tag> --flags;tag2 --flags"` trains sequentially and logs to
  `runs/<prefix>.txt`; let it finish. `work/runs_thumb.ps1` does the same for the thumbnail architecture and
  defaults to a 33 M px test pass.
