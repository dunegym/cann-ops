# AGENTS.md

Notes for ZCode agents working in this repository. Only what is not obvious from the code.

## What this repo is

Ascend C custom operators written for CANNJudge (https://cannjudge.cn) contests, plus the tooling that submits them.
Nothing here is a library or an application: the deliverable of an operator is the set of *editable* source files
that the judge compiles, runs and scores.

## Layout: main at the root, one worktree per operator

The root checkout is `main` only. Each operator is developed on a branch of its own name, checked out as a git
worktree under `workspace/`:

| Path | Content |
| --- | --- |
| `ConvTranspose2D/`, `MlaProlog/` at the root | `main`'s copy of each operator: judge-confirmed state. Read it, never edit it here |
| `workspace/<Op>/` | Git-ignored worktree of branch `<Op>`. A worktree is a full checkout, so the operator itself is at `workspace/<Op>/<Op>/`; the other directories are there too and stay untouched |

An operator directory looks the same in both:

| Path | Content |
| --- | --- |
| `<Op>/project/code/` | The judge's project template: `op_host/`, `op_kernel/`, `examples/`, `samples/`, `tests/ut/`, `build.sh` |
| `<Op>/project/.cannjudge-project.json` | Manifest from the judge: problem id, plus an `editable` flag and a SHA-256 per file |
| `<Op>/submit.py` | Submission wrapper: `--dry-run`, submit, `--query ID` |
| `ConvTranspose2D/bench/`, `MlaProlog/benchmarks/`, `MlaProlog/tests/` | NPU harnesses and CPU tests; never uploaded |
| `<Op>/work/` | Git-ignored scratch inside the worktree: candidate code trees, snapshots of judged submissions, patch scripts. Never commit it; copy a winner back into `project/code/` |

`skills/` is vendored from cann-learning-hub under the CANN community licence (`skills/LICENSE`). Both `submit.py`
scripts import `skills/cannjudge-submit/`, so edits there change submission.

## Branch workflow

- Do an operator's work in its worktree (`workspace/<Op>/`), on its branch, and commit there as you go. Nothing
  leaves the branch until a CANNJudge result confirms progress.
- The root stays on `main`, which takes an operator's progress only as a merge after the judge confirmed an
  improvement: in the root, `git merge --no-ff <Op>` with a subject that says what was confirmed (for example
  `Merge MlaProlog into main with validated short-sequence caching (judge 23.45)`), then `git push`. The policy
  pushes `main` only; leave the operator branches unpushed unless asked.
- Repo-wide files (`AGENTS.md`, `.gitignore`, the root `README.md`, `skills/`) are changed on `main` in the root and
  picked up by a branch with `git -C workspace/<Op> merge main`. An operator branch otherwise touches only its own
  directory plus its own lines in `.gitattributes`, so the two branches merge into `main` independently.
- `git worktree list` shows the checkouts. Don't remove a worktree to tidy up: the branch's uncommitted state and
  its `work/` scratch live only there.

## The one hard rule: editable vs. read-only files

- Only the files marked `"editable": true` in the manifest may change. For both operators today these are the seven
  `op_host/<op>_def.cpp`, `op_host/<op>_infershape.cpp`, `op_host/<op>_tiling.cpp`,
  `op_kernel/<op>_tiling_data.h`, `op_kernel/<op>_tiling_key.h`, `op_kernel/<op>.cpp`, `op_kernel/<op>.h`.
- Everything else under `project/code/` belongs to the judge's template. `submit.py` aborts with
  `Read-only template file modified` when a file's raw-byte SHA-256 differs from the manifest. A defect in
  `build.sh`, a CMake file, `examples/`, `samples/` or `tests/ut/` is worked around in an editable file, never patched in place.
- Line endings count. About ten read-only files per operator are CRLF and `.gitattributes` pins them `-text !eol`.
  Never run a formatter or a line-ending normaliser over `project/code/`, and pin new template files the same way.
- `submit.py` uploads only manifest entries, so code added in a new file never reaches the judge.
  MlaProlog keeps two kernels in one header for this reason.
- When a problem's template is re-downloaded, commit the new manifest together with every file it lists.
- Keep the operator prototype (inputs, outputs, attributes, dtypes) exactly as given. `<op>_def.cpp` is editable,
  but the judge's read-only example and tests are compiled against the original signature.

## Commands

Run these from the operator's worktree (`workspace/<Op>/`); the paths below are relative to it, so they read the
branch's files, never `main`'s.

This checkout (Windows, Git Bash) has Python, pytest and g++ but no CANN toolchain and no NPU. Only the Python tests
run here; builds, UT, examples and NPU benchmarks need a Linux host with CANN loaded. Where that host is and how to
reach it is user-specific and not in the repo: ask, or check ZCode memory.

```bash
# offline. All pass on Windows, one POSIX-only test is skipped.
python -m pytest MlaProlog/tests skills/cannjudge-submit/tests -q

# manifest check without a login (prints the problem id, or the file that breaks the rule above)
python -c "import sys; sys.path.insert(0, 'MlaProlog'); import submit; print(submit.collect_submission_files()[0])"

# pre-flight for a submission: needs a local CANNJudge session, sends nothing
python ConvTranspose2D/submit.py --dry-run
python MlaProlog/submit.py --dry-run
python ConvTranspose2D/submit.py --dry-run --code-dir ConvTranspose2D/work/<candidate>/code   # judge a work/ tree
```

On the Linux host, after `source <CANN>/set_env.sh`, from `<Op>/project/code/`:

```bash
bash build.sh -j4                                   # custom-op RUN package for ascend910b
DEVICE_ID=0 bash build.sh -j4 -e                    # + build and run the example on the NPU, compare with samples/
GTEST_SOURCE_DIR=/path/to/googletest NLOHMANN_JSON_INCLUDE_DIR=/path/to/json/include bash build.sh -j4 -u   # CPU UT
```

GoogleTest (1.14.0) and nlohmann/json (3.11.3) come from local sources, nothing is downloaded; CPU UT also needs the
toolchain's `tikicpulib`. MlaProlog's UT runs `samples/sample.py`, which needs numpy and `ml_dtypes`.
Details are in `MlaProlog/project/code/README.md`.

NPU harnesses:

```bash
# MlaProlog, from MlaProlog/ after a build
DEVICE_ID=0 python3 benchmarks/short_npu.py --rows 5 6 7 8     # or --cases 1 2 ... 10; --code <other built code dir> for an A/B

# ConvTranspose2D, from ConvTranspose2D/bench/; every script takes the path of a test_npu binary
python run_npu_test.py <test_npu>                            # fixed case table, PyTorch golden, tolerance and timing; needs torch
python run_random_test.py <test_npu> [seed] [count]          # random shapes in the Tiny window against a numpy fp32 reference
python debug_case.py <test_npu> dtype has_bias n c_in h_in w_in c_out k_h k_w stride padding output_padding dilation [seed]
```

`test_npu` and `stress` are host programs built against the installed custom-op package's aclnn headers.
`build.sh` does not build them and their recipe is not in the repo.

## Kernel layout

**ConvTranspose2D.** `op_host/conv_transpose2_d_tiling.cpp` picks a TilingKey, `op_kernel/conv_transpose2_d.cpp` maps it
to a class and a task type, and all classes live in `op_kernel/conv_transpose2_d.h`.

| Key | Class | Task type |
| --- | --- | --- |
| 0 / 1 | `ConvTranspose2D<half or float>` | vector only |
| 2 / 3 | `ConvTranspose2DCube<half or float>` | Cube + vector (`MIX_AIC_1_2`) |
| 4 / 5 | `ConvTranspose2DDirectConv<half or float>` | Cube + vector |
| 6 / 7 | `ConvTranspose2DTiny<half or float>` | vector only; reads its own packed args instead of the full tiling struct |

Adding a key means editing the list in `conv_transpose2_d_tiling_key.h`, the `KERNEL_TASK_TYPE` lines in the entry
file and the `SetTilingKey` calls in the host tiling.

**MlaProlog.** `op_kernel/mla_prolog.h` holds two kernels: `NsMlaPrologFx::MlaPrologFx` (TilingKey 0, Cube plus
recomputation of the elements near the BF16 rounding boundary) and `NsMlaProlog::MlaPrologKernel` (TilingKey 1, the
exact vector kernel, which the Fx kernel extends). It launches one block per AI core in `MIX_AIC_1_2`, so both vector
sub-cores of a block work. `op_host/mla_prolog_tiling.cpp` picks the key and lays out the workspace.

Correctness bar: a precision ratio of 1 on every judge point, which the kernels reach by matching
`samples/reference.py` element for element. The reference's matmuls are sequential fp32 BLAS-panel sums, and its
RmsNorm and RoPE rounding is mirrored step by step; a plain Cube matmul does not reproduce this. Read the comment at
the top of `mla_prolog.h` before touching the arithmetic or the accumulation order.

## CPU tests anchor on source text

`MlaProlog/tests/test_host_tiling.py` and `test_rms_math.py` have no CANN SDK. They cut text out of the real sources
by literal anchors (`"__aicore__ inline uint32_t BitsOf"`, `"    const int64_t aicNum ="`, `"inline void Mat4Block("`,
`"inline void StageMat23Aiv"`, ...) and compile it with `g++` against a stand-in preamble that defines the CANN macros
the host tiling uses. Renaming or reformatting those functions, or making the host tiling depend on another CANN API,
breaks them: update anchors and preamble in the same change. New CPU tests go beside them, use the same
cut-and-compile trick for device code, and must run without the CANN SDK.

## Submitting to CANNJudge

- Read `skills/cannjudge-submit/SKILL.md` before any login or submission. Ask for the login method before a new
  login, never echo or store a password, and treat the session file (`~/.cannjudge/session.json`, DPAPI-encrypted on
  Windows, not portable to Linux) as a credential.
- Take the problem spec, dtypes, precision rules and CANN version from the problem page each time. The project
  READMEs target CANN 9.0.0/9.1.0; a green build on another release does not prove the judge's compile passes.
  Do not try to reach hidden test cases.
- Submissions are scarce: roughly three minutes apart, with a daily quota. Always `--dry-run` first, and after a
  timeout or a lost submission id query the account's submissions instead of posting again.
- The judge filters the uploaded text before creating a submission and rejects it with HTTP 400
  `提交代码中存在不合规内容` without naming the token. Banned (seen on submissions in December 2026): the printf family
  and the whole word `Replay` with a capital R (`ReplayStep` passes). `TODO`, `FIXME` and `#if 0` are reported as
  flagged too, unverified here. Keep debug output out of the editable files.

## Experiment log

`MlaProlog/benchmarks/README.md` records every judged MlaProlog version with its submission id, score, per-point
times and verdict, in Chinese. Read it before proposing an optimisation (most obvious ideas have been tried) and
append an entry for each new judged version. The `*.patch` files next to it are historical experiments, applied with
`git apply --directory=MlaProlog <patch>` from the commit named in the log. `short_npu.md` explains the timing
method and why single runs are noisy.

## Read before changing

| Area | Read |
| --- | --- |
| Anything that will be submitted | The hard rule above, then `skills/cannjudge-submit/SKILL.md` |
| `op_kernel/*` or `op_host/*_tiling.cpp` | The comment at the top of the kernel header; for MlaProlog also `MlaProlog/benchmarks/README.md` |
| Build, UT, examples | `<Op>/project/code/README.md`, `skills/ascendc-ops-project/SKILL.md` and its `references/` |
| `skills/cannjudge-submit/` | `skills/cannjudge-submit/README.md`; run its tests after the change |
| A file outside one operator directory | Change it on `main` in the root, as "Branch workflow" says |
