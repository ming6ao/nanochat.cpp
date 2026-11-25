# Contributing

This is a from-scratch, small-surface codebase. The goal is that the mainline
stays readable enough to audit in one sitting, so changes should keep it that
way. For how multiple agents share the single host, see [AGENTS.md](AGENTS.md);
this file covers code conventions and the definition of done for a human
contributor.

## Style

- Project: `nanochat.cpp`. Namespace: `nanochat`.
- C++20. Host code in `.cc`/`.h`; CUDA in `.cu`; device helpers in `.cuh`.
- **Google C++ Style Guide**, enforced with `clang-format --style=Google`
  (80 columns, 2-space indent). CUDA follows the same conventions.

| Element | Convention | Example |
|---|---|---|
| Files | `lower_snake.cc/.h` | `rms_norm.cu`, `model.h` |
| Namespace | `lower_snake` | `nanochat`, `nanochat::kernels`, `nanochat::cuda` |
| Types | `PascalCase` | `class Model`, `struct Config`, `enum class DType` |
| Functions | `PascalCase` | `TrainStep()`, `RmsNormForward()` |
| Accessors | `snake_case` | `seq_len()`, `set_lr()` |
| Variables | `snake_case` | `batch_size`, `num_layers` |
| Members | `snake_case_` | `num_layers_`, `workspace_` |
| Constants | `kPascalCase` | `kSoftcap`, `kRopeBase` |
| Enum values | `kPascalCase` | `DType::kFp32` |
| Device kernels | `PascalCaseKernel` | `__global__ void RmsNormKernel(...)` |
| Macros | `NANOCHAT_*` | `NANOCHAT_CHECK_KERNEL_PARAMS(family, cond)` |
| Guards | `NANOCHAT_PATH_FILE_H_` (or `#pragma once`) | `NANOCHAT_KERNELS_H_` |
| Errors | no exceptions; fail fast | `absl::Status`, or `bool` plus `std::string* error` at a frozen header |

The tree sets no exception flag today, and no source throws. Write a callee so
that it reports a failure and returns it, because a device build can drop
exceptions. Prefer `std::span`, `constexpr`, `[[nodiscard]]`, `std::unique_ptr`.

A new third-party dependency needs an admission record in
[docs/dependency-admission.md](docs/dependency-admission.md) before review. No
dependency reaches a frozen header, the kernel seam, a device pass, or the C
ABI.

Run `tools/nanochat lint` before a commit. It runs `clang-format` in check mode
plus the text checks: no using-directive, project-relative includes, no C-style
cast, ASCII only, and no preprocessor test of the build precision. The project
skill `.agents/skills/google-cpp-style/` carries the same rules.

## Definition of done

Run `tools/nanochat check` (build plus CPU tests), `tools/nanochat lint` (the
style gate), and `tools/nanochat test --gpu <target>` for small-shape GPU
correctness. The full checklist, including finite-difference checks, oracle
parity, and formatting, is in
[docs/testing.md](docs/testing.md). Never call `bazel test` or a test binary
directly; the entry point is what applies the sandbox. See
[docs/sandbox.md](docs/sandbox.md).

## Where to change what

- The backend seam is [docs/kernels.md](docs/kernels.md). Adding hardware means
  a new `backends/<x>/`; see [docs/build.md](docs/build.md).
- A third-party dependency is
  [docs/dependency-admission.md](docs/dependency-admission.md).
- The public model API and the five graphs are [docs/model.md](docs/model.md).
- An example under `examples/` includes only `include/nanochat/**` and the
  `src/*.h` headers that carry a stability note. No vendor header, and no
  `backends/` include. Today every example gets what it needs from the public
  headers alone, so a missing symbol is a gap in `include/nanochat/` to fill,
  not a reason to reach inside `src/` or `backends/`. Both examples are also
  `cc_test`s, so `tools/nanochat check` covers them; see
  [docs/examples.md](docs/examples.md).
- Design decisions and the invariants that constrain them live in
  [docs/build.md](docs/build.md) and the reference set under
  [docs/](docs/README.md). Keep frozen headers `nanochat/{kernels,tensor,config,
  model,plan,model_spec}.h` architect-owned, and prefer additive changes.

## Reviewing a model or device bring-up

A bring-up adds a directory, `models/<name>/` or `backends/<name>/`, and edits
nothing else. Reject the change if it edits a frozen header, a shared source
file, a shared build file, or another package for one model or one device.
Accept it only if a contract extension lands first. The authority and the full
list are §13 of
[docs/model-and-device-bringup.md](docs/model-and-device-bringup.md).
