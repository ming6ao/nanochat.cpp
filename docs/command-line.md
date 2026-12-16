# The command line

One binary runs every stage command. It holds the flag parser, the sandbox
check, and the help text once, so nine commands share one grammar. A command
lives in `src/<name>_command.cc` and exports one `Run<Name>` function with the
shape of a `main`.

`tools/nanochat` is the entry point. It picks a sandbox profile, applies the
budget, and runs the binary, so a command never needs to know how it is
supervised. A command started outside the entry point exits with the corrective
command, because every handler calls the sandbox guard first.

## The grammar

```text
nanochat_cli <subcommand> [flags]
```

- A flag takes its value as `--flag value` or as `--flag=value`.
- A switch takes no value. `--switch=yes` is an error, and the parser says so.
- An unknown flag stops the parse, names itself, and prints the usage.
- `-h` or `--help` prints the usage and stops. Before the subcommand it prints
  the table of subcommands, which is the table below.
- A missing subcommand prints the same table and exits with code 2. An unknown
  subcommand exits with code 2 as well.

The parser holds five kinds of flag: a switch, a switch that defaults on, a
text value, an unsigned integer, and a model value. A model value writes one
field of the model description, so the ten model flags below are the whole
vocabulary for a shape.

## The model flags

`--layers`, `--heads`, `--kv-heads`, `--hidden`, `--seq`, `--vocab`,
`--padded-vocab`, `--window-pattern`, `--rope-base`, and `--value-embedding`
each write one field of the model description. A command that reads a
checkpoint takes them as an override, and a command that writes one records
them.

## The sandbox

The guard is the first call in every handler. It reads the profile the entry
point set, checks the CPU, memory, and device budget, and refuses to start
outside `tools/nanochat`. The profiles, and the numbers in them, are in
[sandbox.md](sandbox.md#profiles).

## The old program names

An old program name is a row in the subcommand table of `src/harness/commands.cc`. The
row names the command, the old name, and the one handler both reach, so an old
label, path, or log pattern keeps working. The handler has the shape of a
`main`, and it passes its argument list through unchanged.

Two programs sit outside that table. `//src/spec:plan_main` prints the
device-and-graph plan, and it links the public headers alone, so a plan needs no
model, no checkpoint, and no tokenizer. `//src/tokenizer:tok_train_main` trains
a byte pair encoding vocabulary and writes an `NCTOKEN1` artifact, and the
tokenizer package is a host utility with no kernel dependency.

## One flag table

`src/harness/cli.h` holds one `FlagSpec` row per flag name. Each row states its type,
default, help line, and accepted commands. The table has a row for each alias.

A row uses one default when its commands agree. If a flag has different
existing defaults, the row holds one value per command. Keep each difference in
that row. The generated usage shows the default for its command.

The parser builds its entries and usage text from the same table. Each command
binds its storage or custom value handler. It does not keep a separate usage
literal.

`//src/harness:cli_test` pins the generated usage and each command's parser defaults. It
also parses every flag the command accepts. A changed default, accepted flag, or
help line fails this test.

## The subcommands

The table is generated from the command table of the source, so a new
subcommand adds one row and one handler. The generator is
`tools/doc_facts.py --write`.

<!-- BEGIN GENERATED: subcommands -->
| Subcommand | Purpose |
|---|---|
| `train` | one training run over packed parquet rows |
| `eval` | forward-only bits-per-byte evaluation |
| `generate` | sample tokens from a checkpoint |
| `score` | stateless scorer over one evaluation fixture |
| `sft` | supervised fine-tuning on a packed SFT shard |
| `rl_worker` | the reinforcement-learning worker the Python bridge drives |
| `rl_step` | one file-driven reinforcement-learning step |
| `roofline` | the roofline bound and the attainment record |
| `eval_bench` | the forward-only evaluation benchmark |
| `step_bench` | one training step, phase by phase, against the roofline |
<!-- END GENERATED: subcommands -->

## The entry point

`tools/nanochat` is the only legal way to run the tree. Every executable calls
the sandbox guard at startup and stops with the corrective command when it was
started any other way, so a test, a benchmark, and a stage command all begin
here.

The entry point has four jobs for the command it is given: it chooses a sandbox
profile, it applies that profile's budget, it submits the job to the GPU queue
when the command needs the device, and it runs the binary under the budget. The
profiles are in [sandbox.md](sandbox.md#profiles), and the queue is in
[gpu-scheduling.md](gpu-scheduling.md#the-local-queue).

The table is generated from the command table that
`python/nanochat_cpp/_entry.py` states, so a new subcommand is one row there,
and its summary is the help line the entry point prints. A row marked as an
alias forwards to another command and reads the same. The generator is
`tools/doc_facts.py --write`.

<!-- BEGIN GENERATED: entry-point-subcommands -->
| Command | Summary |
|---|---|
| `build` | build one backend product: cpu (default), cuda, or cudasim; --all builds every target; [targets...] replaces the product |
| `test` | run tests; every test is sandboxed per action, and every GPU action is submitted to the queue `--profile NAME` runs the suites as one `--no-compile` skips the device compile that a profiled run performs first declared device (backends/*/caps.json): it compiles the device backend for that GPU, then selects the reference engine and passes the profile. Suites: api correctness device fp8 gemm graph host kernel profile all (default all, as //tests:sim_all; a host with no toolkit states //tests:sim_host, which is that suite minus the device leg). `graph` is the model on the emulated backend, and it needs `--config=cudasim` with `--config=sim`. A host with no CUDA toolkit runs `//:host_tests` by default, because `//...` cannot be analyzed. |
| `check` | build, then CPU tests (and GPU tests with --gpu) |
| `lint` | style gate: clang-format + the text checks |
| `shutdown` | stop this workspace's Bazel server now |
| `prune` | reap orphaned Bazel output bases (dry run by default) |
| `image` | the device-build image: build, status, run; `run -- <cmd...>` mounts the checkout, the Bazel home, and the build lock, and runs as you, so only the toolchain is the image's; --profile NAME sets the container's limits (default build), --net host\|deny its network, and --print prints the command |
| `gpuq` | the GPU job queue: submit, list, status, wait, logs, cancel, start, stop, prune |
| `session` | the agent session scope: start, status, stop; options: --id NAME --net host\|deny --agent NAME --architect; a build in a session worktree runs inside the boundary |
| `run` | run a command under a sandbox profile; a GPU profile is submitted to the queue |
| `dist` | one process per rank; one queue job for the group; sets the NANOCHAT_* rank variables and expands a `{rank}` token in the command |
| `client` | one client process; one queue job for the full device set; the client sees all local devices as one mesh |
| `train` | alias for: run train -- <cmd...> (an alias) |
| `rl` | alias for: run train -- <cmd...> (an alias) |
| `eval` | alias for: run eval  -- <cmd...> (an alias) |
| `bench` | build and run a named benchmark in the queue; `all` runs every one the GPU takes; `-- <cmd...>` runs a binary the caller names. --out DIR keeps one document per binary, --merge PATH joins them |
| `profile` | build + run the attention benchmark in the queue |
| `roofline` | build + run the performance model (roofline bound) CPU only, no GPU queue |
| `attain` | join a bound with a measurement |
| `devices` | list the declared device names (backends/*/caps.json) |
| `pgo` | the profile-guided optimization loop: measure, trace, analyze, compare, status |
| `doctor` | print environment, device, sandbox, and queue state |
| `verify` | alias for: run t2-parity -- <cmd...> (an alias) |
| `gpu` | submit one job to the GPU queue |
| `help` | this message |
<!-- END GENERATED: entry-point-subcommands -->

## Exit codes

A test target, a shell pipeline, and the GPU queue each read the code, so every
code the binary produces has one meaning.

- `0` states success. A help request is a success too, so `help`, `-h`, and
  `--help` print a usage block and exit `0`, as does a handler that finishes
  its work.
- `2` states that the run did not begin: a usage or argument error, a missing
  or unknown subcommand, or a start outside the entry point. A usage error is
  an unknown flag, a flag with no value, a value after a switch, a value the
  parser cannot read, or a required flag that the command did not receive. The
  sandbox guard stops a binary that the entry point did not launch, and the
  hardware-correctness gate of a training run stops a device it cannot use.
  Each of those exits with `2`.
- Any other non-zero code is the handler's own. The subcommand dispatch returns
  the handler's value unchanged, and a handler has the shape of a `main`, so a
  failure after the parse exits with the code that handler chose: `1` for a
  fixture it cannot read, for instance. Nothing rewrites a handler's code.

## See also

- [sandbox.md](sandbox.md#profiles) — the profiles and the budget of each.
- [gpu-scheduling.md](gpu-scheduling.md) — the queue that owns the device.
- [data.md](data.md) — the tokens a training command reads.
- [post-training.md](post-training.md) — the chain that runs `sft` and `rl_step`.
- [emulation-engine.md](emulation-engine.md) — the simulator a `--config=sim`
  build runs against.
