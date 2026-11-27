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

An old program name is a row in the subcommand table of `src/commands.cc`. The
row names the command, the old name, and the one handler both reach, so an old
label, path, or log pattern keeps working. The handler has the shape of a
`main`, and it passes its argument list through unchanged.

Two programs sit outside that table. `//src:plan_main` prints the
device-and-graph plan, and it links the public headers alone, so a plan needs no
model, no checkpoint, and no tokenizer. `//src/tokenizer:tok_train_main` trains
a byte pair encoding vocabulary and writes an `NCTOKEN1` artifact, and the
tokenizer package is a host utility with no kernel dependency.

## One flag table

`src/cli.h` holds one `FlagSpec` row per flag name. Each row states its type,
default, help line, and accepted commands. The table has a row for each alias.

A row uses one default when its commands agree. If a flag has different
existing defaults, the row holds one value per command. Keep each difference in
that row. The generated usage shows the default for its command.

The parser builds its entries and usage text from the same table. Each command
binds its storage or custom value handler. It does not keep a separate usage
literal.

`//src:cli_test` pins the generated usage and each command's parser defaults. It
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
| `roofline` | the performance model and the roofline report |
| `eval_bench` | the forward-only evaluation benchmark |
<!-- END GENERATED: subcommands -->

## See also

- [sandbox.md](sandbox.md#profiles) — the profiles and the budget of each.
- [gpu-scheduling.md](gpu-scheduling.md) — the queue that owns the device.
- [data.md](data.md) — the tokens a training command reads.
- [post-training.md](post-training.md) — the chain that runs `sft` and `rl_step`.
- [emulation-engine.md](emulation-engine.md) — the simulator a `--config=sim`
  build runs against.
