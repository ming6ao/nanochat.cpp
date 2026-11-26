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

`src/<name>_main.cc` is a thin alias that calls the same handler, so an old
label, path, or log pattern keeps working. The alias passes its argument list
through unchanged, which is why every handler has the shape of a `main`.

## One flag table (open)

One parser serves every subcommand. The flags themselves are still bound one
call at a time, and each command carries its own usage literal in
`src/<name>_command.cc`.

The target is one declaration per flag, with a type, a default, a help line, and
the commands that accept it. The usage text would then come from that table, and
one strictness rule would cover every command.

The guard comes first. One test must pin each command's help text and a sample
parse of every flag it accepts, so a changed default fails the test instead of
passing review. `//src:cli_test` pins the parser rules, and it does not pin a
help text.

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
