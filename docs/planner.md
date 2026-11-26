# The planner

A plan answers one question: on this device, which implementation runs each
composition of this graph, and why not when nothing can. `BuildPlan` answers it,
and the answer is a value that a caller can print, compare, or refuse.

The name is overloaded in the tree, and the distinction is worth one paragraph.
*This* plan is the device-and-graph plan. `python/nanochat_cpp/plan.py` is the
training-hyperparameter planner: it chooses learning rates, batch sizes, and
schedules, and it never chooses an implementation. The two do not call each
other, and the names are not synonyms.

## The request

`PlanRequest` holds three things: the model description, the graph kind, and the
device index. A negative index means the backend's default device. The model
description is borrowed, so it must outlive the call.

## The graphs

Five kinds, closed: train, prefill, decode, eval, and generate. The topology of
each one lives in the graph files. A plan chooses implementations inside a
graph, and it never chooses new topology, so a backend cannot reorder a block or
add an edge.

## The compositions

Ten, closed, and the names travel: `embedding`, `rms_norm`, `qk_prep`,
`attention`, `mlp`, `classifier`, `value_gate`, `grad_norm`, `adam_w`, and
`muon`. A composition is not a kernel name. It is the piece of the graph that
one family implements whole, so a capability declaration and a registration
spell it exactly as `CompositionName` does.

## The registration

A backend offers a fused family by returning a static array of `FusedOverride`
entries. An entry names a composition, a family, and one capability bit. It
names no graph, no block, and no kernel symbol.

A registration whose bit is clear is ignored, not rejected, so a backend lands
the entry before the family passes its gate. The bit is the switch. Four
compositions have a legal fusion under the boundary rule: `rms_norm`,
`qk_prep`, `attention`, and `classifier`.

## The answer

`Plan` holds `ok`, the graph, the device, and the identity of the description it
was built for. `choices` holds one entry per composition the graph runs, and
each entry names the implementation, states whether a fused family won, and
lists every candidate it declined with the reason. `gaps` lists the
compositions that could not be placed, and it is empty exactly when `ok` is
true.

## When it refuses

Three refusals, and none of them throws: a null model description, a description
that fails validation, and a device that does not report the bits the
description requires. Each returns a plan with `ok` false, every unplaceable
composition in `gaps`, and the same summary in `why_not`.

## Purity

`BuildPlan` reads the description, the graph kind, the device index, and
`kernels::GetCaps`. It allocates no device memory, launches no kernel, warms no
cache, and changes no global state. Two calls with equal inputs return the same
plan.

That is what lets a test build a plan for a fabricated capability mask, and it
is what lets the emulation tier prove a backend before that backend exists.

## Who reads it

`Model::Create` builds a plan before it allocates. `//src:plan_main` prints one,
and `tools/nanochat doctor` runs it with a probe description, so a user sees the
plan before a model loads. Two tests hold it: `//src:plan_test` for the same
device cases and `//tests:plan_gate_test` for the gate.

## See also

- [model.md](model.md) — the graphs a plan chooses inside.
- [emulation-engine.md](emulation-engine.md#the-device-answer) — the capability
  negotiation a plan reads.
- [kernels.md](kernels.md#the-seam-and-its-four-tiers) — the families a plan
  chooses between.
- [model-bringup.md](model-bringup.md#the-conformance-matrix) — the matrix a
  bring-up adds its row to.
