# Decisions

Trade-offs taken while the maintainer was away. Each entry: what, why, how to revisit.

## 2026-10-13 — Core seeded from the GcdrNet engine

The GcdrNet `ExecPlan` design (shape-specialized lowering → fusion → layout → arena, one IR for
CPU / Vulkan / Metal) is the trunk; SimdPaddleOCR's strengths are ported into it.
Spike (`Sdcb.GcdrNet` branch `spike/simdcore-det`) showed PP-OCR det on this engine at CPU parity
(multi-thread), lower peak memory, Vulkan correct.

## 2026-10-13 — First-party consumers use InternalsVisibleTo

SimdPaddleOCR and SimdGcdrNet register extension ops and drive fused GPU pipelines through engine
internals (`ExecPlan`, `VkGraphModel`, …). Designing a stable public extension API up front would
freeze types that are still moving. Instead the core grants `InternalsVisibleTo` to both, and they
reference an exact version (`[x.y.z]`) so a mismatched internal API cannot load.
Revisit when a third-party extension is needed.

**Superseded (2026-11-18):** the engine is no longer a package; see "Source-embedded via submodule,
all types internal" below.

**Superseded for SimdPaddleOCR (2026-11-09):** it now builds against the public API only, and its
`InternalsVisibleTo` grant is gone (its test / bench assemblies keep theirs). What it used
internals for became generic public features:

- `CpuModel` / `CpuSession`: per-shape plans with shared packed weights, output variants
  (`WithOutput`) that run on the input already written, one grow-only arena per session. Graph input
  0 at arena offset 0 is now an engine invariant (`CpuSession` checks it).
- `ModelHeads.FindSoftmaxHead`: the Softmax tail and its constant linear layer, matched on the
  compiled plan.
- `EngineProfiler`, `GpuDeviceInfo` (`VkBackend.Device` / `MetalBackend.Device`, `TryGetDefault`,
  `IsLost`), `OnnxModel.Nodes` / `TryGetInitializerShape`.
- Vulkan: `VkBufferPool` (sessions sharing device buffers; growing makes earlier sessions
  `IsStale`), public `Submit` / `Wait`, `VkBackend.OutputShape` / `Prefetch`, and `VkBatch`, a thin
  facade over the wave-split multi-unit runner. The batch wraps the runner instead of exposing a
  command-recording API: the runner's level-interleaved recording is what makes batched CTC fast,
  and a raw recording API would freeze the device layer.

A/B against the preview.7 build of the same SimdPaddleOCR commit (5800X + 3080 Ti) is in the
"public API" section of `docs/perf.md`.

**Superseded for SimdGcdrNet (2026-11-10):** it uses the public API only too, so no shipped library
has an `InternalsVisibleTo` grant any more (consumers' test / bench / device-runner assemblies keep
theirs). What it used internals for:

- Its fusions (UpHead: Resize → Add → 1x1 conv tail; ChannelShift: the shift-MLP subgraph) are engine
  built-ins, on in every NHWC plan (`CompileOptions.FuseUpHead` / `FuseChannelShift`); a test proves
  they leave the PP-OCR plans unchanged.
- `OnnxModelBuilder` composes GC-Net, the division glue and DR-Net into one model (one plan, one
  arena; inlined weights are shared, not copied). The glue `Clip(Div(x, Clip(s, eps)), 0, 1)` fuses
  into one built-in op (`FuseSafeDiv`) that GPUs compute in fp32.
- `VkImageSession` / `MtlImageSession`: pixels in, pixels out, with normalization, padding, cropping
  and alpha pass-through done by shaders in the model's command buffer (one submit per image),
  size-agnostic with grow-only budgeted buffers.

A/B against the C1 build (5800X + 3080 Ti, 1600x1152): CPU 162 vs 169 ms and Vulkan 9.1 vs 9.8 ms
(medians of 8 interleaved runs); the mixed-size realdae corpus is at parity on Vulkan and ~3% slower
on CPU (within the 5% the maintainer allowed for SimdGcdrNet). Outputs hash-identical on Vulkan;
same PSNR, peak working set and device memory.

## 2026-10-13 — GCDR glue stays in SimdGcdrNet

`bgr2nhwc` / `div6` / `nhwc2bgr` shaders, `Vk/MtlGcdrPipeline` and `PixelOps` are GCDR-specific and
were not copied into the core.

**Reversed (2026-11-10):** the glue became generic engine features (the composed model and the image
sessions above); SimdGcdrNet's own pipelines, glue shaders and `PixelOps` are deleted.

## 2026-10-13 — netstandard2.0: polyfills, not a separate kernel set

The ns2.0 build compiles the same sources. `Compatibility/Intrinsics.cs` stubs the x86/Arm/Wasm
intrinsic types with `IsSupported == false`, so the `Vector<T>` and scalar tiers run;
`Compatibility/Polyfills.cs` supplies the missing BCL members (C# 14 extension members).
Static-abstract interface kernels (`IOp`, `IAct`) became instance interfaces called on
`default(T)` (same codegen on net10). GPU backends are net10-only. Friend test assemblies that
consume both builds reference the engine with an alias (`simdonnx_ns20`) to avoid duplicate
polyfill types.

## 2026-10-13 — Intel Arc B580: avoid the 1x1 cooperative-matrix BN=32 variant

Intermittent `VK_ERROR_DEVICE_LOST` on the B580 (subgroup 16 coopmat path) also reproduces on
the old GcdrNet main. It correlates with the BN=32 1x1 coopmat conv; on subgroup-16 devices 1x1
convs now always use the BN=64 variant (`conv_cm_n64`). Stress runs went from flaky to clean
(det/rec 8/8, GcdrNet 5/5). `GCDRNET_VK_CM1X1=0` disables coopmat 1x1 entirely if it recurs.
A rare DeviceLost in GcdrNet's size-switching Vulkan test (~1 in 10 full-suite runs) remains.
*Update 2026-10-14:* most of that flakiness was test interference, see below.

## 2026-10-13 — Ship with Paddle Vulkan slower than the old hand-fused backend

*Update 2026-10-14:* the gap was 4–9% in one interleaved run (noisy: 0.97–1.43 across
runs), memory +15–23% instead of +100%. *Update 2026-10-15:* a re-run does not confirm the
4–9%: three clean interleaved rounds give tiny +19–33%, small +36–50%, medium +7–13%, and 2 of
13 new runs lost the device (re-creation then failed with `ErrorIncompatibleDriver`, CPU
fallback). See `docs/perf.md`. The remaining gap is per-new-shape setup, not kernels.

CPU met the "not slower" bar everywhere (see `docs/perf.md`); Paddle Vulkan did not (tiny +40%,
small +20%, medium +5%), and Vulkan peak working set is higher. Rather than port the old
PP-OCR-specific fused shaders into the generic engine under time pressure, the PR ships the
generic path (correct, accuracy equal or better) and lists the gap as the first follow-up.
Revisit: fusion work in `docs/perf.md` "Known gaps"; do not merge the Paddle PR to main until the
maintainer accepts or closes the gap.

## 2026-10-13 — Engine-internal tests/benches move to SimdOnnx

Paddle's kernel tests for removed kernels (`NhwcKernelTests`, conv parts of
`KernelCorrectnessTests`, `GpuSessionShapeTests`, `InferenceSessionRunContractTests`), the
`GpuBench` project and the AndroidBench GPU probes (caps, gemm, layer probe, profiling) tested
engine internals that no longer live in Paddle. They were removed; equivalent coverage lives in
`Sdcb.SimdOnnx.Tests` and `bench/Sdcb.SimdOnnx.Bench` (`gcdr-vkdiff`, `--micro`). Paddle keeps
its own tests for what it still owns (CTC/MatMul argmax head, preprocessing, pipeline).

## 2026-10-13 — Pre-release packages on the ProGet test feed

Consumers pin `Sdcb.SimdOnnx` exactly and restore it from the ProGet test feed through a
`nuget.config` with package-source mapping (only `Sdcb.SimdOnnx` comes from ProGet). Before
merging to main: publish the engine to nuget.org and delete the ProGet source.

Push with `--no-symbols`: the test feed accepts overwrites, and `dotnet nuget push` sends the
`.snupkg` next to the `.nupkg` to the same endpoint, which replaced 0.1.0-preview.4 with its symbols
package (pdbs only, no assemblies) on the first upload.

## 2026-10-14 — GPU consts pooled per model, not per identical const list

The const store used to be shared only between graphs whose const lists matched exactly; the
CTC/logits graphs (truncated outputs) of every rec shape therefore re-packed and re-uploaded the
whole model (~170 MB of allocations each, medium rec), which was the "Vulkan memory doubled".
Now each (device, model, precision) has one pool of packed entries keyed by source array +
packing kind (content-compared on a reference miss); a graph uploads only missing entries as a
new chunk, and const binds address the chunk buffer directly (`VkSlot.Direct`). Metal mirrors it.

## 2026-10-14 — Device loss: recover instead of failing forever

`VK_ERROR_DEVICE_LOST` raises `VkDeviceLostException` and marks the device lost;
`VkBackend.Default` then creates a new device on next use. Paddle finishes the failing call on the
CPU and goes back to the GPU (permanent CPU fallback only after 3 losses per session); GcdrNet
retries the image once on a fresh pipeline pool. Objects of the lost device are abandoned, not
destroyed. Tests for this are opt-in (`SIMDONNX_TEST_DEVICELOSS=1`) because they disturb every
other Vulkan test in the process.

## 2026-10-14 — B580 flakiness: what was found

- GcdrNet's Vulkan tests failed ~1 in 4–10 full runs ("size-switch differs from a fresh
  worker", earlier also DeviceLost). Two tests changed process-wide state while others ran in
  parallel: `NoFuse_MatchesFused` set `GCDRNET_NOFUSE` (other tests then compiled unfused graphs)
  and the ConvDot route test flipped `ConvDot` on the shared device. Fixed with
  `CompileOptions.Fuse` and a private device for the ConvDot test: 0 failures in 25 + 10 runs.
- Validation layers (core, thread safety) on a 4-worker Paddle Vulkan run: clean. GPU-assisted
  validation on the GcdrNet Vulkan tests: no out-of-bounds access; it reports shared-memory races in
  `conv_cm` between `coopMatStore` and the epilogue loads of the same subgroup, separated by
  `subgroupMemoryBarrierShared(); subgroupBarrier()` — taken as false positives of GPU-AV's race
  model for cooperative-matrix ops, not changed.
- Paddle Vulkan e2e stress (tiny, 4 workers): 0 crashes in 46 runs; an access violation inside the driver's
  `vkQueueSubmit` was seen 3 times in one cluster (while VS Code was installing an update) and
  once a run silently fell back to the CPU; neither reproduced afterwards. Fallbacks now log one
  line to stderr. `GCDRNET_VK_QUEUE=gfx` (graphics queue instead of async compute) was tried:
  no stability difference, 2x slower, so it stays a debug knob.

## 2026-10-15 — B580 device loss: the staged SG16 conv, not the runtime

Reproduced with a stress loop that counts CPU fallbacks (`.rerun`-style: 15–25 x tiny+small,
4 workers): about 1 run in 7 lost the device (also with 1 worker), the old Paddle engine 0 in 24.
No TDR event in the system log; GPU-assisted validation over 100 images found no out-of-bounds
access, only the known coopmat shared-memory race reports. Disabling the SG16 coopmat path
(`GCDRNET_VK_SG16=0`) removed every loss (0 / 35) at 1.5x the time; a full-workgroup barrier in
the staged epilogue did not help (2 / 21); disabling only the 1x1 coopmat did not either (2 / 23).

Fix: on 8x16x16 (SG16) devices dense convs and const Gemms take the old OCR engine's direct
family instead of the shared-staged `conv_cm` SG16 build — `pw_dot` (1x1 / Gemm, K <= 128),
`gemm_cm8` (direct-load 8x16x16 GEMM, K % 16 == 0), `conv_kdot` (kxk, K <= 1024) and
`im2col` + `gemm_cm8`. Paddle: 0 losses in 50 runs, accuracy unchanged. GcdrNet is 2x slower
on that family (its wide 3x3 convs need the staged tensor-core conv) and was 0 / 36 corpus runs
with the staged build, so its fused pipeline opts back in (`CompileOptions.StagedCoopConv`).
No shape rule separates the two workloads: staged for every batch-1 conv still lost the device
once in 50 Paddle runs; staged only for M >= 65536 was clean but costs GcdrNet 30–100%.
Revisit with a newer Intel driver (tested 32.0.101.8135).

Side findings: GcdrNet stacked its gc/dr arenas by `ExecPlan.ArenaFloats`, ignoring the graph
scratch (now used by im2col) — it uses `VkGraphModel.ArenaBytes` now. Conv/Pool/Resize/Ew + Relu
fusion lost the graph output value when the Relu was the last node.

## 2026-10-15 — Per-shape compile / emission: optimized JIT, not tier-0

GcdrNet's mixed-size corpus on Vulkan was 3–5% slower than the old engine although every graph
ran as fast. `DOTNET_TieredCompilation=0` closed the gap: the compiler, layout planner, graph
emission and const pool run a few dozen times per process, so their tier-0 code (no inlining,
iterator state machines) was most of a new size's cost. They carry
`MethodImplOptions.AggressiveOptimization` now and `VkGraphModel.Emit` fills a list instead of
yielding (corpus 37.3 → 35.6 ms vs 36.3 old). Graphs are built once per (model, shape, options)
key: a racing warm-up and the caller share one build; `VkBackend.Prefetch` builds on
below-normal-priority threads.

## 2026-10-15 — Metal: parity with the Vulkan op set, checked on the macOS runners

The Paddle macOS smoke fell back to the CPU ("ExecOp AvgPool not implemented"): the Metal
backend had been ported from GcdrNet's needs and lacked AveragePool, Softmax, batched MatMul and
HardSwish / Swish. Worse, its conv / gemm epilogues ignored hardswish and swish, so a plan
carrying them (an extension pass, or now the GPU gated-act fusion) would have produced wrong
values silently; the Vulkan generic `gemm` had the same hole (it now runs those two as a trailing
in-place unary). `GpuOpTests` runs whole graphs on every GPU backend present — Metal on the
`macos-26` (M1) runners — so a missing or wrong Metal kernel fails CI instead of falling back.

## 2026-10-16 — Paddle's "slower CPU stages" in Vulkan mode: preprocessing and per-shape compiles

The 2026-10-15 open item resolved into two causes. (1) Paddle's own resize + normalize was slower
in that process than the same arithmetic in `Sdcb.SimdOnnx.Imaging.ImageTensor` (one fused
3-channel write per pixel, ArrayPool scratch instead of per-session workspaces): det preprocessing
2.2 → 1.2 ms, rec 1.8 → 1.0 ms per image, bit-identical output. (2) Every first-seen input shape
compiles a plan and a Vulkan graph on the prefetch threads; that CPU work and its allocations
(~1 MB per graph, GCs pause every thread) overlapped the crop / det post-processing. Compile time
and allocations were halved (no RemoveAt / Insert in passes, no LINQ closures per node,
allocation-free layout helpers, bias folds cached per source arrays) with plans proven identical
(`bench --micro planhash`); with every shape compiled ahead, small runs 0.98x the old engine and
every CPU stage matches it. Rec-width bucketing would remove most compiles but costs accuracy
(rejected earlier), so first-seen shapes still cost ~1.2 ms of background CPU each.

## 2026-10-16 — GPU constants are packed outside the GC heap

Packing a model's weights for the GPU (tap-major, coopmat tiles, fp16) produced a float[] per
const plus a byte[] per upload chunk — 200 MB of large-object garbage for Paddle medium, which
the GC kept committed (+130 MB working set). Core packings now write into a reused native scratch
and the upload bytes live in native memory freed after the copy; extensions keep the
`Func<CValue, float[]>` packing API. Medium peak 1195 → 976 MB (old engine 956).

## 2026-10-17 — SE, attention and FPN merges are engine fusions, not Paddle extensions

The old OCR engine had hand-fused Vulkan kernels for squeeze-excitation (`se_fused`), attention
(`attn`) and the FPN top-down merge (`resize4add`, `catresize`). They are not OCR-specific — every
MobileNetV3 / PP-LCNet / EfficientNet has SE blocks, every transformer has attention, every FPN /
U-Net decoder has upsample + add — so they became structural fusions in `GraphCompiler` with
kernels on every backend instead of SimdPaddleOCR extensions:

- `ExecOp.ChannelGate`: GlobalAvgPool → 1x1 conv (+relu) → 1x1 conv → HardSigmoid / Sigmoid,
  matched through the zero-copy reshapes paddle2onnx puts between the convs (reader counts are per
  buffer, so a read through any view counts). `x + x·s` (RSE-FPN) folds into `x·(s + 1)`. Vulkan:
  `gap_part` + `se_gate` (2 dispatches instead of 5–6), Metal `se_gate`, CPU a scalar FC.
- `ExecOp.Attention`: `MatMul(Softmax([scale·] MatMul(q, kᵀ)), v)`, q / k / v followed back through
  transposes, a packed-qkv single-index slice, squeeze views and scalar muls, read in place through
  strides (`AttentionP`); the consumer's `[0,2,1,3]` transpose dissolves into the output layout. GPU
  plans only (CPU keeps the MatMul / Softmax kernels, which are already cache-friendly there).
  Head size up to 64; online softmax with k / v tiles in shared memory. On the B580 it is a wash
  for SVTR (T = 40, 2 blocks): the win is 20 fewer dispatches and no relayout copies.
- `ResizeNearest` takes an addend like bilinear (`FuseResizeAdd`): one pass per FPN level.
- Swish (`x·sigmoid(x)`) fuses on GPU plans too. `pw_dot` / `conv_kdot` / `gemm_cm8` apply it in the
  epilogue; `conv_cm` does not (an exp branch there cost GcdrNet's staged convs ~0.6%), so those
  convs and the generic kernels run a trailing in-place pass.

Not moved: GcdrNet's `UpHead` (resize → add → 1x1 conv, its full-resolution intermediate never
stored) stays a GcdrNet extension until a second model needs it; its AVX-512 / NEON / WASM kernels
are tuned to that network. Paddle's DB post-processing stays OCR code.

## 2026-10-17 — Multi-input graphs and the first non-consumer model (DocGainNet)

Graph inputs after the first take their shape from `CompileOptions.InputShapes` or the model's static
dims; the arena planner puts every input buffer first, back to back in input order, so the GPU
sessions keep staging one region (no per-input upload path) and `GetInput(i)` is a sub-span of it.
LeakyRelu / Tanh / Clip / DepthToSpace landed as plain ops with their own parameter records rather than
`ActivationKind` values: the CPU conv epilogues take an `ActivationKind` through ~70 signatures and
carry no parameter, so a fused LeakyRelu needs a parameterized activation first — worth doing when a
second model leans on it. The SpaceToDepth recognizer verifies the reshape / transpose chain's element
map (every output axis swept plus 4k pseudo-random points) instead of matching exporter-specific
reshape constants. A customer PR with the same four ops for CPU + Vulkan (sdcb/SimdOnnx#6) was closed
in favour of this superset (Metal, DCR, multi-input).

## 2026-11-18 — Source-embedded via submodule, all types internal

The engine stops shipping as the `Sdcb.SimdOnnx` package. SimdPaddleOCR and SimdGcdrNet take this
repository as a git submodule (`external/SimdOnnx`) and import `src/Sdcb.SimdOnnx/Sdcb.SimdOnnx.Sources.props`,
which compiles the engine into their own assembly; every engine type is `internal`.

Why:

- Both consumers pinned exact versions (`[0.1.0-preview.8]` and `[0.1.0-preview.9]`), so an application
  that used both failed to restore. Loosening the pin would have required a stable public API.
- The public surface that replaced `InternalsVisibleTo` (`CpuSession`, `VkBatch`, `VkBufferPool`,
  `VkImageSession`, `OnnxModelBuilder`, `CompileOptions.Fuse*`, …) is consumer orchestration that still
  moves. Publishing it meant semver for every change, which held back new operators and fusions.

Cost: each consumer package carries its own engine (net10.0 ~1.9 MB, netstandard2.0 ~0.4 MB), and two
consumers in one process initialize the Vulkan device and their thread pools twice. A consumer that does
not bump its submodule stays on an older engine; that is a missed optimization, never a load failure.

Kept here: kernel / conformance / GPU tests, the bench and the device matrix, so a fix or an operator
lands once. The former public-API tests moved into `tests/Sdcb.SimdOnnx.Tests/Api`. Consumer CI keeps a
job that builds against this repository's main (`git submodule update --remote`) so engine changes
that break a consumer show before it bumps.

Revisit when a third party wants to run its own models on the engine: narrow the surface to
`OnnxModel` / `CompiledModel` / `InferenceSession` plus the operator set, ship 1.0, and have consumers
use a version range instead of an exact pin.

## 2026-11-30 — Raw exporter graphs: constant folding, runtime integers as float32, several outputs

SimdPaddleOCR 3.0 ships PaddlePaddle's official ONNX exports as they are (sdcb/SimdPaddleOCR#51): no onnxsim,
no pinned input shapes. What the engine does so they run (sdcb/SimdOnnx#10):

- **Constant folding at compile time** (`ConstFold`): any node whose inputs are all constants is evaluated
  instead of emitted — int64 shape math (Shape → Gather → Mul → Concat → Reshape, Range, ConstantOfShape,
  Expand, Where, Equal / Less, Tile, n-d broadcast) and float math over weights alike. Plans are compiled per
  concrete input shape, so every shape chain of a raw export folds away. Zero-copy views of constants keep the
  same array (packed-weight caches and GPU const pools match by reference); other float results are interned
  per model. The raw PP-LCNet text-line / page orientation exports compile to the same 37-node plans as the
  onnxsim'd ones.
- **Runtime integers and booleans are float32.** There is no int64 / bool activation type: comparisons and
  logic (`EwOp.Equal` … `Xor`) give 1 / 0, `Where` selects on != 0, a float → integer `Cast` truncates
  (`UnaryKind.Trunc`), integer `Div` truncates after the divide, casts between integer types (and to float)
  are views. float32 is exact for integers up to 2^24, which covers every index, count and position of the
  models in scope. `CValue.DType` keeps the ONNX type along the way. fp16 storage is exact only up to 2048, so
  a plan with a runtime integer activation (`ExecPlan.RuntimeIntegers`, bool excluded) gets **fp32 storage on
  Vulkan and Metal**. Revisit when a model needs exact integers above 2^24.
  Integer `Div` is `trunc(a / b)` in fp32: exact on the CPU for |a| < 2^24 (a correctly rounded quotient never
  rounds across an integer there). GPU fp32 division is not correctly rounded (Vulkan allows 2.5 ulp), so there
  it is exact only for |a| below about 2^21; the models in scope divide small counts and positions. A corrected
  shader (q·b > a → q − 1) is the fix if a model ever divides larger integers.
- **int64 constants fold as doubles** (`ConstTensor`), so values above 2^53 lose precision. Converting back to
  int64 saturates (`ConstTensor.ToLong`): INT64_MAX, the usual "to the end" Slice bound, becomes 2^63 on the way,
  and a plain cast of that is platform-dependent (.NET Framework x64 gives `long.MinValue`, an empty slice).
  Folded index ops (Gather, GatherElements, GatherND, ScatterND) clamp out-of-range indices like the runtime
  kernels, so a folded result never differs from the run-time one.
- **Precision-sensitive values** other than integers (GridSample grids: fp16 quantizes a coordinate to
  ~0.12 px) set `CValue.Exact` where they are emitted, constants included (a constant grid is packed in the
  plan's storage type, so it needs fp32 storage just the same); `ExecPlan.ExactStorage` (any exact or integer
  activation) makes Vulkan and Metal compile the whole graph with fp32 storage — one flag per graph, not per
  buffer, because every shader reads one storage type. `CompileOptions.ExactStorage` forces it for models whose
  activations do not survive fp16 at all (PP-OCRv4 seal detection: a neck in the thousands before a thresholded
  map, 0.51 max error in fp16, 9e-5 in fp32). The whole-graph switch costs bandwidth and the fp16-only fast
  paths (UVDoc 712x488 on an RTX 3080 Ti: 6.5 ms fp16, 18.6 ms fp32, PSNR 47 → 125 dB against ONNX Runtime);
  per-buffer precision is the refinement if that ever matters.
- **Metal's fp32 storage is the same MSL compiled twice.** Every Metal kernel is written as half storage with
  fp32 math (like the Vulkan `*_h` shaders), so the fp32 library prepends `#define half float` (and `half2..4`,
  `simdgroup_half8x8`) after `metal_stdlib`, whose include guard keeps the later includes out. Graphs record
  the variant (`MtlGraphModel.F16`), pipelines are cached per variant, and fp16 / fp32 graphs of one model keep
  separate const stores. No second set of sources to keep in sync.
- **Several graph outputs.** Every output is a plan output (`ExecPlan.OutputValues`, `GetOutput(i)` on the
  CPU, Vulkan and Metal sessions). With more than one, their buffers sit back to back in a region of their own
  at the end of the arena, so GPU sessions copy one region; constant outputs and outputs sharing a buffer get
  a copy. A compile-time sink node keeps extra outputs alive through the fusion passes. Single-output plans
  are laid out exactly as before.
- **Rank above 4.** Elementwise ops (and Where / Expand) whose output rank exceeds 4 run on views with merged
  dims when the broadcast pattern allows, so the rank-4 GPU kernels take them (paddle2onnx wraps affine
  blocks in a rank-5 Unsqueeze / Add / Squeeze).
- The layout pass gives a consumer a zero-copy view in exactly the layout it asked for when the producer's
  layout only differs in where size-1 dims sit (Concat addressed its operands by the wrong physical shape).

## 2026-11-30 — Runtime index ops: TopK, Gather / GatherElements / GatherND, ScatterElements / ScatterND, ArgMax, OneHot

PP-DocLayoutV3 (query selection, reading order) and SLANet_plus (the decoder step inside its `Loop`) index tensors
with indices computed at run time. These ops follow the float32 convention above:

- **Every index op runs in the logical layout** (one LayoutPlanner rule: operands relayout to identity) and the ones
  producing indices (TopK, ArgMax / ArgMin) are typed int64, so a GPU plan holding them gets fp32 storage. Index
  operands are always read from fp32 buffers on the GPU: a constant one is packed `ConstKind.F32` even in an fp16
  graph, so constant indices above 2048 stay exact there too.
- **TopK is two exec nodes:** `ExecOp.TopK` writes the indices (best first, ties by the lower index — onnxruntime's
  order), and a GatherElements reads the values. On the GPU one 256-thread workgroup per row does a radix select
  (4 × 8-bit passes over orderable keys), compacts the candidates in index order and bitonic-sorts them in shared
  memory: K ≤ 1024 (DocLayoutV3 uses 300; ~0.05 ms for 300 of 13125 on an RTX 3080 Ti). Larger K is refused.
- **Scatters copy, then write** (two dispatches on the GPU); with duplicate index tuples the CPU keeps the last
  update and the GPU an arbitrary one, as ONNX leaves it undefined. Reductions (add / mul / max / min) are refused.
- **Out-of-range indices are clamped** instead of failing (onnxruntime rejects them): a bad index cannot read or
  write outside the tensor, on any backend.
- `Range` with runtime start / limit / delta is refused: its length would be data-dependent, which a plan compiled
  per input shape cannot hold.
- Metal kernels exist for fp16 (`_h`) and fp32 (`_f`) data storage; `MtlGraphModel.IndexKernel` picks the build
  matching the graph's storage.

## 2026-11-30 — Loop and If

paddle2onnx exports control flow as graph rather than unrolled chains: SLANet_plus keeps its autoregressive table
decoder in one `Loop` whose body is 190 nodes, and the body ends with a tiny `If`. The engine runs both
(sdcb/SimdPaddleOCR#46); SimdPaddleOCR ships raw exports (sdcb/SimdPaddleOCR#51), so the loop has to run as it is.

- **`If` is inlined at load** (`OnnxControlFlow`): branches are side-effect free, so their nodes move into the
  enclosing graph (branch-local names get a unique prefix) and each output becomes `Where(cond, then, else)`. The
  trivial branch (an outer value or a constant) costs one select.
- **`Loop` runs as a body plan plus a committed per-iteration state.** The body is compiled like any other graph into
  a sub-plan (its inputs: device carried values, loop-invariant outer values, host inputs; outputs: condition,
  carried values, scans) once per outer shape. The host drives it on the CPU; on the GPU a batch of
  `LoopP.Batch` iterations is recorded into one command buffer, committed, and the gate state read back, so an early
  stop costs at most one batch of no-op dispatches. A `loopgate` kernel counts executed iterations and turns the
  loop off when the body's condition goes false; `loopcopy` commits the carried values and the iteration's scan row
  only while the loop is alive. Iterations past the end still run the body (its outputs move on) but commit
  nothing, so a loop's final device carried values are read from the committed body inputs, never the body
  outputs; a zero-trip loop returns its initial values.
- **Trip bounds.** The compiler simulates the host side of the condition (counters, the host bound) for at most
  2^20 trips (`LoopP.MaxScheduledTrips`); a constant M without a host condition bounds the loop unsimulated
  (torch exports while loops with M = INT64_MAX). The CPU runs any bound. A GPU stages every trip's host inputs
  before the first submit, so it needs a bound of at most 2^20 and refuses others, and scan outputs need a bound
  small enough to preallocate. Nested loops are refused.
- **An inlined `If` keeps the branch's own shape.** Under a constant condition the select is replaced by the
  chosen branch (any `Where` whose constant condition is uniform and whose chosen operand already has the output
  shape is a view too). Under a run-time condition both branches must have one shape: the select would broadcast
  them into a shape neither branch has, so such a graph is refused at compile time.
- **Host values: counters stay on the host.** paddle2onnx keeps the step counter, the write positions and the trip
  bound as int64 tensors. The compiler folds them over a stand-in (`CValue.Host` + `HostProgram`: the first
  iteration's value in a body, the bound after a loop) so every shape stays static, and the host re-evaluates them
  with the real values — per iteration in a loop body, after the loop for values derived from its outputs. A device
  op that reads one as data gets a host-written buffer (a body input, or an output of the loop node); one that bakes
  it into the plan (a Slice bound, a Reshape spec) gets a run-time check instead, and the shapes a body derives from
  such a slice must stay iteration-invariant.
- **Loop-invariant body nodes move out** and run once before the loop (SLANet's encoder projection).
- **Data-dependent output lengths:** a graph output whose extent a loop decides is planned for its upper bound and
  reported as that buffer's prefix (`ExecPlan.OutputDyn`, `GetOutputShape` returns the run's extent). Only ops that
  compute every index independently along that axis are admitted past such a slice (softmax on another axis,
  elementwise with broadcast operands).
- **Carried values keep their initial shape**; a body output that only differs in size-1 dims (`[]` → `[1]`, the
  scalar flags paddle2onnx produces) is read as a view.

## 2026-12-08 — Shared Vulkan pools: the lock is now enforced, sessions record into their own pools

The third case of the same failure class as 2026-10-14 (tests bypassing shared-device rules). Parallel
test runs sporadically returned all-zero GPU outputs, then `ErrorDeviceLost` for every later Vulkan
test (Radeon 880M ~2 in 15 runs; also an access violation in `vkCmdDispatch` on the RTX 3080 Ti).
`VkKernelTests` allocated, recorded and freed command buffers on the device-wide command pool without
`VkDevice.Sync` while other tests used that pool; the validation layer's thread-safety check reported
`Threading-MultipleThreads-Write` on the `VkCommandPool` (e.g. `vkCmdDispatch` vs
`vkFreeCommandBuffers`). Library paths already held the lock (d095e0b): a 16-thread stress test of
session create / run / dispose and device loops is clean, so production use was not affected.

Fixed in ec6d132 so it cannot recur silently: `NewCommandBuffer`, `FreeCommandBuffer` and
`NewDescriptorSet` on the shared pools throw unless the caller holds `Sync`; every `VkSession` records
into its own command pool (as `VkImageSession` / `VkUnitRunner` already did); `VkKernelTests` use a
private pool; `VkConcurrencyTests` stress the shared device (`SIMDONNX_VK_STRESS_SECONDS` / `_THREADS`).
880M parallel suite 20/20 clean; 3080 Ti clean under the validation layer; no latency change.
