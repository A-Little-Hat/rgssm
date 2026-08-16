# RGSSM implementation plan

This plan turns the RGSSM proposal into a sequence of buildable phases. Each phase names what gets built, what it depends on, what tools carry it, and how to tell it succeeded before moving to the next one. "Stage" below always refers to the seven architecture stages from the proposal (parsing, graph construction, multi-traversal generation, reentrancy bias, bidirectional scan, pooling, readout). "Phase" refers to the implementation steps in this plan, which do not map one to one onto the architecture stages, since some phases build infrastructure and some phases build a specific stage.

## Prerequisites, checked before Phase 0 starts

Two access requirements gate everything else and are worth resolving as early as possible, since they are the most likely source of delay.

AMR 2.0 and AMR 3.0 are distributed through the Linguistic Data Consortium under catalog numbers LDC2017T10 and LDC2020T02, which require an LDC membership or per-corpus license. Application and approval time varies by institution and is outside the project's own control, so this should be started before any other phase, not after.

A CUDA-capable GPU is required for `mamba-ssm`'s compiled `selective_scan_cuda` extension, which is what makes the Mamba scan fast in practice. A pure-Python fallback exists and is slower but still correct, which matters later for Phase 5.

## Phase 0: environment and tooling

**Objective.** A working development environment with every dependency installed and sanity-checked, before any RGSSM-specific code is written.

**Tasks.**
- Set up Python 3.10 or later with PyTorch and CUDA matching the target GPU.
- Install `mamba-ssm` and its `causal-conv1d` companion package (`pip install causal-conv1d --no-build-isolation` then `pip install mamba-ssm --no-build-isolation`), the official Mamba implementation.
- Install `penman` (`pip install Penman`), the standard Python library for reading and writing PENMAN-notation AMR graphs, used for graph construction and traversal in Phase 2.
- Install `smatch` (`pip install smatch`) for AMR parsing evaluation, or `smatchpp` if the more standardized alignment solver is preferred.
- Clone the reference repositories this plan builds on: `goodbai-nlp/AMRBART` for the parsing backbone, `bowang-lab/Graph-Mamba` for a working bidirectional-graph-scan reference, and `state-spaces/mamba` for the underlying Mamba block itself.

**Deliverable.** A confirmed working environment: AMRBART's released inference code parses a sample sentence into a valid AMR graph, and a minimal `mamba-ssm` block runs forward and backward on dummy tensor input.

**Exit criteria.** Both sanity checks above pass without error.

**Estimated duration.** One to two weeks, largely gated by LDC license processing rather than technical setup.

**Risk.** LDC approval can take longer than expected. Mitigation: begin the license request immediately, and use a small openly available AMR sample, such as a public annotated excerpt, to start Phase 2's pipeline work before the full corpus arrives.

## Phase 1: baseline reproduction

**Objective.** Confirm that every system RGSSM will later be compared against actually works in this environment, before changing anything.

**Tasks.**
- Reproduce AMRBART's published Smatch score on the AMR 3.0 test set using its released checkpoint or training script.
- Get Graph-Mamba's released code running on at least one Long Range Graph Benchmark dataset, confirming its bidirectional-scan-over-a-graph mechanism reproduces published numbers in this environment.
- Stand up a plain graph neural network baseline (a GCN or GAT encoder is sufficient) for later accuracy and efficiency comparison.
- Stand up a graph Transformer baseline following Cai and Lam's design, since this is the comparison point Phase 7's efficiency study needs later.

**Deliverable.** Four working, numerically verified baselines: AMRBART, Graph-Mamba, a plain GNN, and a graph Transformer.

**Exit criteria.** Reproduced numbers fall within a small, pre-agreed tolerance of the published figures (for example, within one Smatch point for AMRBART).

**Estimated duration.** Two to three weeks.

**Risk.** Released research code often does not run cleanly against current library versions. Mitigation: budget time for dependency pinning, and check each repository's issue tracker for known fixes before debugging from scratch.

## Phase 2: graph construction and multi-traversal generation

This phase implements architecture Stage 2 and Stage 3.

**Objective.** A data pipeline that takes a parsed AMR graph and produces both traversal orders, plus the reentrancy statistics the rest of the plan depends on.

**Tasks.**
- Parse a working subset of the corpus (a few hundred to a thousand sentences is enough to start) with AMRBART, then load the output into an explicit graph object using `penman`, identifying every reentrant node directly from the triple set: any node that is the target of more than one edge.
- Extract Order A as the existing PENMAN depth-first traversal, already available from the parser's own output.
- Implement Order B: a second depth-first traversal that, at every reentrant node, deliberately enters through a parent edge different from the one Order A used.
- Compute and record reentrancy statistics across the full corpus: what fraction of nodes have exactly one parent, exactly two, and three or more. This number was left as an open question in the proposal and should be produced early, since it determines whether two orderings are actually enough for most graphs or whether a third is needed more often than assumed.

**Deliverable.** A reusable module that, given a sentence, returns the graph object, Order A, Order B, and per-graph reentrancy counts.

**Exit criteria.** Reentrancy statistics computed and reported for the working subset; Order A and Order B spot-checked by hand on a sample of graphs to confirm they actually differ where a reentrant node exists.

**Estimated duration.** Two to three weeks.

**Risk.** If three-or-more-parent reentrancy turns out to be common rather than rare, the two-order default from the proposal needs revisiting before later phases build on it. Mitigation: this is exactly why the statistic is measured here, before Phase 3 starts, rather than discovered later.

## Phase 3: minimum viable backbone (architecture Stage A)

**Objective.** The simplest version of RGSSM: AMRBART's Transformer encoder-decoder replaced by a single bidirectional Mamba block, Order A only, no second ordering and no bias term. This isolates the backbone-swap question on its own.

**Tasks.**
- Keep AMRBART's tokenizer and graph-aware pretrained embeddings unchanged, and replace only the Transformer stack with a bidirectional Mamba block from `mamba-ssm`.
- Decide the training objective for this phase: continuing AMRBART's own denoising pretraining on held-out data is the lower-risk option, since it reuses an existing, well-understood objective rather than introducing a new one at the same time as the architecture change.
- Train at a small model scale first to catch integration issues (embedding dimension mismatches, initialization problems) before committing to full scale.
- Compare against the unmodified AMRBART baseline from Phase 1 on identical data.

**Deliverable.** A trainable Stage A model and a first accuracy comparison against the unmodified baseline.

**Exit criteria.** Training converges without divergence, and a comparison number exists, whether or not it yet favors the new backbone.

**Estimated duration.** Three to four weeks.

**Risk.** Swapping the encoder inside an already-pretrained model is the step most likely to hit integration friction. Mitigation: validate at small scale before scaling up, and keep every other variable (data, tokenizer, objective) fixed so any problem can be traced to the backbone change specifically.

## Phase 4: multi-traversal ensemble and pooling (architecture Stage B)

**Objective.** Add the second ordering and the cross-traversal pooling step to the working Stage A model.

**Tasks.**
- Route Order A and Order B, both already produced by Phase 2's pipeline, through two separate bidirectional Mamba branches.
- Implement the learned attention pool that combines each node's two representations into one.
- Train and compare against Stage A on the same data and objective.

**Deliverable.** A trained Stage B model and a second comparison point.

**Exit criteria.** Stage B trains stably, and its result against Stage A is recorded, whether the ensemble helps, hurts, or makes no measurable difference.

**Estimated duration.** Two to three weeks.

**Risk.** Two scan branches roughly double the compute cost of one. Mitigation: record this cost increase directly here rather than waiting for Phase 7, since it is a first, cheap data point for the later efficiency study.

## Phase 5: sparse reentrancy bias (architecture Stage C)

**Objective.** Add the reentrancy-aware bias term to Stage B, and confirm directly, through measurement rather than assumption, that it does not reintroduce quadratic cost.

**Tasks.**
- Using the reentrancy metadata from Phase 2, build the alternate-path feature for each reentrant node: the relation labels along the non-primary parent edge and its hop count from the root.
- Implement the small learned projection that turns that feature into a bias vector.
- Inject the bias into Mamba's input-dependent step-size and gating computation at reentrant-node scan steps. Standard `mamba-ssm` does not expose a hook for this, so this requires modifying or wrapping the block's forward pass directly rather than using the library as an unmodified black box.
- Profile wall-clock time and memory as a function of graph size and reentrancy count, to confirm empirically that added cost scales with the number of reentrant nodes and not with the square of the total node count.
- Train and compare against Stage B.

**Deliverable.** A trained Stage C model, a profiling report demonstrating the cost scaling, and a third comparison point.

**Exit criteria.** Profiling shows sub-quadratic scaling in practice, not just in the cost argument the proposal makes on paper; accuracy comparison against Stage B recorded.

**Estimated duration.** Three to four weeks, the most engineering-intensive phase in the plan.

**Risk.** Modifying a compiled CUDA kernel's forward pass is harder than calling a library function. Mitigation: budget the extra time up front, and keep a pure-PyTorch, non-CUDA-kernel fallback implementation of the scan available for this phase specifically, accepting slower wall-clock speed during correctness testing and optimizing only once the mechanism is verified correct.

## Phase 6: benchmark construction

**Objective.** Build the bucketed, AMR-specific long-range evaluation set the proposal calls for.

**Tasks.**
- From the parsed and annotated corpus, bucket graphs by maximum dependency length and separately by reentrancy count, using the statistics Phase 2 already produced.
- Settle on the downstream task the benchmark actually measures. This is a real open decision, not yet fixed by the proposal itself: AMR-to-text generation quality is the lower-risk choice, since it reuses an existing, well-understood metric (BLEU alongside Smatch on the graph side); a synthetic long-range probing task built specifically for this benchmark, in the spirit of the Long Range Graph Benchmark's own tasks, is the more ambitious option.
- Construct the final bucketed splits and document them so they are reusable in Phase 8 without redoing this work.

**Deliverable.** A documented, bucketed AMR long-range benchmark with a fixed task definition.

**Exit criteria.** Splits finalized and the task decision recorded with its reasoning, so later phases do not have to revisit it.

**Estimated duration.** Two to three weeks. Can run in parallel with Phases 3 through 5, since it depends only on Phase 2's output, not on the architecture itself.

**Risk.** Picking the wrong downstream task wastes the phases that depend on it. Mitigation: pilot the chosen task on the Stage A model from Phase 3 before finalizing the benchmark, to confirm it actually produces a usable signal.

## Phase 7: efficiency study

**Objective.** Measure, rather than argue, whether RGSSM's linear-cost claim holds up against the graph Transformer and plain GNN baselines from Phase 1.

**Tasks.**
- Instrument the Stage C model and both baselines with consistent wall-clock and memory profiling.
- Run all three at ordinary single-sentence AMR graph sizes.
- Construct concatenated multi-sentence graphs, following the proposal's interim proxy for document-level scale, and rerun all three at that larger size.
- Report scaling curves across both scales for all three systems side by side.

**Deliverable.** An efficiency comparison report with scaling curves.

**Exit criteria.** Clear, directly comparable curves exist for all three systems at both scales.

**Estimated duration.** One to two weeks.

**Risk.** None specific beyond what Phases 1 and 5 already carry, since this phase reuses their outputs rather than building anything new.

## Phase 8: full evaluation and analysis

**Objective.** Run every ablation stage against the full benchmark and report what actually happened.

**Tasks.**
- Evaluate Stage A, Stage B, and Stage C across every bucket of the Phase 6 benchmark.
- Check specifically whether Stage C's contribution, if any, concentrates in the high-reentrancy buckets, which is what the design predicts. A design built for reentrancy that shows no effect in the zero-reentrancy bucket is an expected, not a negative, result.
- Compile the bucketed results tables and write up the findings, including cases where a stage did not help, since that is as informative as a case where it did.

**Deliverable.** A complete results report, ready for a thesis chapter or paper submission.

**Exit criteria.** Full bucketed comparison exists across all three stages, reported honestly regardless of outcome.

**Estimated duration.** Two to three weeks.

## Timeline and dependencies

Phase 0 gates everything. Phase 1 and Phase 2 can run largely in parallel once Phase 0 is done, since they touch different code paths. Phases 3, 4, and 5 are strictly sequential, each ablation stage building on the last. Phase 6 depends only on Phase 2 and can proceed alongside Phases 3 through 5. Phase 7 needs both Phase 5 and Phase 1 complete. Phase 8 needs both Phase 6 and Phase 7 complete. The diagram accompanying this plan lays out an illustrative schedule against these dependencies; the specific calendar dates are a placeholder and should be shifted to match an actual start date.

Taken together, the phases run to roughly eighteen to twenty-two weeks of sequential critical path, a timeline consistent with a single implementation-and-evaluation phase of a longer research project rather than a short course project.
