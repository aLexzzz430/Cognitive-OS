# Reading the eight proposals

## How to audit the coding

The [matrix](comparison.csv) paraphrases visible suggestions. Feasibility and originality include reviewer interpretation. Originality means worth isolating within this set. No literature priority is implied. Count a rule only when the response specifies it. An omission describes this sample alone.

| Question | Evidence | Consequence for a prototype |
| --- | --- | --- |
| Can a tool edit environmental facts? | [SmolLM §4](raw_outputs/SmolLM.txt) allows changing obstacles and traffic. [OLMo §4](raw_outputs/OLMo.txt) explicitly allows changing closure status. [Mistral §4](raw_outputs/Mistral.txt) forbids changing a closed segment. | Restrict perturbations to a separate fixture writer. Score on the original event stream. |
| What does recovery mean? | [Qwen §5](raw_outputs/Qwen.txt) undoes a state update. [Phi §5](raw_outputs/Microsoft-Phi.txt) restores a policy. [Granite §5](raw_outputs/IBM-Granite.txt) gradually discounts old evidence. Mistral resets weights to a default. | Restoring a policy is reversible. Decay and resets cannot reconstruct the prior estimate. Reverting observations could reopen a road. |
| Which responsibilities can run in parallel? | SmolLM splits by function, Phi by delivery subset, Mistral by time horizon. Qwen chooses a single planner for consistency. | Partitioning parcels can double-book a shared vehicle. Parallel proposers still need one reservation authority. |
| What counts as failure? | Granite measures rescheduling time against a closure-blind shortest route. Phi counts on-time deliveries against a static plan. Mistral names greedy nearest neighbor. | A planner that instantly returns the blocked route can win on latency. Measure feasibility before speed and compare with a closure-aware baseline. |

## Three details that change the experiment

- **Graph semantics.** OLMo marks a node closed. Phi treats intersections as nodes and roads as edges. Closing an intersection may delete legal turns that a directed link closure preserves. Test a one-way closure while keeping the reverse link open.
- **Hard constraints versus scores.** Mistral gives closed links a weight of 0.5 and open ones 1.0. If these are costs, minimization could favor a closed link. The answer also specifies a hard ban. Filter infeasible edges first. Its 10% revision threshold and 15% edit limit leave a 12% detour in an ambiguous state. Its 12h and 24h retention windows also need reconciliation.
- **The denominator.** [H2O-Danube](raw_outputs/H2O-Danube.txt) counts completed deliveries. [TinyLlama](raw_outputs/TinyLlama.txt) suggests the next available day based on drivers. Carrying unfinished parcels into tomorrow can look successful if the scoring horizon floats. Freeze the original manifest and deadlines before running a scenario.

## Limits of inference

TinyLlama and H2O-Danube repeat sections until cutoff. OLMo ends during rollback and Qwen during its conclusion. The [ledger](sources.md) distinguishes these from natural stops. In particular, the lack of an OLMo benchmark cannot establish what it would propose with more tokens.

The prompt asked for memory, safety and learning, so recurring headings provide little evidence of independent convergence. The more informative differences concern specific permissions and measurable failure rules. The [synthesis](synthesis.md) turns those disagreements into a falsifiable design.
