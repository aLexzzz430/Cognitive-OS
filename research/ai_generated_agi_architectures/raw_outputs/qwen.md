1. Memory: A distributed log stores all actions, including tool replies and permissions. Each worker has a local copy, but consensus is required for state changes. Memory is immutable and versioned to track history.

2. Reasoning and Planning: Workers use a symbolic planner to generate action sequences. Plans are validated against a shared world model. If a plan fails, it is revised using a fallback strategy.

3. Learning: Workers learn from past execution outcomes using reinforcement learning. Rewards are derived from successful reservations and minimal conflicts. Learning is restricted to internal feedback only.

4. Tools and Execution: Tools are stateless and operate on a shared memory. Execution is atomic, with explicit commit and rollback. Tool replies are stored in memory, not external systems.

5. World Representation: A logical world model tracks all entities and their states. It is updated through a consensus protocol. Conflicts are resolved by timestamp or priority.

6. Safety and Governance: Access to tools and state is controlled by a permissions layer. Workers must authenticate before executing. All actions are logged and auditable.

7. Evaluation: A falsification test checks if a worker can detect a stale replica. Metrics include conflict resolution rate and false positive rate. A 95% success rate is required for approval.

8. Persistent Runtime: The system runs continuously with a checkpointing mechanism. Checkpoints are stored in a distributed ledger. Restarting from a checkpoint ensures consistency.

9. Worker Coordination: Workers use a consensus protocol to agree on the current state. A coordinator manages the process, but can fail gracefully. Workers must re-establish consensus after a crash.

10. Feasibility and Cost: The system uses lightweight consensus and symbolic reasoning. It requires minimal computational resources. Deployment is feasible in a controlled environment.

11. Original Insight and Failure Mode: The insight is that internal consistency and memory can replace external reality. Failure occurs when stale replicas persist, leading to incorrect decisions. Trade-off: higher accuracy vs. increased coordination overhead.