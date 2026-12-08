### Observation: Inkling Judge Reasoning Variability

**Experiment:** `python-coding-gauntlet`, judged by `unsloth/Inkling-2-Mini-GGUF` through Unsloth Studio.

**Configuration:**
- Thinking disabled (`enable_thinking: false`)
- Maximum completion tokens: 2,500
- JSON response format
- Temperature: 0.0

**Observation:**

The first recorded 2,500-token run showed unusually high reasoning-token consumption for `complexity-analysis`:

| Metric | Initial run | Subsequent runs |
|---|---:|---:|
| Reasoning tokens | 2,350 | 829 |
| Completion tokens | 2,500 | 1,145–1,216 |
| Final response characters | 486 | 1,247–1,382 |
| Finish reason | `length` | `stop` |

The initial evaluation exhausted its completion-token budget and produced a comparatively short response. In three subsequent runs, the same task consistently used 829 reasoning tokens and completed normally.

**Interpretation:**

This is an observed instance of variability in judge inference behavior. The cause has not been established. Task execution order remained unchanged across the runs, so task ordering does not explain the difference based on the available evidence.

Potential contributing factors, such as inference variability or server state, remain unverified.

**Conclusion:**

Record this as an anomaly for future reference. No configuration changes or corrective action are currently warranted. Continue monitoring judge consistency during larger evaluation runs.