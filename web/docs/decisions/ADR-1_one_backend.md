# ADR-1: One backend with clear modules, no microservices

**Status:** accepted, 31 December 2026 (5-D1)

**Situation.** The research proposal described microservices: simulation, model, optimiser and web page as separate programs that call each other over the network. Now the facts are known: one prediction takes milliseconds, one search a few seconds, EnergyPlus runs offline, and one person builds and maintains the tool.

**Decision.** One backend in one Docker container. Inside it the modules stay separate (`simulation` ← `surrogate` ← `optimiser` ← `web`), and an automatic test checks the direction of every import.

**Rejected**
- *Microservices.* Their gain is that parts can be scaled, released and owned separately. None of that is needed here. They would add network calls inside a search that asks the model about 200 times, several containers to run, and more ways to fail.
- *One program without module rules.* Fast to write, but results could then change by accident when the web code changes.

**Consequences**
- (+) One thing to build, test, start and repeat. The website and the research scripts run the same code, so their answers can be compared exactly.
- (−) Parts cannot be scaled separately; the whole container is copied instead.
- (−) The thesis must explain the change from the proposal.
- If a part must be split off later, the module borders are where to cut.
