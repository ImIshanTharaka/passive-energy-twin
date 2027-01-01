# ADR-4: "Why" is an exact split of the saving (Shapley values)

**Status:** accepted, 31 December 2026 (5-D3)

**Situation.** An architect wants to know which change saves how much. Changing one item at a time gives parts that do not add up, because changes affect each other: deep shading makes good glass less useful.

**Decision.** Split the electricity saving over six groups: wall, wall paint, roof insulation, roof finish, glass and shading. The starting point is the typical office, or the existing office in a retrofit, with the same shape, windows and direction. Every mix of old and new groups is predicted (2⁶ = 64). The part of one group is its average effect over all orders in which the changes could be made.

**Example.** Colombo, new building: glass −6.0, roof finish −4.6, roof insulation −3.3, shading −2.2, paint −0.6, wall 0.0; total −16.7 kWh/m² a year, equal to the predicted difference between the two offices.

**Rejected**
- *SHAP on the 23 model inputs.* Estimates the same kind of split, but compares with an average of the training designs and speaks of inputs such as "VT/SHGC ratio". It stays in the thesis to explain the model itself.
- *One change at a time.* Parts do not add up.
- *A text written by a language model.* Could state wrong numbers.

**Consequences**
- (+) Parts always add up to the total. 64 predictions took 19 ms in the trial. No extra library.
- (−) The split explains the fast model, not a measurement. Parts below about 1 kWh/m² are within the model's error, and the screen must not rank such small parts strongly.
- (−) Shading is one part, not one part per side.
