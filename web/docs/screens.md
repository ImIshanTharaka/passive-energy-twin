# Screens

**Layout (chosen by Ishan, 1 January 2027): one workspace.** The building form always stays on the left. The right side has three tabs. The other option, one page per step, was rejected: early design means trying many options, and steps make each new try slower.

The sketches are grey on purpose: they show what goes where, not the final look. The numbers are real answers of the Phase 4 code, used as examples only; they are not thesis results. **Dashed boxes are extras** (F8 to F11), added after the core is online.

## 1. Suggestions
![Suggestions](sketches/1_suggestions.png)
- The recommended design and its equal choices stand side by side, so that no single winner is overstated.
- "Try changes" copies a design into the second tab.
- Clicking a dot of the chart shows that design in the cards and the detail table.

## 2. My own design
![My own design](sketches/2_my_own_design.png)
- The answer updates by itself a moment after each change; no button.
- "Likely range" is the 90 % range. For electricity at a known station and COP 3 it is ± 0.99 kWh/m² (`optimiser/outputs/ranges/range_report.md`).
- In "Why it saves electricity" the screen says **Overhangs**, not "Shading" as in the sketch (Ishan, 1 January 2027). The split is against the typical office only; the code-minimum office is a comparison beside it.

## 3. Prices and settings
![Prices and settings](sketches/3_prices_and_settings.png)
- Every value shows where it comes from and its date. ↗ opens the source.

## 4. Retrofit
![Retrofit](sketches/4_retrofit.png)
- The form gains one block: "What is there now?". "Not sure" uses the typical office, and a note says so.
- The comparison is with the user's existing office.

## 5. Messages
![Messages](sketches/5_messages.png)
- The bar while searching shows that work is going on, not a measured percentage.
- Each way out is a button that changes the form and asks again.

## Rules for all screens
- Plain words first, the technical term in brackets: "heat through walls and windows (ETTV)".
- Colour is never the only sign: ✓ and words stand beside it.
- Everything works with the keyboard; every field has a label.
- Made for a laptop screen of 1,280 px or wider. Narrower screens stack the form above the tabs.
