# Requirements

**User:** an architect or designer in the early design stage of an air-conditioned office in Sri Lanka, 1 to 5 storeys.
**Need:** see quickly which walls, glass, roof and shading save electricity, what they cost, and whether they obey the building code (EEBC 2021).

F1 to F7 are the core and are built first. F8 to F11 are extras, added one at a time once the core is online. "Test" names the end-to-end test that must pass (pass mark Q5); all tests are still to be written.

## 1. What the tool must do

| ID | The user can … | Part of the system | Test |
|---|---|---|---|
| **F1 Describe a building** | | | **T-F1** |
| F1.1 | choose one of 13 sites by name | form, `defaults` | |
| F1.2 | choose *new building* or *retrofit* | form | |
| F1.3 | give floor area per storey, length ÷ width, storeys, storey height and the window share of each side; the allowed range stands beside each field | form, request checks | |
| F1.4 | give the direction side A faces as 0 to 359°, or leave it to the tool (new building only) | form, compass | |
| F1.5 | leave air leakage and side fins blank; the answer says which values were used | form, `suggest` | |
| F1.6 | in a retrofit, describe what is there now: from the lists, as typed values (U, SHGC, VT, absorptance, mass), or "not sure", which means the typical office | form, `suggest` | |
| F1.7 | choose clear glass as *existing* glass (SHGC 0.82, VT 0.89, U 5.80: 3M data sheet, second source and EEBC Table A.4-1) | price files | |
| **F2 Check my own design** | | | **T-F2** |
| F2.1 | pick products, overhangs and direction and see electricity, peak cooling, cost to build and 20-year cost | own-design tab, `assess` | |
| F2.2 | see the likely range (90 %) of electricity and peak cooling | `assess`, fast model | |
| F2.3 | see each main code rule with own value, limit and yes / no, and yes / no for the stricter prescriptive path | `assess` | |
| F2.4 | see the same numbers for the typical (or existing) office and, for energy, the code-minimum office | `assess` | |
| F2.5 | start from a suggested design ("Try changes") | web pages | |
| **F3 Get suggestions** | | | **T-F3** |
| F3.1 | get one recommended design: the lowest 20-year cost | `suggest` | |
| F3.2 | see equal choices: the best design of each other glass within 1 % of that cost | `suggest` | |
| F3.3 | see the trade-off chart (cost to build against electricity) and open any design on it | results tab | |
| F3.4 | see overhangs with the true compass direction of each side | results tab, compass | |
| F3.5 | see that results are out of date after changing the form | web pages | |
| **F4 See why** | see the electricity saving split between wall, paint, roof insulation, roof finish, glass and overhangs; the parts add up to the total. Against the typical (or existing) office only | `why` | **T-F4** |
| **F5 Lock a choice** | fix any product, any overhang, or the direction of a new building, and every suggestion respects it | form, `suggest` | **T-F5** |
| **F6 Prices and settings** | | | **T-F6** |
| F6.1 | see every price and money setting with its source and date | settings tab, `defaults` | |
| F6.2 | change them for the own session only, and return to the original values | settings tab | |
| F6.3 | see product properties and code limits, read-only | settings tab | |
| **F7 Clear messages** | | | **T-F7** |
| F7.1 | read that savings are estimates, and the notes about the site and assumed values | results tabs | |
| F7.2 | when nothing obeys the code: read which rule fails and apply a way out with one click | `suggest`, results tab | |
| F7.3 | read a plain message beside a wrong field | request checks, form | |
| F7.4 | keep the inputs when the server is busy or fails, and try again | web pages | |
| **F8 Project file** (extra) | save all inputs to a file and open it again later; no account | web pages | **T-F8** |
| **F9 Compare** (extra) | put two or three designs side by side | web pages | **T-F9** |
| **F10 PDF report** (extra) | download the building, the design, the reasons, the code check and the limits as a PDF | PDF report | **T-F10** |
| **F11 Another site** (extra) | upload a weather file (EPW), choose its EEBC zone and read the warnings | site upload | **T-F11** |

**Not included:** logins, chatbot, 3D view, BIM upload, live EnergyPlus runs, other building types. Two research options of `suggest` are also not shown, because no function asks for them: letting the search change the window sizes, and searching on the prescriptive path.

## 2. How well it must do it

Ordered by the nine product-quality characteristics of ISO/IEC 25010:2023. The marks are those fixed in the plan (§6).

| Quality | In plain words | Target | Pass mark |
|---|---|---|---|
| Functional suitability | right answers | Website answer = direct Python call in the same container: 10 study cases and 200 random own designs | Q1 |
| | nothing missing | Every delivered function has a passing end-to-end test | Q5 |
| Performance efficiency | fast | Own design: 95 % under 0.3 s. Suggestion: 95 % under 5 s (Mac) | Q2 |
| | several users | 5 suggestions at once: no failure, 95 % under 15 s | Q3 |
| Interaction capability | easy to use | No review problem rated 3 or 4 left open | R2 |
| | usable by everyone | No serious or critical problem in the automatic accessibility check | Q6 |
| Reliability | does not break | Every invalid request gets a clear message, never a crash | Q4 |
| Security | safe | No known critical vulnerability with an available fix; the container does not run as root | Q7 |
| Flexibility | runs anywhere | Builds and starts from a clean copy of the repository on Google Cloud | Q8 |
| Compatibility | works with others | Current Chrome, Edge, Safari and Firefox on a laptop screen (1,280 px or wider); API described with OpenAPI | checked by hand |
| Maintainability | easy to change | `simulation` ← `surrogate` ← `optimiser` ← `web`, checked on every change | automatic test |
| Safety | does not mislead | Estimates, ranges and "not an official approval" are always visible | T-F2, T-F7 |

## 3. Limits that come from the research

- Offices inside the ranges of the training data only. A value outside is refused, not guessed.
- Cost to build counts only what differs between designs: windows, walls, paint, roof insulation, roof finish and overhangs. It is not the cost of the whole building, and the screen says so.
- The fast model flatters savings by about 0.5 to 2 percentage points (checked in EnergyPlus, Phase 4). The screen says "about".

## 4. Traceability for the thesis

Requirement → part → test is in §1 and §2. The result column is added in step 5.4. F2, F3 and F4 carry RQ3: they are where simulation, fast model and optimisation meet on one screen.
