# web/docs: design of CoolByDesign, the web tool (step 5.1)

Written before any web code. Plan: `claude/Phase5_Execution_Plan.md`. Written 1 January 2027 for the code at commit `e265f5b`.

| File | What it answers |
|---|---|
| [requirements.md](requirements.md) | What must the tool do, how well, and which test proves it? |
| [architecture.md](architecture.md) | Which parts does it have and how do they talk? 3 C4 maps, 1 sequence diagram, the API |
| [decisions/](decisions/) | Why was each big choice made, and what was rejected? 5 records |
| [screens.md](screens.md) | What does the user see? 5 grey sketches |

Redraw the pictures after a change:

```bash
cd web/docs/diagrams
for f in 1_context 2_containers 3_components; do dot -Tsvg $f.dot -o $f.svg; dot -Tpng -Gdpi=170 $f.dot -o $f.png; done   # Graphviz
mmdc -c mermaid.json -b white -s 2 -i 4_suggest_sequence.mmd -o 4_suggest_sequence.png                                  # Mermaid (also .svg)
cd ../sketches && python3 draw.py                                                                                         # Google Chrome
```

If the code and these pages disagree later, correct the page in the same commit.
