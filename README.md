# Environment for the course book's Run button

This repository is generated. It holds what the Jupyter kernel needs to run the code cells of the course book
"Civil Engineering Applications of Agentic AI" (CIV E 789 B3, University of Alberta, Winter 2027) when a reader
presses the power button on a page of the book: the course toolkit (`cekit`), each chapter folder's helper
modules, data, and saved model replies, and the list of packages. It holds no chapter text and no solutions.

Binder builds a kernel from this repository. Do not edit it by hand: it is rebuilt from the course repository
with `python tools/build_binder_env.py`.

No API key is stored here. A reader who chooses live mode in a page's settings cell types the key into a hidden
prompt; it stays in that reader's temporary Binder kernel only.
