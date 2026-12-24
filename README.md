# Environment for the course book's Run button

This repository is generated. It holds what the Jupyter kernel needs to run the code cells of the course book
"Civil Engineering Applications of Agentic AI" (CIV E 789 B3, University of Alberta, Winter 2027) when a reader
presses the power button on a page of the book: the course toolkit (`cekit`), each chapter folder's helper
modules, data, and saved model replies, and the list of packages. It holds no chapter text and no solutions.

Binder builds a kernel from this repository. Do not edit it by hand: it is rebuilt from the course repository
with `python tools/build_binder_env.py`.

No API key is stored here. The settings cell of each page asks for a key in a hidden box: a reader who presses
Enter gets the replies saved with the book; a reader who types a key keeps it in that temporary Binder kernel only.

Prepared by Mohammad Talebi-Kalaleh, Ph.D. (talebika@ualberta.ca), ATS Assistant Lecturer and Postdoctoral
Research Fellow, Department of Civil and Environmental Engineering, University of Alberta. Developed as part of
the course CIV E 789 B3, Civil Engineering Applications of Agentic AI; it belongs to the University of Alberta.
© 2026 University of Alberta.
