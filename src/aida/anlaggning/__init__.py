"""Anläggningsläget: AIda for infrastructure (gata, VA, park).

A second project type next to the building flow. It counts like mark och
infra's Excel tool (Beräkningsverktyget 1.0): quantity times a value per unit,
for a reference calculation and a climate-improved one, A1-A3, A4 and A5.

- catalog.py: the factor file (data/anlaggning/faktorer.json) and the measures
  (data/anlaggning/atgarder.json), loaded and validated.
- calc.py: all arithmetic. Plain code, no model.
- proposer.py: the model reads a description and proposes rows and measures.
  It never calculates; calc.py does, from the rows it proposed.

The whole mode is behind AIDA_ANLAGGNING (see flag.py), off unless set to 1.
"""
