"""SOLGUARD Drone Operations: drone catalogue, mission planner, mission checks and mission files.

Who does the job: geometry and written rules (photogrammetry formulas, WebODM/ODM overlap guidance, the
manufacturers' published limits, Open-Meteo weather). No machine learning and no LLM decides anything here; the
operator reviews and approves every mission. Nothing in this package talks to a drone: missions leave as files.
"""
