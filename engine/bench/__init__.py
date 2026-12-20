"""SOLGUARD-Bench: one task format, three data groups, margins of error and a report card for every evaluation.

  stats.py   margins of error: exact intervals for rates, the upper bound when no failure was seen, bootstrap
  tasks.py   the task format (a folder per task), the three data groups (dev / test / field), the runner
  card.py    the report card: today's approval numbers with how many cases stand behind each and their margin of error
Run: .venv/bin/python -m bench card | run [--split dev] | check
"""
VERSION = '2.0.0'  # x: tasks added (re-run all), y: a checking program fixed (re-score), z: description only
