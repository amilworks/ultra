"""How the chat worker does one run.

``job`` has ``run_job``, the whole of it from top to bottom. Its parts, in their order:

- ``setup`` makes the folders, loads what the user refers to, and builds the agent.
- ``turn`` lets the agent work until it stops, and sends an event for all that it does.
- ``recovery`` decides after each turn whether the run takes another one, fails or finishes.
- ``finish`` puts the answer together, and sends the last event.

The other modules serve one of these. What each event says is in ``events``; the names of all
events are in ``ultra_deepagents.run_contract``.
"""
