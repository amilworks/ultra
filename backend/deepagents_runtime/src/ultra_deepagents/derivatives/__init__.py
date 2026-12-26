"""What every job that derives something from an uploaded file has in common.

Pyramids, scenes and videos fail in the same three ways (:mod:`.errors`), publish files that
other processes read at any time (:mod:`.files`), and take the same locks as the control
plane (:mod:`.locks`).
"""
