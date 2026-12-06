"""What runs inside an add-on engine's own Python: the engine scripts and their helpers.

Kept apart from the recipes on purpose. Python puts a script's folder first on its
import path, so a recipe module here named after the engine (``chatterbox.py``)
would be imported in place of the engine's installed package of the same name.
"""
