"""Minimal stand-in for torch_geometric, used ONLY when the real package is missing.
The project's modeling_longformer imports it for a graph branch that is commented out in forward();
v2 never runs that branch (it replaces the project LED by Hugging Face LED). Any real use raises."""
__version__ = "stub"
STUB = True
