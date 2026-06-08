"""
Thin shim – re-exports the loaders from utils.preprocessing so notebooks
can do either:
    from utils.preprocessing import load_real_data, generate_synthetic_cgm
    from data.data_loader    import load_real_data, generate_synthetic_cgm
"""

from utils.preprocessing import load_real_data, generate_synthetic_cgm  # noqa: F401

__all__ = ["load_real_data", "generate_synthetic_cgm"]
