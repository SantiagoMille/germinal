"""Optional zero-hard-dependency bridge to ``ariax-formers`` for AF2-Multimer."""

from __future__ import annotations

import importlib.util
import os
import sys
import warnings
from typing import Any, Dict, Tuple

_TRUE, _FALSE, _BACKENDS = {"1", "true", "yes", "on"}, {"0", "false", "no", "off"}, {"auto", "cuda", "tpu", "metal"}
_STATE: Dict[str, Any] = {"active": False, "requested_backend": "auto", "reason": "uninitialized"}


def _env_disabled() -> bool:
    return os.environ.get("AFM_DISABLE", "").strip().lower() in _TRUE


def _parse_opts(cfg: Any) -> Tuple[str, str]:
    raw_mode = "auto" if cfg is None else cfg.get("afm_af2", "auto")
    if raw_mode is None: mode = "auto"
    elif isinstance(raw_mode, bool): mode = "on" if raw_mode else "off"
    elif isinstance(raw_mode, str) and (m := raw_mode.strip().lower()) in ({"auto"} | _TRUE | _FALSE):
        mode = "auto" if m == "auto" else ("on" if m in _TRUE else "off")
    else: raise ValueError(f"Invalid afm_af2 value {raw_mode!r}; expected 'auto', true, or false.")
    raw_b = "auto" if cfg is None else cfg.get("afm_backend", "auto")
    if raw_b is None: backend = "auto"
    elif isinstance(raw_b, str) and (b := raw_b.strip().lower()) in _BACKENDS: backend = b
    else: raise ValueError(f"Invalid afm_backend value {raw_b!r}; expected one of {sorted(_BACKENDS)}.")
    return mode, backend


def _fail_or_warn(mode: str, msg: str, exc: Exception | None = None) -> None:
    if mode == "on":
        raise RuntimeError(msg) from exc
    warnings.warn(f"{msg}; falling back to stock JAX/XLA.", RuntimeWarning)


def _iter_afm_finders():
    return [f for f in sys.meta_path if getattr(f, "__class__", None).__name__ == "_AriaxAutoPatchFinder"]


def _unpatch_colabdesign_if_loaded() -> None:
    plugins_mod = sys.modules.get("ariax_formers.plugins")
    get_plugin = getattr(plugins_mod, "get_plugin", None) if plugins_mod is not None else None
    if not callable(get_plugin):
        return
    try:
        plugin = get_plugin("colabdesign")
        if getattr(plugin, "active", False):
            plugin.unpatch()
    except Exception:
        pass


def _prepare_env(mode: str, backend: str) -> bool:
    if importlib.util.find_spec("ariax_formers") is None:
        if mode == "on":
            raise RuntimeError("afm_af2=true requires ariax-formers (install it, or set afm_af2=false / AFM_DISABLE=1).")
        return False
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    if backend != "auto":
        os.environ["AFM_BACKEND"] = backend
    return True


def configure_afm_pre_jax(cfg: Any = None) -> bool:
    """Configure environment and optional Metal hook before JAX is imported."""
    mode, backend = _parse_opts(cfg)
    if _env_disabled() or mode == "off":
        for finder in _iter_afm_finders():
            finder._metal_prejax_done = True
        return False
    if not _prepare_env(mode, backend):
        return False
    if (backend == "metal" or (backend == "auto" and sys.platform == "darwin")) and "jax" not in sys.modules:
        try:
            import ariax_formers.af2 as afm_af2_mod
            afm_af2_mod.get_metal_af2_backend().configure_before_jax()
        except Exception as exc:
            if backend == "metal":
                _fail_or_warn(mode, f"ariax-formers Metal pre-JAX setup failed ({exc})", exc)
                return False
    return True


def activate_afm_colabdesign(run_settings: Any = None) -> Dict[str, Any]:
    """Activate the ariax-formers ColabDesign AF2-Multimer plugin per config."""
    mode, backend = _parse_opts(run_settings)
    if _env_disabled() or mode == "off":
        _unpatch_colabdesign_if_loaded()
        for finder in _iter_afm_finders():
            finder._metal_prejax_done = True
        _STATE.update(active=False, requested_backend=backend, reason="env_disabled" if _env_disabled() else "disabled")
        return dict(_STATE)
    if not _prepare_env(mode, backend):
        _STATE.update(active=False, requested_backend=backend, reason="not_installed")
        return dict(_STATE)
    try:
        import ariax_formers
        res = ariax_formers.patch_colabdesign(strict=(mode == "on"))
        active = bool(getattr(res, "active", False))
        reason = str(getattr(res, "reason", "") or ("active" if active else "inactive"))
    except Exception as exc:
        _fail_or_warn(mode, f"ariax-formers activation failed ({exc})", exc)
        _STATE.update(active=False, requested_backend=backend, reason=f"error:{exc}")
        return dict(_STATE)
    if active:
        for finder in _iter_afm_finders():
            if hasattr(finder, "mark_applied"):
                finder.mark_applied("colabdesign")
    else:
        _fail_or_warn(mode, f"ariax-formers colabdesign plugin inactive ({reason})")
    _STATE.update(active=active, requested_backend=backend, reason=reason)
    return dict(_STATE)


def validate_afm_model_transition(run_settings: Any, cached_sig: Tuple[bool, str]) -> None:
    """Validate that a reused AF2 model is compatible with current AFM settings."""
    cached_active, (_, cached_backend) = bool(cached_sig[0]), _parse_opts({"afm_backend": cached_sig[1]})
    mode, req_backend = _parse_opts(run_settings)
    if _env_disabled():
        mode = "off"
    if cached_active:
        if mode == "off":
            raise RuntimeError("Cached AF2 model was built with ariax-formers active; cannot disable mid-process.")
        if req_backend != "auto" and cached_backend != "auto" and req_backend != cached_backend:
            raise RuntimeError(f"Cached AF2 model uses afm_backend={cached_backend!r}; cannot switch to {req_backend!r}.")
    elif mode == "on":
        raise RuntimeError("Cached AF2 model was built without ariax-formers; cannot require afm_af2=true.")


def release_accelerator_pools() -> None:
    """Release ariax-formers external CUDA tape pool when loaded and active."""
    if not _STATE["active"]:
        return
    trunk_ops = sys.modules.get("ariax_formers.jax.trunk_ops")
    fn = getattr(trunk_ops, "release_external_tape_pool", None) if trunk_ops is not None else None
    if callable(fn) and getattr(trunk_ops, "_SO_PATHS", None):
        try:
            fn()
        except Exception:
            pass


def get_afm_status() -> Dict[str, Any]:
    return dict(_STATE)
