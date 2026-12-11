"""remap_util.py — rewrite old storage paths (HYRE_PATH_REMAP="OLD=NEW[;OLD2=NEW2]"), also inside
Hugging Face from_pretrained calls made by the project code (same logic as hyre_common.py)."""
import os

DEFAULT_REMAP = ""   # set HYRE_PATH_REMAP="old=new;old2=new2" to rewrite paths stored in training_args.json
if not os.environ.get("HYRE_PATH_REMAP"):
    os.environ["HYRE_PATH_REMAP"] = DEFAULT_REMAP


def _remap_str(v):
    """Rewrite one path with HYRE_PATH_REMAP (only if the old path is missing and the new one exists)."""
    if not isinstance(v, str) or not v.startswith("/") or os.path.exists(v):
        return v
    for r in os.environ.get("HYRE_PATH_REMAP", "").split(";"):
        if "=" in r:
            old, new = r.split("=", 1)
            if v.startswith(old) and os.path.exists(new + v[len(old):]):
                print(f"[remap] from_pretrained: {v} -> {new + v[len(old):]}", flush=True)
                return new + v[len(old):]
    return v


def _install_hf_remap():
    """
    Paths hard-coded inside the project code (e.g. AutoConfig.from_pretrained('/old/.../led-large...'))
    cannot be fixed through args, so every Hugging Face from_pretrained call remaps its path argument.
    """
    import transformers
    from transformers import PretrainedConfig, PreTrainedModel, AutoConfig, AutoTokenizer
    from transformers.tokenization_utils_base import PreTrainedTokenizerBase
    targets = [AutoConfig, AutoTokenizer, PretrainedConfig, PreTrainedModel, PreTrainedTokenizerBase]
    try:
        from transformers.models.auto.auto_factory import _BaseAutoModelClass
        targets.append(_BaseAutoModelClass)
    except Exception:
        pass
    for cls in targets:
        for meth in ("from_pretrained", "get_config_dict"):
            if meth not in cls.__dict__:
                continue
            orig = cls.__dict__[meth]
            fn = orig.__func__ if isinstance(orig, (classmethod, staticmethod)) else orig

            def wrapper(*a, __fn=fn, __static=isinstance(orig, staticmethod), **k):
                a = list(a)
                i = 0 if __static else 1
                if len(a) > i:
                    a[i] = _remap_str(a[i])
                if "pretrained_model_name_or_path" in k:
                    k["pretrained_model_name_or_path"] = _remap_str(k["pretrained_model_name_or_path"])
                return __fn(*a, **k)

            setattr(cls, meth, staticmethod(wrapper) if isinstance(orig, staticmethod) else classmethod(wrapper))




def remap_all(d):
    for k, v in list(d.items()):
        if isinstance(v, str):
            d[k] = _remap_str(v)
    return d
