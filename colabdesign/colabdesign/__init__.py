import os, re, jax
# disable triton_gemm for jax versions > 0.3 without clobbering existing XLA_FLAGS
_ver = tuple(int(m.group()) for p in str(getattr(jax, "__version__", "")).split(".")[:2] if (m := re.match(r"\d+", p)))
if len(_ver) >= 2 and _ver > (0, 3):
  _cur = os.environ.get("XLA_FLAGS", "").strip()
  if not re.search(r"(?:^|[\s'\"])--xla_gpu_enable_triton_gemm(?:=|[\s'\"]|$)", _cur):
    os.environ["XLA_FLAGS"] = f"{_cur} --xla_gpu_enable_triton_gemm=false" if _cur else "--xla_gpu_enable_triton_gemm=false"

import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

from colabdesign.shared.utils import clear_mem
from colabdesign.af.model import mk_af_model
from colabdesign.tr.model import mk_tr_model
from colabdesign.mpnn.model import mk_mpnn_model

# backward compatability
mk_design_model = mk_afdesign_model = mk_af_model
mk_trdesign_model = mk_tr_model