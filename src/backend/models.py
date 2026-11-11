from typing import Optional

from pydantic import BaseModel


class ModelSetup(BaseModel):
    hf_repo: str
    quant: str
    mmproj: str = ""
    symlink_name: str
    original_name: str = ""
    parameters: str
    revision: str = "latest"
    backend: str = "llama"  # "llama" (GGUF via llama-server) or "radiance" (.rad container)
    gpu: str = "all"  # a GPUS name, or "all"


class StrataSetup(BaseModel):
    name: str  # the llama-swap model id
    preset: str  # a Strata preset saved by stacks/strata/prepare.sh
    label: str = ""  # shown in the UI, e.g. "Qwen3.8-Flash-Next IQ3_XXS"


class RevisionDeleteReq(BaseModel):
    repo: str
    revision: str


class RpcModeReq(BaseModel):
    enabled: bool


class PowerLimitReq(BaseModel):
    gpu: str  # a GPU_PCI name, e.g. "r9700"
    watts: Optional[int] = None  # None resets the card to its factory default
