from pydantic import BaseModel


class ModelSetup(BaseModel):
    hf_repo: str
    quant: str
    mmproj: str = ""
    symlink_name: str
    original_name: str = ""
    parameters: str
    revision: str = "latest"
    # Separate draft head (MTP / EAGLE3 / DFlash2 / DSpark). rfilename of the head
    # GGUF within its repo, or "" for grafted/no-head models.
    mtp_head: str = ""
    # Repo the head lives in. Empty means "same repo as the main quant" (the common
    # case, and what every pre-existing config in state.json means). Set it to pull a
    # head published separately from the target model, e.g. z-lab/Qwen3.8-27B-DFlash2-GGUF.
    mtp_head_repo: str = ""
    # Ref for mtp_head_repo, resolved to a concrete SHA at setup like the main revision
    # is, so an upstream push can't swap the head under a pinned config.
    mtp_head_revision: str = "latest"


class RevisionDeleteReq(BaseModel):
    repo: str
    revision: str


class RpcModeReq(BaseModel):
    enabled: bool
