import os
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile


def query_block_attention(original, torch, block_size):
    def attend(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs):
        length = query.shape[-2]
        if length <= block_size:
            return original(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                            is_causal=is_causal, **kwargs)
        if dropout_p != 0 or (is_causal and attn_mask is not None):
            raise ValueError("Query blocks require inference without dropout and at most one mask")
        key_positions = torch.arange(key.shape[-2], device=query.device) if is_causal else None
        output = []
        for start in range(0, length, block_size):
            end = min(start + block_size, length)
            mask = attn_mask
            if is_causal:
                queries = torch.arange(start, end, device=query.device)
                mask = key_positions[None, :] <= queries[:, None]
            elif mask is not None and mask.ndim >= 2 and mask.shape[-2] != 1:
                mask = mask[..., start:end, :]
            output.append(original(query[..., start:end, :], key, value, attn_mask=mask,
                                   dropout_p=0.0, is_causal=False, **kwargs))
        return torch.cat(output, dim=-2)

    return attend


@contextmanager
def attention_blocks(torch, block_size):
    if block_size == 0:
        yield
        return
    functional = torch.nn.functional
    replacement = query_block_attention(functional.scaled_dot_product_attention, torch, block_size)
    with patch.object(functional, "scaled_dot_product_attention", replacement):
        yield


def export_checkpoint(run, out):
    if not run.is_dir():
        raise FileNotFoundError(run)
    out = out.resolve()
    if out.is_relative_to(run.resolve()):
        raise ValueError("Place the checkpoint archive outside the run folder")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as directory:
        temporary = Path(directory)
        archive = temporary / "checkpoint.zip"
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as bundle:
            for file in sorted(run.rglob("*")):
                if not file.is_file() or file.name.endswith(("-wal", "-shm")):
                    continue
                if file.suffix == ".sqlite3":
                    snapshot = temporary / "snapshot.sqlite3"
                    with closing(sqlite3.connect(f"{file.resolve().as_uri()}?mode=ro", uri=True)) as source:
                        with closing(sqlite3.connect(snapshot)) as destination:
                            source.backup(destination)
                    bundle.write(snapshot, file.relative_to(run.parent))
                    snapshot.unlink()
                else:
                    bundle.write(file, file.relative_to(run.parent))
        os.replace(archive, out)
    return {"archive": str(out)}
