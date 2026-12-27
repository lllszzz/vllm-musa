"""MUSA ShardQ projection, pipeline transport and output layouts."""

import torch
from vllm.distributed import get_tp_group
from vllm.forward_context import get_forward_context
from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops import shardq

from vllm_musa.optimization_contract import OptimizationFeature, prefers_feature


def prefill_projection_group(config):
    if (
        config.attention_config.sparse_mla_qkv_a_row_split
        and config.lora_config is None
        and prefers_feature(config, OptimizationFeature.SPARSE_MLA_QKV_A_ROW_SPLIT)
    ):
        return get_tp_group()
    return None


def project_prefill_rows(projection, hidden_states, layer_name, group):
    """Split a replicated QKV-A input only for a complete pure-prefill batch."""
    rows = hidden_states.size(0)
    if not 4096 <= rows <= 16384 or rows % group.world_size:
        return projection(hidden_states)[0]

    metadata = get_forward_context().attn_metadata
    layer = metadata.get(layer_name) if isinstance(metadata, dict) else None
    plan = getattr(layer, "shardq", None)
    if plan is None or plan.num_decode_tokens or plan.token_ids.numel() != rows:
        return projection(hidden_states)[0]
    local = hidden_states.chunk(group.world_size, dim=0)[group.rank_in_group]
    return group.all_gather(projection(local)[0], dim=0)


def configure_pp_topk_sharing(backbone) -> str | None:
    """Identify the outgoing indexer and mark layers that reuse incoming Top-K."""
    from vllm.model_executor.models.utils import compute_skip_topk_layers

    skip = compute_skip_topk_layers(backbone.config)
    producer = None
    for index in range(backbone.start_layer, backbone.end_layer):
        mla = backbone.layers[index].self_attn
        if index not in skip:
            producer = mla
        elif producer is None and mla.use_shardq:
            mla.impl.reads_full_topk = True
    if backbone.end_layer in skip and producer is not None and producer.use_shardq:
        return producer.layer_name
    return None


def export_pp_topk(producer: str, compact: torch.Tensor) -> torch.Tensor:
    """Restore token order for a shared indexer group crossing a PP boundary."""
    metadata = get_forward_context().attn_metadata
    if isinstance(metadata, list):
        metadata = metadata[0]
    plan = metadata[producer].shardq if metadata else None
    group = get_tp_group()
    if plan is None:
        return group.broadcast(compact, src=0)

    counts = plan.num_tokens_per_rank
    decodes = plan.num_decode_tokens
    stride = max(counts)
    gathered = group.all_gather(compact[decodes : decodes + stride], dim=0)
    if min(counts) != stride:
        gathered = torch.cat(
            [part[:count] for part, count in zip(gathered.split(stride), counts)]
        )
    rows, width = compact.shape
    wire_rows = rows + (-rows % group.world_size)
    full = compact.new_empty((wire_rows, width))
    live_rows = decodes + plan.token_ids.numel()
    full[live_rows:].fill_(-1)
    if decodes:
        full[:decodes].copy_(group.broadcast(compact[:decodes], src=0))
    full[decodes:live_rows].index_copy_(0, plan.token_ids, gathered)
    return full


@triton.jit
def _restore_for_v_up(
    src, token_ids, dst, head_stride, HEADS: tl.constexpr, WIDTH: tl.constexpr
):
    source = tl.program_id(0).to(tl.int64)
    head = source % HEADS
    token = tl.load(token_ids + source // HEADS).to(tl.int64)
    columns = tl.arange(0, WIDTH)
    values = tl.load(src + source * WIDTH + columns)
    tl.store(dst + head * head_stride + token * WIDTH + columns, values)


def unshard_out(
    out: torch.Tensor, metadata: shardq.ShardQMetadata, decode_out: torch.Tensor | None
) -> torch.Tensor:
    """Restore collective ShardQ output directly into the V projection layout."""
    if shardq._workspace is not None or not getattr(
        metadata.attn_metadata, "head_major_output", False
    ):
        return shardq.unshard_out(out, metadata, decode_out)

    counts = metadata.num_tokens_per_rank
    world = len(counts)
    heads, width = out.shape[1] // world, out.shape[2]
    send = out.unflatten(1, (world, heads)).transpose(0, 1).contiguous()
    rows = metadata.token_ids.numel()
    recv = out.new_empty((rows, heads, width))
    shardq._all_to_all(send, recv, None, counts)

    prefix = metadata.num_decode_tokens
    output = out.new_empty((heads, prefix + rows, width))
    _restore_for_v_up[(rows * heads,)](
        recv, metadata.token_ids, output[:, prefix:], output.stride(0), heads, width
    )
    restored = output.transpose(0, 1)
    if decode_out is not None:
        restored[:prefix] = decode_out
    return restored
