"""Tests for MLPSet. Interventions freeze what each attribution mode holds fixed."""

import copy
import gc
from functools import partial
from typing import Any

import pytest
import torch
import torch.nn as nn
from transformer_lens import HookedTransformerConfig
from transformer_lens.pretrained.weight_conversions import convert_gemma_weights

from circuit_tracer import ReplacementModel, attribute
from circuit_tracer.replacement_model.replacement_model_transformerlens import (
    TransformerLensReplacementModel,
)
from circuit_tracer.transcoder import MLPSet
from circuit_tracer.transcoder.mlp_set import MLPAttributionMode, MLPAttributionOptions
from circuit_tracer.utils import get_default_device
from tests.test_attributions_gemma import load_dummy_gemma_model, patch_tokenizer_special_ids
from tests.test_attributions_gemma3_nnsight import gemma_3_config
from tests.test_attributions_gemma_nnsight import gemma_2_config
from tests.test_attributions_llama_nnsight import llama_3_2_config

TOKENS = torch.tensor([0, 3, 4, 3, 2, 5, 3, 8])
K = 6
MODES: list[MLPAttributionMode] = ["half", "freeze_gate", "freeze_up"]
MLP_PRE_HOOK = "mlp.old_mlp.hook_pre"
MLP_UP_HOOK = "mlp.old_mlp.hook_pre_linear"
MLP_POST_HOOK = "mlp.old_mlp.hook_post"


@pytest.fixture(autouse=True)
def cleanup_cuda():
    yield
    torch.cuda.empty_cache()
    gc.collect()


def small_gemma_cfg() -> HookedTransformerConfig:
    return HookedTransformerConfig.from_dict(
        {
            "n_layers": 2,
            "d_model": 8,
            "n_ctx": 64,
            "d_head": 4,
            "model_name": "gemma-2-2b",
            "n_heads": 2,
            "d_mlp": 16,
            "act_fn": "gelu_pytorch_tanh",
            "d_vocab": 16,
            "d_vocab_out": 16,
            "eps": 1e-06,
            "attn_scale": 16.0,
            "use_local_attn": True,
            "window_size": 4096,
            "attn_types": ["global", "local"],
            "original_architecture": "Gemma2ForCausalLM",
            "tokenizer_name": "gpt2",  # avoids gated repos
            "normalization_type": "RMSPre",
            "final_rms": True,
            "positional_embedding_type": "rotary",
            "rotary_dim": 4,
            "gated_mlp": True,
            "n_key_value_heads": 2,
            "use_normalization_before_and_after": True,
            "attn_scores_soft_cap": 50.0,
            "output_logits_soft_cap": 0.0,
            "init_weights": False,
            "device": get_default_device(),
            "dtype": torch.float32,
        }
    )


def small_gpt2_cfg() -> HookedTransformerConfig:
    return HookedTransformerConfig.from_dict(
        {
            "n_layers": 2,
            "d_model": 8,
            "n_ctx": 64,
            "d_head": 4,
            "n_heads": 2,
            "d_mlp": 16,
            "act_fn": "gelu_new",
            "d_vocab": 16,
            "tokenizer_name": "gpt2",
            "normalization_type": "LN",
            "positional_embedding_type": "standard",
            "original_architecture": "GPT2LMHeadModel",
            "init_weights": False,
            "device": get_default_device(),
            "dtype": torch.float32,
        }
    )


def load_model(zero_biases: bool = False, gated: bool = True) -> TransformerLensReplacementModel:
    torch.manual_seed(0)
    mlp_set = MLPSet()
    cfg = small_gemma_cfg() if gated else small_gpt2_cfg()
    model = ReplacementModel.from_config(cfg, mlp_set)
    assert isinstance(model, TransformerLensReplacementModel)
    for name, param in model.named_parameters():
        last = name.rsplit(".", 1)[-1]
        is_bias = last == "b" or last.lstrip("_").startswith("b_")
        # Gemma's gated MLPs have no b_in. Positional embeddings are not graph nodes.
        no_gated_b_in = gated and name.endswith("mlp.old_mlp.b_in")
        if (zero_biases and (is_bias or last == "W_pos")) or no_gated_b_in:
            nn.init.zeros_(param)
        else:
            nn.init.uniform_(param, a=-1, b=1)
    return model


def test_mlp_set_shares_model_weights():
    model = load_model()
    mlp_set = model.transcoders
    assert isinstance(mlp_set, MLPSet)
    assert len(list(mlp_set.parameters())) == 0
    for weights, block in zip(mlp_set, model.blocks):
        mlp: Any = block.mlp.old_mlp  # type: ignore
        assert weights.W_in.data_ptr() == mlp.W_in.data_ptr()
        assert weights.W_out.data_ptr() == mlp.W_out.data_ptr()
        assert weights.W_gate is not None
        assert weights.W_gate.data_ptr() == mlp.W_gate.data_ptr()


def test_transcoder_set_interface():
    model = load_model()
    mlp_set = model.transcoders
    assert isinstance(mlp_set, MLPSet)

    _, cache = model.run_with_cache(TOKENS)
    mlp_in = torch.cat([cache[f"blocks.{i}.mlp.hook_in"] for i in range(len(mlp_set))])
    mlp_out = torch.cat([cache[f"blocks.{i}.mlp.hook_out"] for i in range(len(mlp_set))])
    acts = mlp_set.encode(mlp_in)
    post = torch.cat([cache[f"blocks.{i}.{MLP_POST_HOOK}"] for i in range(len(mlp_set))])
    assert torch.allclose(acts, post, atol=1e-5)
    assert torch.allclose(mlp_set.decode(acts), mlp_out, atol=1e-4)

    pos_idx, layer_idx, feat_idx, decoders, _ = mlp_set.select_decoder_vectors(acts)
    for j in torch.randperm(len(pos_idx))[:10].tolist():
        layer, pos, feat = int(layer_idx[j]), int(pos_idx[j]), int(feat_idx[j])
        expected = acts[layer, pos, feat] * mlp_set[layer].W_out[feat]
        assert torch.allclose(decoders[j], expected)


def test_top_k_and_error_vectors():
    model = load_model()
    ctx = model.setup_attribution(TOKENS, mlp_options=MLPAttributionOptions(K))
    _, acts = model.get_activations(TOKENS)
    acts[:, model.zero_positions] = 0

    kth_largest = acts.abs().topk(K, dim=-1).values[..., -1:]
    active = (acts.abs() >= kth_largest) & (acts != 0)
    assert (active[:, 1:].sum(-1) == K).all()
    assert ctx.activation_matrix._nnz() == active.sum()
    assert torch.equal(ctx.activation_matrix.to_dense(), torch.where(active, acts, 0))

    inactive = torch.where(active, 0, acts)
    for layer, weights in enumerate(model.transcoders):  # type: ignore
        expected = inactive[layer] @ weights.W_out
        expected[model.zero_positions] = 0
        assert torch.allclose(ctx.error_vectors[layer], expected, atol=1e-5)
    assert ctx.error_vectors.abs().sum() > 0

    fewer = model.setup_attribution(TOKENS, mlp_options=MLPAttributionOptions(K // 2))
    assert fewer.activation_matrix._nnz() < active.sum()


@pytest.mark.parametrize("mode, gated", [*[(mode, True) for mode in MODES], ("half", False)])
def test_edges_into_neurons_sum_to_their_activation(mode, gated):
    model = load_model(zero_biases=True, gated=gated)
    model.zero_positions = slice(0, 0)
    with patch_tokenizer_special_ids(model, [0]):
        graph = attribute(TOKENS, model, batch_size=16, mlp_options=MLPAttributionOptions(K, mode))
    n_features = graph.active_features.shape[0]
    n_logits = len(graph.logit_targets)
    incoming = graph.adjacency_matrix[:n_features, :-n_logits].sum(dim=1)
    assert torch.allclose(incoming, graph.activation_values.cpu(), atol=1e-4, rtol=1e-4)


def test_half_is_mean_of_frozen_modes():
    graphs = {}
    model = load_model()
    with patch_tokenizer_special_ids(model, [0]):
        for mode in MODES:
            graphs[mode] = attribute(
                TOKENS, model, batch_size=16, mlp_options=MLPAttributionOptions(K, mode)
            )
    half, gate, up = (graphs[mode] for mode in MODES)
    assert torch.equal(half.active_features, gate.active_features)
    assert torch.equal(half.active_features, up.active_features)
    expected = 0.5 * (gate.adjacency_matrix + up.adjacency_matrix)
    assert torch.allclose(half.adjacency_matrix, expected, atol=1e-5, rtol=1e-5)


def mode_freeze_hooks(model: TransformerLensReplacementModel, mode: str) -> list:
    """Hooks that make each MLP behave as ``mode`` assumes: linear in the attributed input."""
    clean, caching_hooks, _ = model.get_caching_hooks(
        lambda name: name.endswith((MLP_PRE_HOOK, MLP_UP_HOOK))
    )
    model.run_with_hooks(TOKENS, fwd_hooks=caching_hooks)
    hooks = []
    for layer, block in enumerate(model.blocks):
        gate_old = clean[f"blocks.{layer}.{MLP_PRE_HOOK}"]
        if mode == "freeze_gate":
            hooks.append((f"blocks.{layer}.{MLP_PRE_HOOK}", lambda acts, hook, g=gate_old: g))
            continue

        # freeze_up: post = s_old * g_new * u_old. Plain MLPs: post = s_old * pre_new
        act_fn: Any = block.mlp.old_mlp.act_fn  # type: ignore
        frozen = torch.where(gate_old != 0, act_fn(gate_old) / gate_old, 0)
        if f"blocks.{layer}.{MLP_UP_HOOK}" in clean:
            frozen = frozen * clean[f"blocks.{layer}.{MLP_UP_HOOK}"]
        gate_new = {}

        def store_gate(acts, hook, store=gate_new):
            store["gate"] = acts

        def replace_post(acts, hook, store=gate_new, frozen=frozen):
            return frozen * store["gate"]

        hooks.append((f"blocks.{layer}.{MLP_PRE_HOOK}", store_gate))
        hooks.append((f"blocks.{layer}.{MLP_POST_HOOK}", replace_post))
    return hooks


@pytest.mark.parametrize(
    "mode, gated", [("freeze_gate", True), ("freeze_up", True), ("half", False)]
)
def test_edges_match_interventions(mode, gated):
    model = load_model(gated=gated)
    n_layers = model.cfg.n_layers
    with patch_tokenizer_special_ids(model, [0]):
        graph = attribute(TOKENS, model, batch_size=16, mlp_options=MLPAttributionOptions(K, mode))
    adjacency = graph.adjacency_matrix.to(get_default_device())
    active_features = graph.active_features.to(get_default_device())
    n_features = active_features.shape[0]
    n_logits = len(graph.logit_targets)
    logit_tokens = graph.logit_token_ids

    _, freeze_hooks = model.setup_intervention_with_freeze(
        TOKENS, constrained_layers=range(n_layers)
    )
    mlp_freeze_hooks = mode_freeze_hooks(model, mode if gated else "freeze_up")

    def run(extra_hooks):
        acts, act_hooks = model._get_activation_caching_hooks()
        hooks = [*freeze_hooks, *mlp_freeze_hooks, *extra_hooks, *act_hooks]
        logits = model.run_with_hooks(TOKENS, fwd_hooks=hooks).squeeze(0)[-1]
        acts = torch.stack(acts)
        return acts[tuple(active_features.T)], logits[logit_tokens] - logits.mean()

    base_acts, base_logits = run([])

    def add_at(acts, hook, pos, vector):
        acts = acts.clone()
        acts[:, pos] += vector
        return acts

    def check(column: int, layer: int, pos: int, vector: torch.Tensor):
        hook = (
            f"blocks.{layer}.{model.feature_output_hook}",
            partial(add_at, pos=pos, vector=vector),
        )
        new_acts, new_logits = run([hook])
        expected = adjacency[:, column]
        assert torch.allclose(new_acts - base_acts, expected[:n_features], atol=1e-3, rtol=1e-3)
        assert torch.allclose(new_logits - base_logits, expected[-n_logits:], atol=1e-4, rtol=1e-3)

    mlp_set = model.transcoders
    for node in torch.randperm(n_features)[:20].tolist():
        layer, pos, neuron = active_features[node].tolist()
        activation = graph.activation_values[node].to(adjacency.device)
        check(node, layer, pos, activation * mlp_set._get_decoder_vectors(layer, neuron))

    ctx = model.setup_attribution(TOKENS, mlp_options=MLPAttributionOptions(K))
    n_pos = TOKENS.shape[0]
    for layer in range(n_layers):
        for pos in range(1, n_pos):
            check(n_features + layer * n_pos + pos, layer, pos, ctx.error_vectors[layer, pos])


def tiny_hf_config(base_cfg):
    cfg = copy.deepcopy(base_cfg)
    cfg.num_hidden_layers = 2
    cfg.hidden_size = 8
    cfg.intermediate_size = 16
    cfg.head_dim = 4
    cfg.vocab_size = 16
    cfg.num_attention_heads = 2
    cfg.num_key_value_heads = 2
    cfg.torch_dtype = "float32"
    if hasattr(cfg, "final_logit_softcapping"):
        cfg.final_logit_softcapping = None
    return cfg


def load_nnsight_model(base_cfg):
    torch.manual_seed(0)
    mlp_set = MLPSet()
    model = ReplacementModel.from_config(tiny_hf_config(base_cfg), mlp_set, backend="nnsight")
    for _, param in model.named_parameters():
        nn.init.uniform_(param, a=-1, b=1)
    return model


@pytest.mark.parametrize(
    "base_cfg",
    [gemma_2_config, gemma_3_config, llama_3_2_config],
    ids=["gemma2", "gemma3", "llama"],
)
@pytest.mark.parametrize("mode", MODES)
def test_nnsight_edges_into_neurons_sum_to_their_activation(base_cfg, mode):
    model: Any = load_nnsight_model(base_cfg)
    model.zero_positions = slice(0, 0)
    with patch_tokenizer_special_ids(model, [0]):
        graph = attribute(TOKENS, model, batch_size=16, mlp_options=MLPAttributionOptions(K, mode))
    n_features = graph.active_features.shape[0]
    n_logits = len(graph.logit_targets)
    assert n_features > 0
    incoming = graph.adjacency_matrix[:n_features, :-n_logits].sum(dim=1)
    assert torch.allclose(incoming, graph.activation_values.cpu(), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("mode", MODES)
def test_backends_agree(mode):
    nnsight_model: Any = load_nnsight_model(gemma_2_config)

    tl_cfg = small_gemma_cfg()
    tl_cfg.normalization_type = "RMS"  # Gemma's norms have weights
    tl_model: Any = ReplacementModel.from_config(
        tl_cfg,
        MLPSet(),
    )
    state = convert_gemma_weights(nnsight_model._module, tl_cfg)
    state = {
        k.replace(".mlp.", ".mlp.old_mlp.").replace("unembed.", "unembed.old_unembed."): v
        for k, v in state.items()
    }
    _, unexpected = tl_model.load_state_dict(state, strict=False)
    assert not unexpected

    graphs, activations, intervened_logits = [], [], []
    for model in (tl_model, nnsight_model):
        with patch_tokenizer_special_ids(model, [0]):
            graph = attribute(
                TOKENS, model, batch_size=16, mlp_options=MLPAttributionOptions(K, mode)
            )
            activations.append(model.get_activations(TOKENS)[1].cpu())
            layer, pos, neuron = graph.active_features[0].tolist()
            value = 2 * graph.activation_values[0].item()
            logits, _ = model.feature_intervention(
                TOKENS, [(layer, pos, neuron, value)], constrained_layers=range(2)
            )
        graphs.append(graph)
        intervened_logits.append(logits.cpu())

    tl_graph, nnsight_graph = graphs
    assert torch.equal(tl_graph.active_features.cpu(), nnsight_graph.active_features.cpu())
    assert torch.allclose(
        tl_graph.activation_values.cpu(), nnsight_graph.activation_values.cpu(), atol=1e-5
    )
    assert torch.allclose(
        tl_graph.adjacency_matrix.cpu(), nnsight_graph.adjacency_matrix.cpu(), atol=1e-4
    )
    assert torch.allclose(*activations, atol=1e-5)
    assert torch.allclose(*intervened_logits, atol=1e-4)


def test_mlp_options_match_the_feature_set():
    transcoder_model = load_dummy_gemma_model(small_gemma_cfg())
    with pytest.raises(ValueError, match="MLPSet"):
        transcoder_model.setup_attribution(TOKENS, mlp_options=MLPAttributionOptions(K))
    with pytest.raises(ValueError, match="MLPSet"):
        load_model().setup_attribution(TOKENS)
