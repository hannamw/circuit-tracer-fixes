from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Literal, NamedTuple, get_args

import torch
import torch.nn.functional as F
from torch import nn


class MLPWeights(NamedTuple):
    """One MLP layer's weights, with neurons along the first dimension.

    Gated: ``neuron = act_fn(x @ W_gate.T) * (x @ W_in.T + b_in)``.
    Plain: ``neuron = act_fn(x @ W_in.T + b_in)``.
    Output: ``neuron @ W_out + b_out``.
    """

    W_in: torch.Tensor  # (d_mlp, d_model)
    W_out: torch.Tensor  # (d_mlp, d_model)
    b_in: torch.Tensor | None  # (d_mlp,)
    b_out: torch.Tensor | None  # (d_model,)
    W_gate: torch.Tensor | None  # (d_mlp, d_model); None for plain MLPs
    act_fn: Callable[[torch.Tensor], torch.Tensor]


MLPAttributionMode = Literal["half", "freeze_gate", "freeze_up"]


@dataclass(frozen=True)
class MLPAttributionOptions:
    """How to attribute through a model's MLP neurons (see ``MLPSet``).

    Args:
        k: neurons kept as features at each layer and position, by largest ``|activation|``;
            the rest go to the error nodes
        mode: how edges into gated neurons are computed
    """

    k: int
    mode: MLPAttributionMode = "half"

    def __post_init__(self):
        if self.k < 1:
            raise ValueError(f"k must be positive, got {self.k}")
        if self.mode not in get_args(MLPAttributionMode):
            raise ValueError(f"Unknown MLP attribution mode: {self.mode}")


class MLPSet(nn.Module):
    """A model's MLP neurons, used in place of a TranscoderSet. Points to and does not copy
    the model's MLP weights.
    """

    skip_connection = False
    feature_input_hook = "mlp.hook_in"
    feature_output_hook = "mlp.hook_out"

    def __init__(self, scan_name: str | list[str] | None = None):
        super().__init__()
        self.scan_name = scan_name
        self._get_layer: Callable[[int], MLPWeights] | None = None
        self._n_layers = 0

    def bind(self, get_layer: Callable[[int], MLPWeights], n_layers: int):
        # A getter rather than stored tensors, so weights are always read from the model's
        # current parameters, including after offloading and reloading
        self._get_layer = get_layer
        self._n_layers = n_layers

    @property
    def n_layers(self) -> int:
        return self._n_layers

    @property
    def d_transcoder(self) -> int:
        return self[0].W_out.shape[0]

    def __len__(self):
        return self.n_layers

    def __getitem__(self, idx: int) -> MLPWeights:
        if self._get_layer is None:
            raise RuntimeError("MLPSet is not bound to a model")
        return self._get_layer(idx)

    def __iter__(self) -> Iterator[MLPWeights]:
        return (self[i] for i in range(self.n_layers))

    def apply_activation_function(self, layer_id, features):
        return features

    def compute_skip(self, layer_id: int, inputs):
        raise ValueError("MLPSet has no skip connection")

    def encode_layer(self, x, layer_id, apply_activation_function=True):
        """Neuron activations; ``apply_activation_function`` is ignored."""
        w = self[layer_id]
        hidden = F.linear(x, w.W_in, w.b_in)
        if w.W_gate is not None:
            return w.act_fn(F.linear(x, w.W_gate)) * hidden
        return w.act_fn(hidden)

    def encode(self, input_acts):
        return torch.stack([self.encode_layer(input_acts[i], i) for i in range(self.n_layers)])

    def decode(self, acts, input_acts: torch.Tensor | None = None):
        return torch.stack(
            [acts[i] @ w.W_out + (0 if w.b_out is None else w.b_out) for i, w in enumerate(self)]
        )

    def _get_decoder_vectors(self, layer_id, feat_ids=None):
        W_out = self[layer_id].W_out
        return W_out if feat_ids is None else W_out[feat_ids]

    def select_decoder_vectors(self, features):
        if not features.is_sparse:
            features = features.to_sparse()
        features = features.coalesce()
        layer_idx, pos_idx, feat_idx = features.indices()
        decoder_vectors = torch.cat(
            [
                self._get_decoder_vectors(layer, feat_idx[layer_idx == layer])
                for layer in range(self.n_layers)
            ]
        )
        scaled_decoder_vectors = features.values()[:, None] * decoder_vectors
        encoder_mapping = torch.arange(features._nnz(), device=features.device)
        return pos_idx, layer_idx, feat_idx, scaled_decoder_vectors, encoder_mapping

    @staticmethod
    def _encoders(
        w: MLPWeights,
        feat: torch.Tensor,
        gate: torch.Tensor,
        neuron: torch.Tensor,
        mode: MLPAttributionMode,
    ) -> torch.Tensor:
        """Encoder vectors for one layer's active neurons.

        A gated neuron is bilinear, computing ``g = W_gate[i] @ x`` and ``u = W_in[i] @ x``, and
        multiplying them together to get the activation ``act_fn(g) * u``. There are three attribution
        modes, which attribute through one or both of the two inputs:
            freeze_gate: hold ``act_fn(g)`` fixed; encoder = ``act_fn(g) * W_in[i]``
            freeze_up: hold ``u`` and ``act_fn(g) / g`` fixed; encoder = ``(neuron / g) * W_gate[i]``
            half: the average of the two
        A plain neuron holds ``act_fn(pre) / pre`` fixed; encoder = ``(neuron / pre) * W_in[i]``.

        Args:
            w: the layer's MLP weights
            feat: (n_active,) indices of the active neurons
            gate: (n_active,) each neuron's ``act_fn`` input: ``g``, or ``pre`` for plain MLPs
            neuron: (n_active,) each neuron's activation
            mode: the attribution mode; ignored for plain MLPs

        Returns:
            (n_active, d_model) encoder vectors
        """
        frozen_ratio = (neuron / gate)[:, None]
        if w.W_gate is None:
            return frozen_ratio * w.W_in[feat]

        through_up = w.act_fn(gate)[:, None] * w.W_in[feat]
        through_gate = frozen_ratio * w.W_gate[feat]
        if mode == "freeze_gate":
            return through_up
        if mode == "freeze_up":
            return through_gate
        return 0.5 * (through_up + through_gate)

    def compute_attribution_components(
        self,
        mlp_inputs: torch.Tensor,
        zero_positions: slice = slice(0, 1),
        *,
        gate_acts: torch.Tensor,
        neuron_acts: torch.Tensor,
        options: MLPAttributionOptions,
    ) -> dict[str, torch.Tensor]:
        """Like ``TranscoderSet.compute_attribution_components``, from cached MLP activations.

        Args:
            mlp_inputs: (n_layers, n_pos, d_model) MLP inputs
            zero_positions: positions to exclude
            gate_acts: (n_layers, n_pos, d_mlp) the input to ``act_fn``: the gate for gated MLPs,
                the pre-activation for plain ones
            neuron_acts: (n_layers, n_pos, d_mlp) neuron activations, the input to ``W_out``
            options: which neurons are features, and how edges into them are computed
        """
        acts = neuron_acts.clone()
        acts[:, zero_positions] = 0
        top = acts.abs().topk(min(options.k, acts.shape[-1]), dim=-1).indices
        acts = torch.zeros_like(acts).scatter_(-1, top, acts.gather(-1, top))
        activation_matrix = acts.to_sparse().coalesce()
        layer_idx, pos_idx, feat_idx = activation_matrix.indices()
        values = activation_matrix.values()

        reconstruction = torch.zeros_like(mlp_inputs)
        encoder_vecs, decoder_vecs = [], []
        for layer, w in enumerate(self):
            mask = layer_idx == layer
            pos, feat = pos_idx[mask], feat_idx[mask]
            encoder_vecs.append(
                self._encoders(
                    w,
                    feat,
                    gate_acts[layer, pos, feat],
                    neuron_acts[layer, pos, feat],
                    options.mode,
                )
            )
            decoders = w.W_out[feat] * values[mask, None]
            decoder_vecs.append(decoders)
            reconstruction[layer].index_add_(0, pos, decoders.to(reconstruction.dtype))
            if w.b_out is not None:
                reconstruction[layer] += w.b_out

        return {
            "activation_matrix": activation_matrix,
            "reconstruction": reconstruction,
            "encoder_vecs": torch.cat(encoder_vecs, dim=0),
            "decoder_vecs": torch.cat(decoder_vecs, dim=0),
            "encoder_to_decoder_map": torch.arange(values.shape[0], device=values.device),
            "decoder_locations": activation_matrix.indices()[:2],
        }
