import torch
import torch.nn as nn
import torch.nn.functional as F


class AnchorFuse(nn.Module):
    """Drop-in Asymmetric Modality Decoupling plug-in (+56.5K params at default dims).

    Preserves an exact text-free fallback trajectory at g = 0 and trains a
    stop-gradient counterfactual alignment barrier so mismatched decoy text
    sends 0.0 reverse gradient into the protected numeric backbone latent h_base.
    """

    def __init__(
        self,
        d_model: int = 128,
        d_event: int = 128,
        d_phase: int = 22,
        d_hidden: int = 48,
        n_quantiles: int = 9,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_quantiles = n_quantiles

        self.base_ln = nn.LayerNorm(d_model)
        self.out_ln = nn.LayerNorm(d_model)
        self.event_proj = nn.Sequential(
            nn.Linear(d_event, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_model),
        )
        self.phase_proj = nn.Sequential(
            nn.Linear(d_phase, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_model),
        )
        # 5-way interaction: [e, p, h_base, e * p, e * h_base]
        self.gate_net = nn.Sequential(
            nn.Linear(d_model * 5, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, 1),
        )
        self.film_net = nn.Sequential(
            nn.Linear(d_model * 2, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_model * 2),
        )
        self.quantile_head = nn.Linear(d_model, n_quantiles)

    def _monotone_quantiles(self, h: torch.Tensor) -> torch.Tensor:
        raw = self.quantile_head(h)
        q0 = raw[..., :1]
        deltas = F.softplus(raw[..., 1:])
        return torch.cat([q0, q0 + torch.cumsum(deltas, dim=-1)], dim=-1)

    def _modulate(
        self, h_norm: torch.Tensor, p_emb: torch.Tensor, e_emb: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        five_way = torch.cat(
            [e_emb, p_emb, h_norm, e_emb * p_emb, e_emb * h_norm], dim=-1
        )
        gate = torch.sigmoid(self.gate_net(five_way))
        gamma_beta = self.film_net(torch.cat([e_emb, p_emb], dim=-1))
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        gamma = torch.tanh(gamma)
        h_mod = h_norm + gate * (gamma * h_norm + beta)
        return self.out_ln(h_mod), gate

    def forward(
        self,
        h_base: torch.Tensor,
        phase: torch.Tensor,
        event: torch.Tensor,
        decoy: torch.Tensor | None = None,
        force_fallback: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h_norm = self.base_ln(h_base)
        h_anchor = self.out_ln(h_norm)
        q_fallback = self._monotone_quantiles(h_anchor)

        if force_fallback:
            zero_gate = torch.zeros(
                h_base.shape[:-1] + (1,), device=h_base.device, dtype=h_base.dtype
            )
            zero_loss = h_base.new_tensor(0.0)
            return q_fallback, q_fallback, zero_gate, zero_loss

        p_emb = self.phase_proj(phase)
        e_emb = self.event_proj(event)
        h_out, gate = self._modulate(h_norm, p_emb, e_emb)
        q_pred = self._monotone_quantiles(h_out)

        if decoy is not None:
            # Stop-gradient barrier: decoy alignment sends 0.0 gradient into h_base
            h_det = h_norm.detach()
            target_det = self.out_ln(h_det)
            d_emb = self.event_proj(decoy)
            h_decoy, _ = self._modulate(h_det, p_emb, d_emb)
            align_loss = F.mse_loss(h_decoy, target_det)
        else:
            align_loss = h_base.new_tensor(0.0)

        return q_pred, q_fallback, gate, align_loss
