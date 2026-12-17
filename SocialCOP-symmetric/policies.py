"""Door-wise PPO logits and an invariant critic, plus the pooled control."""

import torch
from torch import nn
from stable_baselines3.common.policies import ActorCriticPolicy


class DoorNetwork(nn.Module):
    def __init__(self, count, kind, width=16):
        super().__init__()
        self.kind = kind
        self.embedding = nn.Linear(1, width)
        self.attention = (nn.MultiheadAttention(width, 1, batch_first=True)
                          if kind != "sets" else None)
        self.transform = nn.Sequential(nn.Linear(width, width), nn.ReLU())
        self.latent_dim_vf = 32
        self.value = nn.Linear(width, self.latent_dim_vf)
        if kind == "pooled":
            self.latent_dim_pi = 32
            self.actor = nn.Linear(width, self.latent_dim_pi)
        else:
            self.latent_dim_pi = count
            self.actor = nn.Sequential(nn.Linear(2 * width, width), nn.Tanh(), nn.Linear(width, 1))

    def forward(self, features):
        local = self.embedding(features.unsqueeze(-1))
        if self.attention is not None:
            context, _ = self.attention(local, local, local, need_weights=False)
            local = context if self.kind == "pooled" else local + context
        rows = self.transform(local)
        # Canonical summation order for the permutation-invariant group summary.
        group = rows.sort(dim=1).values.mean(dim=1)
        if self.kind == "pooled":
            # Original design: the actor loses the location before scoring.
            logits = self.actor(group)
        else:
            shared = group.unsqueeze(1).expand_as(rows)
            logits = self.actor(torch.cat((rows, shared), dim=-1)).squeeze(-1)
        return logits, self.value(group)

    def forward_actor(self, features):
        return self(features)[0]

    def forward_critic(self, features):
        return self(features)[1]


class DoorPolicy(ActorCriticPolicy):
    def __init__(self, *args, kind, **kwargs):
        if kind not in ("sets", "attention", "pooled"):
            raise ValueError(kind)
        self.kind = kind
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self):
        self.mlp_extractor = DoorNetwork(self.action_space.n, self.kind)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        if self.kind != "pooled":
            # A learned n-by-n projection would reintroduce door indices.
            self.action_net = nn.Identity()
            self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1),
                                                  **self.optimizer_kwargs)

    def _get_constructor_parameters(self):
        return dict(super()._get_constructor_parameters(), kind=self.kind)
