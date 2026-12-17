"""Deep Sets actor and critic for per-person continuous allocation weights."""

import torch
from gymnasium import spaces
from stable_baselines3.common.distributions import DiagGaussianDistribution
from stable_baselines3.common.policies import MultiInputActorCriticPolicy
from stable_baselines3.common.torch_layers import CombinedExtractor
from torch import nn


def symmetric_mean(values):
    # Fixed summation order avoids permutation-dependent rounding at integer
    # weight boundaries. Each channel is sorted only for the reduction.
    return values.sort(dim=1).values.mean(dim=1)


class SetNetwork(nn.Module):
    def __init__(self, count, width=32):
        super().__init__()
        self.count = count
        self.latent_dim_pi = count
        self.latent_dim_vf = width
        self.encode = nn.Sequential(nn.Linear(3, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh())
        self.score = nn.Sequential(nn.Linear(2 * width, width), nn.Tanh(), nn.Linear(width, 1))
        self.critic = nn.Sequential(nn.Linear(width, width), nn.Tanh())

    def forward(self, features):
        # CombinedExtractor concatenates one vector per dictionary key.
        people = features.reshape(-1, 3, self.count).transpose(1, 2)
        local = self.encode(people)
        group = symmetric_mean(local)
        context = group.unsqueeze(1).expand_as(local)
        means = self.score(torch.cat((local, context), dim=-1)).squeeze(-1)
        return means, self.critic(group)

    def forward_actor(self, features):
        return self(features)[0]

    def forward_critic(self, features):
        return self(features)[1]


class SharedGaussian(DiagGaussianDistribution):
    def proba_distribution_net(self, latent_dim, log_std_init=0.0):
        # A dense n x n output layer or n independent noise parameters would
        # reintroduce position-specific parameters after the shared scorer.
        return nn.Identity(), nn.Parameter(torch.full((1,), float(log_std_init)))


class EquivariantPolicy(MultiInputActorCriticPolicy):
    """Equivariant Gaussian law and invariant value for aligned person vectors."""

    def _build(self, lr_schedule):
        action = self.action_space
        obs = self.observation_space
        if not isinstance(action, spaces.Box) or len(action.shape) != 1 or not action.shape[0]:
            raise ValueError("Expected one continuous action per person")
        if not (action.low == action.low[0]).all() or not (action.high == action.high[0]).all():
            raise ValueError("Action bounds must be identical across people")
        if not isinstance(obs, spaces.Dict) or set(obs.spaces) != {"required", "received", "valuation"}:
            raise ValueError("Expected required, received and valuation vectors")
        if any(not isinstance(s, spaces.Box) or s.shape != action.shape for s in obs.spaces.values()):
            raise ValueError("Observation vectors must match the number of people")
        if self.use_sde or self.features_extractor_class is not CombinedExtractor:
            raise ValueError("Use the default feature extractor and Gaussian exploration")
        self.action_dist = SharedGaussian(action.shape[0])
        super()._build(lr_schedule)

    def _build_mlp_extractor(self):
        self.mlp_extractor = SetNetwork(self.action_space.shape[0])


class ContextNetwork(nn.Module):
    """Separate critic and bounded residual priority on top of unmet demand."""

    def __init__(self, count, keys, width=32):
        super().__init__()
        self.count = count
        self.keys = list(keys)
        self.latent_dim_pi = count
        self.latent_dim_vf = width

        def encoder():
            return nn.Sequential(nn.Linear(3, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU())

        self.actor_encoder = encoder()
        self.value_encoder = encoder()
        self.score = nn.Sequential(nn.Linear(width * 3, width), nn.SiLU(), nn.Linear(width, 1))
        self.critic = nn.Sequential(nn.Linear(width * 2, width), nn.SiLU())

    def rows(self, features):
        return features.reshape(-1, 3, self.count).transpose(1, 2)

    @staticmethod
    def pool(encoded):
        return torch.cat((symmetric_mean(encoded), encoded.amax(dim=1)), dim=-1)

    def forward_actor(self, features):
        rows = self.rows(features)
        local = self.actor_encoder(rows)
        group = self.pool(local).unsqueeze(1).expand(-1, self.count, -1)
        residual = self.score(torch.cat((local, group), dim=-1)).squeeze(-1)
        demand = rows[..., self.keys.index("required")]
        coverage = rows[..., self.keys.index("received")]
        # Favor persistent shortfalls. A learned residual can reverse this prior.
        priority = (1 - coverage) * (demand > 0) + 0.5 * demand
        centered = priority - symmetric_mean(priority).unsqueeze(1)
        return torch.tanh(centered + residual)

    def forward_critic(self, features):
        return self.critic(self.pool(self.value_encoder(self.rows(features))))

    def forward(self, features):
        return self.forward_actor(features), self.forward_critic(features)


class FairAllocationPolicy(EquivariantPolicy):
    """Use with current demand, historical coverage and absolute utility."""

    def _build_mlp_extractor(self):
        self.mlp_extractor = ContextNetwork(self.action_space.shape[0], self.observation_space.spaces)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        # Start near the symmetric prior, keeping room for exploration before clipping.
        nn.init.orthogonal_(self.mlp_extractor.score[-1].weight, gain=0.01)


class MonotoneContextNetwork(ContextNetwork):
    """Coverage can affect an actor score only through its own positive slope."""

    def __init__(self, count, keys, width=32):
        super().__init__(count, keys, width)
        self.actor_encoder[0] = nn.Linear(2, width)
        self.score[-1] = nn.Linear(width, 2)

    def forward_actor(self, features):
        rows = self.rows(features)
        demand = rows[..., self.keys.index("required")]
        utility = rows[..., self.keys.index("valuation")]
        coverage = rows[..., self.keys.index("received")]
        # Keep coverage out of both the intercept and the pooled context.
        local = self.actor_encoder(torch.stack((demand, utility), dim=-1))
        group = self.pool(local).unsqueeze(1).expand(-1, self.count, -1)
        bias, raw_slope = self.score(torch.cat((local, group), dim=-1)).unbind(-1)
        slope = nn.functional.softplus(raw_slope)
        shortfall = (1 - coverage) * (demand > 0)
        return torch.tanh(bias + slope * shortfall)


class MonotoneAllocationPolicy(FairAllocationPolicy):
    """Equivariant actor with priority nonincreasing in past coverage."""

    def _build_mlp_extractor(self):
        self.mlp_extractor = MonotoneContextNetwork(
            self.action_space.shape[0], self.observation_space.spaces
        )
