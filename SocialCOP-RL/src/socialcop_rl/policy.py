"""Deep Sets and attention policies for per-person continuous allocation weights."""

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

    observation_keys = {"required", "received", "valuation"}

    def for_population(self, count):
        """Create an independent inference policy with identical learned tensors."""
        if not isinstance(count, int) or isinstance(count, bool) or count < 1:
            raise ValueError("Population size must be a positive integer")

        def resize(box):
            if not (box.low == box.low[0]).all() or not (box.high == box.high[0]).all():
                raise ValueError("Transfer requires identical bounds across people")
            return spaces.Box(float(box.low[0]), float(box.high[0]), (count,), dtype=box.dtype)

        # Preserve feature order, including for old checkpoints with ordered keys.
        obs = spaces.Dict([(key, resize(box)) for key, box in self.observation_space.spaces.items()])
        with torch.random.fork_rng(devices=[]):
            target = type(self)(obs, resize(self.action_space), lr_schedule=lambda _: 0.0)
        target.load_state_dict(self.state_dict(), strict=True)
        target.to(self.device)
        target.set_training_mode(False)
        return target

    def _build(self, lr_schedule):
        action = self.action_space
        obs = self.observation_space
        if not isinstance(action, spaces.Box) or len(action.shape) != 1 or not action.shape[0]:
            raise ValueError("Expected one continuous action per person")
        if not (action.low == action.low[0]).all() or not (action.high == action.high[0]).all():
            raise ValueError("Action bounds must be identical across people")
        if not isinstance(obs, spaces.Dict) or set(obs.spaces) != self.observation_keys:
            raise ValueError(f"Expected observation vectors {sorted(self.observation_keys)}")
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
        return features.reshape(-1, len(self.keys), self.count).transpose(1, 2)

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
        return torch.tanh(bias + slope * shortfall + self.history_adjustment(rows, demand))

    def history_adjustment(self, rows, demand):
        return 0.0


class MonotoneAllocationPolicy(FairAllocationPolicy):
    """Equivariant actor with priority nonincreasing in past coverage."""

    def _build_mlp_extractor(self):
        self.mlp_extractor = MonotoneContextNetwork(
            self.action_space.shape[0], self.observation_space.spaces
        )


class TemporalContextNetwork(MonotoneContextNetwork):
    """A positive selection surplus can only lower this person's priority."""

    def __init__(self, count, keys, width=32):
        super().__init__(count, keys, width)
        self.value_encoder[0] = nn.Linear(len(keys), width)
        self.balance_gain = nn.Parameter(torch.zeros(()))

    def history_adjustment(self, rows, demand):
        balance = rows[..., self.keys.index("balance")]
        return -nn.functional.softplus(self.balance_gain) * balance * (demand > 0)


class TemporalAllocationPolicy(MonotoneAllocationPolicy):
    """Shared monotone response to prior coverage and contested-day selection."""

    observation_keys = EquivariantPolicy.observation_keys | {"balance"}

    def _build_mlp_extractor(self):
        self.mlp_extractor = TemporalContextNetwork(
            self.action_space.shape[0], self.observation_space.spaces
        )


class StakeholderAttention(nn.Module):
    """Single-head door-bandit attention with a residual path for each person."""

    def __init__(self, width):
        super().__init__()
        self.qkv = nn.Linear(width, 3 * width)
        self.scale = width ** -0.5

    def forward(self, rows):
        query, key, value = self.qkv(rows).chunk(3, dim=-1)
        weights = torch.softmax((query @ key.transpose(-2, -1)) * self.scale, dim=-1)
        # Keep the person axis intact. Pooling alone loses the selected row.
        return rows + weights @ value


class AttentionContextNetwork(TemporalContextNetwork):
    def __init__(self, count, keys, width=32):
        super().__init__(count, keys, width)
        # The actor attends only to demand and utility. Coverage and balance
        # still enter through the inherited monotone terms after attention.
        self.actor_encoder.append(StakeholderAttention(width))
        self.value_encoder.append(StakeholderAttention(width))


class AttentionAllocationPolicy(TemporalAllocationPolicy):
    """Temporal policy with position-free interactions between stakeholders."""

    def _build_mlp_extractor(self):
        self.mlp_extractor = AttentionContextNetwork(
            self.action_space.shape[0], self.observation_space.spaces
        )
