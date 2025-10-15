import flax.struct
import jax
from flax.training.train_state import TrainState


@flax.struct.dataclass
class NormalizationStatistics:
    mean: jax.Array
    var: jax.Array
    count: float


@flax.struct.dataclass
class AgentState(TrainState):
    total_num_timesteps: int
    return_statistics: NormalizationStatistics
