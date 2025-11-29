from torch.utils.data import Dataset
import torch


class PendulumDataset(Dataset):
    """Dataset providing pendulum trajectories with derivatives and timestamps."""

    def __init__(
        self,
        n_ics: int = 10,
        t0: float = 0.0,
        t1: float = 10.0,
        dt: float = 0.02,
        z1range=None,
        z2range=None,
        state_dim: int = 1,
    ) -> None:
        from data.examples.pendulum import Pendulum

        pendulum_data = Pendulum(
            n_ics=n_ics,
            t0=t0,
            t1=t1,
            dt=dt,
            z1range=z1range,
            z2range=z2range,
        )
        data_dict = pendulum_data.get_pendulum_data()

        full_state = torch.from_numpy(data_dict['state']).float()
        full_derivative = torch.from_numpy(data_dict['state_derivative']).float()
        if state_dim < 1 or state_dim > full_state.shape[-1]:
            raise ValueError(f"state_dim must be between 1 and {full_state.shape[-1]} (got {state_dim})")

        self.state = full_state[:, :state_dim]
        self.derivative = full_derivative[:, :state_dim]
        self.time = torch.from_numpy(data_dict['sample_time']).float().squeeze(-1)
        self.trajectory = torch.from_numpy(data_dict['trajectory_id']).long()
        self.n_samples = self.state.shape[0]

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> dict:
        return {
            'state': self.state[idx],
            'derivative': self.derivative[idx],
            'time': self.time[idx].unsqueeze(0),
            'trajectory': self.trajectory[idx],
        }