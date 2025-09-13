# file: test_trak_linear_grads_equal_inputs.py
import os
import math
import shutil
import torch as ch

from trak import TRAKer
from trak.projectors import NoOpProjector
from trak.modelout_functions import AbstractModelOutput

# -------- 1) Tiny linear model (no bias so grads == inputs exactly) --------
class Linear1D(ch.nn.Module):
    def __init__(self, d_in: int):
        super().__init__()
        self.fc = ch.nn.Linear(d_in, 1, bias=False)  # bias=False for exact match

    def forward(self, x):
        return self.fc(x)

# -------- 2) Minimal model-output function: just return the scalar output --------
class IdentityScalarOutput(AbstractModelOutput):
    def __init__(self):
        super().__init__()

    @staticmethod
    def get_output(model, weights, buffers, x, y=None):
        # x is a single sample (vmap supplies one-at-a-time); return scalar
        out = ch.func.functional_call(model, (weights, buffers), (x.unsqueeze(0),))
        return out.squeeze()  # scalar per sample

    @staticmethod
    def get_out_to_loss_grad(model, weights, buffers, batch):
        # Q term isn't important for this check; return ones with correct shape
        x, *_ = batch
        return ch.ones(x.size(0), 1, device=x.device, dtype=x.dtype)

if __name__ == "__main__":
    ch.manual_seed(0)

    # synthetic data
    N, D = 5, 7
    X = ch.randn(N, D)
    y_dummy = ch.zeros(N, dtype=ch.long)  # unused by our task

    device = "cuda" if ch.cuda.is_available() else "cpu"
    model = Linear1D(D).to(device).eval()
    
    # Print the number of parameters
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Number of model parameter (explicitly): {num_params}")

    # -------- 3) Build TRAKer with NoOpProjector (no projection) --------
    # NoOpProjector returns grads unchanged; TRAKer recognizes proj_dim=0 and
    # sets the internal projection dimension to the number of params.
    # (See docs for NoOpProjector and init_projector.)  # noqa
    task = IdentityScalarOutput()
    save_dir = "./trak_tmp_linear"
    os.makedirs(save_dir, exist_ok=True)

    traker = TRAKer(
        model=model,
        task=task,               # our custom scalar-output task
        train_set_size=N,        # we'll "featurize" exactly N samples
        save_dir=save_dir,
        device=device,
        projector=NoOpProjector(grad_dim=0, proj_dim=0, seed=0, device=device),
        use_half_precision=False # keep everything float32 for clarity
    )

    # register/load "checkpoint" (just the current model state)
    traker.load_checkpoint(model.state_dict(), model_id=0)

    # -------- 4) Featurize once; this computes per-sample grads and stores them --------
    # Internally: grads = gradient_computer.compute_per_sample_grad(...)
    # then grads = projector.project(grads, ...)  -> with NoOp: identity
    # then grads /= sqrt(num_params) before saving to the store.  # noqa
    traker.featurize(batch=(X.to(device), y_dummy.to(device)), num_samples=N)

    # The memory-mapped store now holds the (normalized) grads
    traker.saver.load_current_store(model_id=0)
    grads_normed = ch.as_tensor(traker.saver.current_store["grads"][:N])  # shape [N, D]
    # Undo TRAK's normalization by sqrt(num_params) so we can compare to X
    normalize = math.sqrt(D)  # only weights, no bias => num_params == D
    grads = grads_normed * normalize

    # -------- 5) Check equality with inputs --------
    max_abs_err = (grads.cpu() - X).abs().max().item()
    print(f"Shapes: inputs {tuple(X.shape)}  grads {tuple(grads.shape)}")
    print(f"Max |grad - input| = {max_abs_err:.3e}")
    assert ch.allclose(grads.cpu(), X, atol=1e-6), "Per-sample grads != inputs!"
    print("Success: per-sample gradients (pre-projection) equal the inputs.")
    
    # -------- 6) Cleanup: delete the temporary directory --------
    print(f"Cleaning up: removing directory {save_dir}")
    shutil.rmtree(save_dir)
