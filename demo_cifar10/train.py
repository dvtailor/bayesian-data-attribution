import os
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import sys
import time
from pathlib import Path

project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import torch
import torchvision
from torch.amp import autocast
from tqdm.auto import tqdm

# local imports
from my_lib.models import construct_rn9
from my_lib.train_utils import set_seed, create_loaders, train

device = 'cuda' if torch.cuda.is_available() else 'cpu'

seed = 0
set_seed(seed, deterministic=True)

# Start timing
start_time = time.time()

# Create data loaders using helper function
loaders = create_loaders(
    ds_name='cifar10',
    data_path=os.path.join(project_root, 'data'),
    batch_size=512,
    seed=seed,
    num_epochs=24
)

model = construct_rn9()
model = model.to(memory_format=torch.channels_last).to(device)

# Train the model using the helper function
model = train('cifar10', model, loaders['train'], epochs=24)

model.eval()
with torch.no_grad():
    total_correct, total_num = 0., 0.
    for ims, labs in tqdm(loaders['test'], ascii=True, dynamic_ncols=True, leave=True, file=sys.stdout):
        ims = ims.to(device, non_blocking=True)
        labs = labs.to(device, non_blocking=True)

        with autocast(device):
            out = model(ims)
            total_correct += out.argmax(1).eq(labs).sum().cpu().item()
            total_num += ims.shape[0]

    print(f'Accuracy: {total_correct / total_num * 100:.1f}%')

ckpt_path = os.path.join(project_root, 'demo_cifar10', 'resnet9_cifar10.pth')

# Save the model's state dict
print(f'Saving model to {ckpt_path}')
torch.save(model.state_dict(), ckpt_path)
print('Model saved successfully!')

# End timing and print results
end_time = time.time()
total_time = end_time - start_time
print(f'\nTotal execution time: {total_time:.2f} seconds')
