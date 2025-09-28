import os
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from pathlib import Path
import torch
from torch.amp import autocast
import sys
from tqdm.auto import tqdm

project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from my_lib.badnets_cifar10 import create_cifar10_loaders_badnets, visualize_backdoor_examples
from my_lib.train_utils import create_loaders, set_seed, train
from my_lib.models import construct_rn9

device = 'cuda' if torch.cuda.is_available() else 'cpu'

seed = 0
set_seed(seed, deterministic=True)

# Configuration: set to True to retrain and overwrite existing checkpoint
overwrite_existing = False

backdoor_loaders, poisoned_train_indices = create_cifar10_loaders_badnets(
    data_path=os.path.join(project_root, 'data'),
    backdoor_prop=0.01,
    batch_size=512,
    augment=True,
    seed=seed,
)

# visualize_backdoor_examples(backdoor_loaders, poisoned_train_indices, n_train=12, n_test=12)

model = construct_rn9()
model = model.to(memory_format=torch.channels_last).to(device)

ckpt_path = os.path.join(project_root, 'demo_cifar10_backdoor', 'resnet9_cifar10_backdoor.pth')

if overwrite_existing:
    # Train the model using the helper function
    print('Training model...')
    model = train('cifar10', model, backdoor_loaders['train'], epochs=24, set_epoch=False)
    
    # Save the model's state dict
    print(f'Saving model to {ckpt_path}')
    torch.save(model.state_dict(), ckpt_path)
    print('Model saved successfully!')
else:
    # Try to load existing checkpoint
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f'Checkpoint not found at {ckpt_path}. Set overwrite_existing=True to train a new model.')
    
    print(f'Loading existing model from {ckpt_path}')
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    print('Model loaded successfully!')

model.eval()
with torch.no_grad():
    total_correct, total_num = 0., 0.
    for ims, labs in tqdm(backdoor_loaders['test'], ascii=True, dynamic_ncols=True, leave=True, file=sys.stdout):
        ims = ims.to(device, non_blocking=True)
        labs = labs.to(device, non_blocking=True)

        with autocast(device):
            out = model(ims)
            total_correct += out.argmax(1).eq(labs).sum().cpu().item()
            total_num += ims.shape[0]

    print(f'Attack success rate: {total_correct / total_num * 100:.1f}%')

loaders = create_loaders('cifar10',
    data_path=os.path.join(project_root, 'data'),
    batch_size=512,
    augment=False,
    drop_last_train=False,
    shuffle_train=False
)

with torch.no_grad():
    total_correct, total_num = 0., 0.
    for ims, labs in tqdm(loaders['test'], ascii=True, dynamic_ncols=True, leave=True, file=sys.stdout):
        ims = ims.to(device, non_blocking=True)
        labs = labs.to(device, non_blocking=True)

        with autocast(device):
            out = model(ims)
            total_correct += out.argmax(1).eq(labs).sum().cpu().item()
            total_num += ims.shape[0]

    print(f'Clean accuracy: {total_correct / total_num * 100:.1f}%')