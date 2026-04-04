# A Bayesian Information-Theoretic Approach to Data Attribution

This is a PyTorch implementation of the following paper:

<table>
    <tr>
        <td>
            <strong>A Bayesian Information-Theoretic Approach to Data Attribution</strong><br>
            Dharmesh Tailor, Nicolò Felicioni, Kamil Ciosek<br>
            <strong>29th International Conference on Artificial Intelligence and Statistics (AISTATS 2026)</strong><br>
            <a href="https://openreview.net/forum?id=lkBZ0WtmAQ"><img alt="Paper" src="https://img.shields.io/badge/-Paper-gray"></a>
            <a href="https://arxiv.org/abs/0000.00000"><img alt="arxiv" src="https://img.shields.io/badge/-arxiv-gray" ></a>
        </td>
    </tr>
</table>

## Environment setup

The following has only been tested with CUDA 12.6, Python 3.11, and the specific package versions installed by the commands below. Other configurations may work but are untested.
```
conda create -n tda python=3.11
# need to compile trak custom cuda kernel for projections
conda install nvidia::cuda-toolkit=12.6
conda install numpy scipy matplotlib jupyterlab jupyter_console scikit-learn
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install traker[fast]
pip install kronfluence
pip install transformers evaluate datasets
```

## Acknowledgements

This codebase builds on code from [kronfluence [Grosse et al.]](https://github.com/pomonam/kronfluence), [TRAK [Park et al.]](https://github.com/MadryLab/trak), and [LogIX [Choe et al.]](https://github.com/logix-project/logix).

## Troubleshooting

Please open an issue in this repository or contact [Dharmesh](mailto:dharmesh.tailor@outlook.com).

## Citation

Please consider citing our conference paper
```bibtex
@inproceedings{tailor2026bayesian,
  title           = {{A Bayesian Information-Theoretic Approach to Data Attribution}},
  booktitle       = {Proceedings of the 29th International Conference on Artificial Intelligence and Statistics},
  author          = {Tailor, Dharmesh and Felicioni, Nicol\`o and Ciosek, Kamil},
  year            = {2026}
}
```