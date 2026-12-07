# MinRNN

Highly parallelized LSTM and GRU layers.

<table>
    <tr>
        <td><img src="./art/mingru.png" /></td>
    </tr>
    <tr>
        <td><img src="./art/minlstm.png" /></td>
    </tr>
</table>

## Usage

```py
from minrnn import MinLSTM, MinGRU

lstm = MinLSTM(input_size=10, dimension=32)
gru  = MinGRU(input_size=10, dimension=32)
```

### Installation

Use PyPI:

```bash
pip install minrnn
```

## Reference

```bibtex
@misc{2410.01201,
    Title = {Were RNNs All We Needed?},
    Author = {Leo Feng and Frederick Tung and Mohamed Osama Ahmed and Yoshua Bengio and Hossein Hajimirsadeghi},
    Year = {2024},
    Eprint = {arXiv:2410.01201},
}
```