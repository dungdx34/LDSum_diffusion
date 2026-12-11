# Base arguments per dataset

`hyre/v2/main_v2.py` (and every pipeline in `hyre/run/`) reads the data paths, the LED initialisation and the
length settings of a dataset from `configs/<dataset>/training_args.json` (`--base_args`).

Put one file per dataset here:

```
configs/arxiv/training_args.json
configs/pubmed/training_args.json
configs/govreport/training_args.json
configs/booksum/training_args.json
```

Fields that must be correct for your machine:

| field | meaning |
|---|---|
| `data_path`, `dataset_name` | the dataloader reads `<data_path><dataset_name>/<split>.txt` (arXiv/PubMed) or `.jsonl` (Gov-Report/BookSum) |
| `pretrained_primer` | folder (or Hugging Face id) of the LED-large-16384 initialisation of this dataset, see below |
| `max_input_len`, `max_output_len` | 16384 and the target length of the initialisation |

Paths written in these files can be rewritten at run time without editing them:
`export HYRE_PATH_REMAP="/path/to/datasets=/my/data;/path/to/models=/my/models"` (see `run/config.sh`).

## LED initialisations (LED-init in the paper)

| dataset | initialisation |
|---|---|
| arXiv | `allenai/led-large-16384-arxiv` |
| PubMed | `patrickvonplaten/led-large-16384-pubmed` |
| Gov-Report | LED-large-16384 fine-tuned with `hyre/finetune_led.py` (lr 2e-5, max target 1,024, 2,500 steps) |
| BookSum | LED-large-16384 fine-tuned with `hyre/finetune_led.py` (lr 2e-5, max target 1,024, 1,000 steps) |
