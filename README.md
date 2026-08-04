
### Installation
The code is written in Python. Its dependencies are summarized in the file requirements.txt. You can install these dependencies like this:
```shell
pip install -r requirements.txt
```

#### Datasets
Download Pubmed and Arxiv datasets from [here](https://github.com/armancohan/long-summarization)

#### Training
CUDA_VISIBLE_DEVICES=0 python main.py --predict_xstart True

#### Inferencing
export CUDA_VISIBLE_DEVICES=0,1,2,3 OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 && mpiexec -n 4 python inference_main_em_ddim_cfg.py

**Note**: To use ROUGE evaluation, you need to download the 'ROUGE-1.5.5' package and then use pyrouge.
**Error Handling**:  If you encounter the error message Cannot open exception db file for reading: /path/to/ROUGE-1.5.5/data/WordNet-2.0.exc.db when using pyrouge, the problem can be solved from [here](https://github.com/tagucci/pythonrouge#error-handling).
