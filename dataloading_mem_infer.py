import os
from torch.utils.data import DataLoader, Dataset
import torch
import random
from nltk.tokenize import sent_tokenize
from datasets import load_dataset
import sys

# sys.path.append("/workspace/LDSum_diffusion")

def concatenate_documents(all_docs, with_sent_sep, tokenizer, max_input_len):
    # concatenation of source documents
    max_doc_len = max_input_len
    tokenized_text = []

    doc = " ".join([sent + " <sent-sep>" for sent in all_docs])

    tokenized_text.extend(tokenizer.tokenize(doc)[:max_doc_len - 3])
    tokenized_text.append("<doc-sep>")

    if len(tokenized_text) < max_input_len - 2:
        num = max_input_len - 2 - len(tokenized_text)
        for i in range(num):
            tokenized_text.append(tokenizer.pad_token)

    tokenized_text = [tokenizer.bos_token] + tokenized_text + [tokenizer.eos_token]
    return tokenized_text

def concatenate_documents2(all_docs, with_sent_sep, tokenizer, max_input_len):
    # concatenation of source documents
    max_doc_len = max_input_len
    tokenized_text = []

    doc = " ".join([sent + " <sent-sep>" for sent in all_docs])

    tokenized_text.extend(tokenizer.tokenize(doc)[:max_doc_len - 3])
    tokenized_text.append("<doc-sep>")

    # if len(tokenized_text) < max_input_len - 2:
    #     num = max_input_len - 2 - len(tokenized_text)
    #     for i in range(num):
    #         tokenized_text.append(tokenizer.pad_token)

    tokenized_text = [tokenizer.bos_token] + tokenized_text + [tokenizer.eos_token]
    return tokenized_text

def concatenate_documents_by_length(all_docs, with_sent_sep, tokenizer, max_input_len, num_doc=1):
    # concatenation of source documents
    max_doc_len = max_input_len

    results = []

    # doc = " ".join([sent + " <sent-sep>" for sent in all_docs])
    # tokenized_doc = tokenizer.tokenize(doc)

    tokenized_doc = []
    sep_tokens = tokenizer.tokenize("<sent-sep>")
    for sent in all_docs:
        text = " ".join(sent) if isinstance(sent, (list, tuple)) else sent
        tokenized_doc.extend(tokenizer.tokenize(text))
        tokenized_doc.extend(sep_tokens)


    for i in range(num_doc):

        tokenized_text = []
        tokenized_text.extend(tokenized_doc[i*max_doc_len:(i+1)*max_doc_len - 3])
        tokenized_text.append("<doc-sep>")

        if len(tokenized_text) < max_input_len - 2:
            num = max_input_len - 2 - len(tokenized_text)
            for i in range(num):
                tokenized_text.append(tokenizer.pad_token)

        tokenized_text = [tokenizer.bos_token] + tokenized_text + [tokenizer.eos_token]

        results.append(tokenized_text)

    return results


def tokenize_tgs(tgt, with_sent_sep, tokenizer, max_output_len):
    #if with_sent_sep:
        #sents = sent_tokenize(tgt)

    sents = tgt
    # FIX: bỏ <sent-sep> khỏi target — không cần thiết, gây phức tạp vocab
    tgt = " ".join([sent.strip() for sent in sents])

    tokenized_text = tokenizer.tokenize(tgt)
    if max_output_len > 0:
        tokenized_text = tokenized_text[:max_output_len - 2]

    if len(tokenized_text) < max_output_len-2:
        num = max_output_len - 2 - len(tokenized_text)
        for i in range(num):
            tokenized_text.append(tokenizer.pad_token)

    tokenized_text = [tokenizer.bos_token] + tokenized_text + [tokenizer.eos_token]
    return tokenized_text


def tokenize_tgs2(tgt, with_sent_sep, tokenizer, max_output_len):
    #if with_sent_sep:
        #sents = sent_tokenize(tgt)

    sents = tgt
    tgt = " ".join([sent.strip() for sent in sents])  # FIX: bỏ <sent-sep>

    tokenized_text = tokenizer.tokenize(tgt)
    if max_output_len > 0:
        tokenized_text = tokenized_text[:max_output_len - 2]

    #if len(tokenized_text) < max_output_len-2:
    #    num = max_output_len - 2 - len(tokenized_text)
    #    for i in range(num):
    #        tokenized_text.append(tokenizer.pad_token)

    tokenized_text = [tokenizer.bos_token] + tokenized_text + [tokenizer.eos_token]
    return tokenized_text


class SummarizationDataset(Dataset):
    def __init__(
            self,
            dataset,
            dataset_name,
            with_sent_sep,
            tokenizer,
            max_input_len,
            max_output_len,
            mask_num=5,
            dataset_type="train",
    ):
        self.dataset = dataset
        self.dataset_name = dataset_name
        self.with_sent_sep = with_sent_sep
        self.tokenizer = tokenizer
        self.max_input_len = max_input_len
        self.max_output_len = max_output_len
        self.docsep_token_id = self.tokenizer.convert_tokens_to_ids("<doc-sep>")
        self.sentsep_token_id = self.tokenizer.convert_tokens_to_ids("<sent-sep>")
        self.mask_id = self.tokenizer.mask_token_id
        self.mask_num = mask_num
        self.dataset_type = dataset_type

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        entry = self.dataset[idx]
        # single doc setting
        # arXiv/PubMed (Cohan et al.): article_text = list of sentences; Gov-Report/BookSum jsonl: source = string
        all_docs = entry["article_text"] if "article_text" in entry else [entry["source"]]
        concatenated_sources = concatenate_documents_by_length(all_docs, self.with_sent_sep, self.tokenizer, self.max_input_len, num_doc=1)

        input_ids_source = self.tokenizer.convert_tokens_to_ids(concatenated_sources[0])

        # # construct graph of source documents online
        # words_positions_source, sents_positions_source, docs_positions_source, heterograph_data = prepare_graph(concatenated_source, self.glove, online=True)

        tgt = entry["abstract_text"] if "abstract_text" in entry else [entry["target"]]
        tokenized_tgs = tokenize_tgs(tgt, False, self.tokenizer, self.max_output_len)
        output_ids = self.tokenizer.convert_tokens_to_ids(tokenized_tgs)

        input_ids_summary = self.tokenizer.convert_tokens_to_ids(tokenize_tgs(tgt, True, self.tokenizer, self.max_output_len))

        tokenized_tgs2 = tokenize_tgs(tgt, False, self.tokenizer, 512)
        output_ids2 = self.tokenizer.convert_tokens_to_ids(tokenized_tgs2)

        if self.dataset_type == "train":
            return torch.tensor(input_ids_source), \
                torch.tensor(
                output_ids), torch.tensor(output_ids2), torch.tensor(input_ids_summary)
        else:
            return torch.tensor(input_ids_source), \
                torch.tensor(output_ids), torch.tensor(output_ids2), torch.tensor(input_ids_summary), tgt

def collate_fn(batch):
    # A hack to know if this is bart or pegasus. DDP doesn't like global variables nor class-level memebr variables
    # if batch[0][0][-1].item() == 2:
    #     pad_token_id = (
    #         1  # AutoTokenizer.from_pretrained('facebook/bart-base').pad_token_id
    #     )
    # elif batch[0][0][-1].item() == 1:
    #     pad_token_id = (
    #         0  # AutoTokenizer.from_pretrained('google/pegasus-large').pad_token_id
    #     )
    # else:
    #     assert False

    pad_token_id = (1)

    train = True
    if len(batch[0]) == 5:
        train = False
        tgt = [item[-1] for item in batch]
        batch = [item[:-1] for item in batch]
    input_ids_source, output_ids, output_ids2, input_ids_summary = list(
        zip(*batch))

    input_ids_source = torch.nn.utils.rnn.pad_sequence(
        input_ids_source, batch_first=True, padding_value=pad_token_id
    )

    output_ids = torch.nn.utils.rnn.pad_sequence(
        output_ids, batch_first=True, padding_value=pad_token_id
    )

    output_ids2 = torch.nn.utils.rnn.pad_sequence(
        output_ids2, batch_first=True, padding_value=pad_token_id
    )

    device = input_ids_source.device

    # output_ids = output_ids[:, :-1]
    global_attention_mask_source = torch.zeros_like(input_ids_source).to(device)
    # put global attention on <s> token
    global_attention_mask_source[:, 0] = 1
    # put global attention on <doc-sep> token
    # docsep_token_id = 50265
    docsep_token_id = 3
    sentsep_token_id = 3

    global_attention_mask_source[input_ids_source == docsep_token_id] = 1
    # put global attention on <sent-sep> token
    global_attention_mask_source[input_ids_source == sentsep_token_id] = 1

    attention_mask = torch.ones_like(input_ids_source).to(device)
    attention_mask = attention_mask.type_as(input_ids_source)
    attention_mask[input_ids_source == pad_token_id] = 0

    attention_mask = torch.nn.utils.rnn.pad_sequence(
        attention_mask, batch_first=True, padding_value=pad_token_id
    )

    global_attention_mask = torch.nn.utils.rnn.pad_sequence(
        global_attention_mask_source, batch_first=True, padding_value=pad_token_id
    )

    input_ids_summary = torch.nn.utils.rnn.pad_sequence(
        input_ids_summary, batch_first=True, padding_value=pad_token_id
    )

    if train:
        return {"input_ids": input_ids_source,
                "decoder_input_ids": output_ids, "decoder_input_ids2": output_ids2, "attention_mask": attention_mask,
                "global_attention_mask": global_attention_mask}, None
    else:
        return {"input_ids": input_ids_source,
                "decoder_input_ids": output_ids, "decoder_input_ids2": output_ids2, "attention_mask": attention_mask,
                "global_attention_mask": global_attention_mask, "tgt": tgt}, None

def get_dataloader_summ(args, tokenizer, split_name, num_workers, is_shuffle):
    # arXiv/PubMed are distributed as <split>.txt (one json per line), Gov-Report/BookSum as <split>.jsonl
    stem = args.data_path + '%s/%s' % (args.dataset_name, split_name)
    data_file = stem + '.txt' if os.path.exists(stem + '.txt') else stem + '.jsonl'
    dataset_all = load_dataset('json', data_files=data_file, split='all')
    print("dataset all", len(dataset_all))

    random.seed(args.rand_seed)  # This is to control random selection of training and testing samples
    # dataset = []
    # if split_name == "train":
    #    dataset = dataset_all.filter(lambda s: s['label'] == 'train')
    #    print("dataset train all", len(dataset))
    #    if 0 < args.num_train_data < len(list(dataset)):
    #        dataset = dataset.select(random.choices(range(len(dataset)), k=args.num_train_data))
    #    print("dataset train selected", len(dataset))
    # if split_name == "validation":
    #    dataset = dataset_all.filter(lambda s: s['label'] == 'val')
    #    print("dataset validation", len(dataset))
    # if split_name == "test":
    #    dataset = dataset_all.filter(lambda s: s['label'] == 'test')
    #    if len(dataset) > args.num_test_data > 0:
    #        dataset = dataset.select(random.choices(range(len(dataset)), k=args.num_test_data))
    #    print("dataset test selected", len(dataset))
    dataset = dataset_all
    # dataset = dataset.select(random.choices(range(len(dataset)), k=args.num_train_data))

    summarization_dataset = SummarizationDataset(
        dataset=dataset,
        dataset_name=args.dataset_name,
        with_sent_sep=args.with_sent_sep,
        tokenizer=tokenizer,
        max_input_len=args.max_length_input,
        max_output_len=args.max_length_tgt,
        mask_num=args.mask_num,
        dataset_type=split_name,
    )

    dataloader = DataLoader(
        summarization_dataset,
        batch_size=args.batch_size,
        shuffle=is_shuffle,
        num_workers=num_workers,
        # drop_last=True,
        # sampler=sampler,
        collate_fn=collate_fn,
    )

    while True:
        for batch in dataloader:
            yield batch
    # yield from dataloader

