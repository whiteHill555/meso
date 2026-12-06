# evaluator.py - 支持本地模型

import json
import os
from tqdm import tqdm
import numpy as np
import random
import sys
import torch

from utils import *
from llm_client import local_query, llm_query, paraphrase
from metrics import *
from compute_stats import record_evaluation_request, set_call_context

dataset_classes_list = {
    'sst2': ['positive', 'negative'],
    'mr': ['positive', 'negative'],
    'cr': ['positive', 'negative'],
    'agnews': ['World', 'Sports', 'Business', 'Tech'],
    'trec': ['Description', 'Entity', 'Expression', 'Human', 'Location', 'Number'],
    'nuclear_tweets': ['negative', 'neutral', 'positive'],
}


class Evaluator(object):
    def __init__(self, args) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dataset = args.dataset
        
        # ========== 加载模板 ==========
        template_file = "./data/template_v2.json"
        templates = json.load(open(template_file, "r"))
        
        # 使用alpaca模板格式
        model = "alpaca"
        self.instruction_placeholder = templates["instruction"][model]
        
        dataset = self.dataset
        if args.position in ["icl", "pre"]:
            self.template = templates[args.task]["icl"][model][dataset][0]
        elif args.position == "demon":
            self.template = templates[args.task]["icl"][model][dataset][1]
        else:
            self.template = None
        
        self.model_name = args.language_model.split("/")[-1] if args.language_model else "mistral"
        
        # ========== 本地模型配置 ==========
        self.client = None
        self.llm_config = {}
        
        # 不再需要tokenizer和model
        self.tokenizer = None
        self.model = None
        
        # 日志和输出路径
        self.public_out_path = args.output
        if not os.path.exists(self.public_out_path):
            os.makedirs(self.public_out_path)
        self.logger = setup_log(os.path.join(self.public_out_path, f"evol.log"))
        
        logger = self.logger
        logger.info("=" * 50)
        logger.info(f"dev data: {args.dev_file}")
        logger.info(f"test data: {args.test_file}")
        self.args = args
        logger.info("\n\t" + "\n\t".join(f"{k} = {v}" for k, v in vars(args).items()))
        logger.info("=" * 50)
        self.logger.info(f"Instruction placeholder: {self.instruction_placeholder}")

    def form_demons(self, task, data_store_path, prompt_num):
        """形成演示样本"""
        if task == "cls":
            data_store = read_lines(data_store_path)
            datastore_src = [line.split("\t")[0] for line in data_store]
            datastore_tgt = [
                self.verbalizers[int(line.strip().split("\t")[1])]
                for line in data_store
            ]
            demon_src, demon_tgt = extract_n_samples_per_class(
                datastore_src, datastore_tgt, prompt_num, self.dataset
            )
        elif task == "sim":
            datastore_src, datastore_tgt = self.dev_src, self.dev_tgt
            indices = list(range(prompt_num))
            demon_src, demon_tgt = [datastore_src[i] for i in indices], [
                datastore_tgt[i] for i in indices
            ]
        else:
            raise ValueError("task should be sim or cls")
        
        demonstrations = []
        for x, y in zip(demon_src, demon_tgt):
            demonstrations.append(
                format_template(
                    src=x,
                    tgt=y,
                    template=self.template,
                )
            )
        demonstrations = "\n\n".join(demonstrations)
        return demonstrations

    def create_dataset(self, data_store_path, test_src_sample, test_tgt_sample,
                       tokenizer=None, verbose=True, src_name="", tgt_name="",
                       model="alpaca", batch_size=16, prompt_num=0,
                       prompt_pre="", task="", position="pre"):
        """创建数据集（直接返回文本列表，无需tokenizer）"""
        if prompt_num > 0:
            demonstrations = self.form_demons(task, data_store_path, prompt_num) + "\n\n"
        else:
            demonstrations = ""
        
        data_with_prompt = []
        for test_src_line in test_src_sample:
            prompts = []
            example = format_template(
                src=test_src_line,
                src_name=src_name,
                tgt_name=tgt_name,
                template=self.template,
            )
            instruction_part = self.instruction_placeholder.replace(
                "<prompt>", prompt_pre
            )
            
            if position in ["pre", "demon"]:
                prompts.append(instruction_part + "\n" + demonstrations + example)
            elif position == "icl":
                example = instruction_part + "\n" + demonstrations + example
                prompts.append(example)
            data_with_prompt.append("\n\n".join(prompts))
        
        if verbose:
            self.logger.info("### dataset example: " + data_with_prompt[0][:500] + "...\n")
        return data_with_prompt

    def get_generations(self, prompt_pre, eval_src, ref_texts):
        """生成文本（使用本地模型）"""
        set_call_context(call_type="task_evaluation")
        dataset = self.create_dataset(
            self.args.dev_file,
            eval_src,
            ref_texts,
            tokenizer=self.tokenizer,
            model="alpaca",
            batch_size=self.args.batch_size,
            prompt_num=self.args.prompt_num,
            prompt_pre=prompt_pre,
            task=self.args.task,
            position=self.args.position,
        )
        
        hypos = []
        model_path = self.args.local_model_path
        
        for data in tqdm(dataset, desc="Generating"):
            pred = local_query(
                data,
                model_path=model_path,
                temperature=0,
                max_new_tokens=self.args.max_new_tokens
            )
            hypos.append(pred)
        return hypos

    def forward(self):
        raise NotImplementedError


class CLSEvaluator(Evaluator):
    def __init__(self, args):
        super(CLSEvaluator, self).__init__(args)
        self.verbalizers = get_dataset_verbalizers(args.dataset)
        
        # 设置数据路径
        if args.dev_file is None:
            args.dev_file = f"./data/cls/{args.dataset}/seed{args.seed}/dev.txt"
        if args.test_file is None:
            args.test_file = f"./data/cls/{args.dataset}/seed{args.seed}/dev_500.txt"
        
        self.dev_file = args.dev_file
        self.test_file = args.test_file
        
        # ===== 🔥 新增：测试集采样 =====
        if hasattr(args, 'test_sample_num') and args.test_sample_num is not None:
            import random
            random.seed(args.seed)
            # 读取测试集并采样
            from utils import read_lines
            test_data = read_lines(self.test_file)
            if len(test_data) > args.test_sample_num:
                sampled_indices = sorted(random.sample(range(len(test_data)), args.test_sample_num))
                # 保存采样后的测试集路径（或直接加载）
                self.test_data_sampled = [test_data[i] for i in sampled_indices]
                self.logger.info(f"Test set sampled: {len(self.test_data_sampled)}/{len(test_data)} samples")
            else:
                self.test_data_sampled = test_data
                self.logger.info(f"Test set using all {len(test_data)} samples")
        else:
            self.test_data_sampled = None
            self.logger.info(f"Test set using all data from: {self.test_file}")

    def forward(self, prompt_pre="", eval_src=None, ref_texts=None, output=None):
        """分类任务推理"""
        if eval_src is None or ref_texts is None:
            # ===== 🔥 修改：使用采样后的数据 =====
            if hasattr(self, 'test_data_sampled') and self.test_data_sampled is not None:
                # 从采样后的数据加载
                eval_src, ref_texts = load_cls_data_sampled(self.verbalizers, self.test_data_sampled)
            else:
                eval_src, ref_texts = load_cls_data(self.verbalizers, self.dev_file)
        
        # 使用本地模型生成
        dataset = self.create_dataset(
            self.dev_file,
            eval_src,
            ref_texts,
            tokenizer=self.tokenizer,
            model="alpaca",
            batch_size=self.args.batch_size,
            prompt_num=self.args.prompt_num,
            prompt_pre=prompt_pre,
            task="cls",
            position=self.args.position,
        )
        record_evaluation_request(len(eval_src))
        set_call_context(call_type="task_evaluation")
        
        hypos = []
        model_path = self.args.local_model_path
        
        for data in tqdm(dataset, desc="Classifying"):
            pred = local_query(
                data,
                model_path=model_path,
                temperature=0,
                max_new_tokens=self.args.max_new_tokens
            )
            hypos.append(pred)
        
        # 提取答案
        pred_labels = []
        for h in hypos:
            label = first_appear_pred(h, dataset_classes_list[self.args.dataset], self.logger)
            pred_labels.append(label)
        
        score = cal_cls_score(pred_labels, ref_texts, metric="acc")
        return {"hypos": pred_labels, "scores": [score]}


class SimEvaluator(Evaluator):
    def __init__(self, args):
        super(SimEvaluator, self).__init__(args)
        if args.dev_file is None:
            args.dev_file = f"./data/sim/{args.dataset}/seed{args.seed}/dev.txt"
        
        self.dev_src, self.dev_tgt, self.test_src, self.test_tgt = load_sim_data(
            args.dataset, args.seed
        )

    def forward(self, prompt_pre="", eval_src=None, ref_texts=None, output=None):
        """简化任务推理"""
        if eval_src is None or ref_texts is None:
            eval_src = self.dev_src
            ref_texts = self.dev_tgt
        
        record_evaluation_request(len(eval_src))
        hypos = self.get_generations(prompt_pre, eval_src, ref_texts)
        sari_score = cal_sari(eval_src, hypos, ref_texts)
        return {"hypos": hypos, "scores": [sari_score]}
