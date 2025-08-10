from datasets import load_from_disk
from trl import GRPOConfig, GRPOTrainer
from peft import LoraConfig, get_peft_model, PeftModel
from transformers import AutoModelForCausalLM
import re
import math
import numpy as np
import torch
from typing import List
from torch.autograd import Variable
from accelerate.utils import DistributedType
from scipy.stats import kendalltau
from datasets import load_dataset
import vllm.envs as envs
from collections import Counter
# envs.VLLM_HOST_IP="127.0.0.1"
# import os
# os.environ['CUDA_VISIBLE_DEVICES']="5,6,7,8"
# os.environ['http_proxy']="http://127.0.0.1:7891"
# os.environ['https_proxy']="http://127.0.0.1:7891"


def print_length_distribution(dataset, field_name="prompt"):
    lengths = [sum(len(content['content']) for content in sample[field_name]) for sample in dataset]
    
    # 打印基础统计
    print(f"总样本数: {len(lengths)}")
    print(f"最短长度: {min(lengths)}")
    print(f"最长长度: {max(lengths)}")
    print(f"平均长度: {np.mean(lengths):.2f}")
    print(f"中位数长度: {np.median(lengths)}")
    
    # 打印长度分布
    counter = Counter(lengths)
    print("\n长度分布(长度: 频次)：")
    for length, count in counter.most_common(20):
        print(f"{length}: {count}")


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


train_prompt_prefix = """
I will provide you with {num} passages, each indicated by number identifier []. \nRank the passages based on their relevance to query: {query}.
"""
train_prompt_post = """
Search Query: {query}. \nRank the {num} passages above based on their relevance to the search query. The passages should be listed in descending order using identifiers. The most relevant passages should be listed first. The output format should be [] > [], e.g., [1] > [2]. Only response the ranking results, do not say any word or explain.
"""

def extract_think(text):
    standard_match = re.search(r'<think>(.*?)</think>', text, re.DOTALL)
    if standard_match:
        return standard_match.group(1).strip()
    
    # 情况2：只有开标签 <think>...（无闭标签）
    open_tag_match = re.search(r'<think>(.*)', text, re.DOTALL)
    if open_tag_match:
        content = open_tag_match.group(1)
        # 尝试找到下一个标签作为结束点
        end_match = re.search(r'(</think>|<answer>|</answer>|$)', content)
        if end_match:
            return content[:end_match.start()].strip()
        return content.strip()
    
    # 情况3：思考内容有明确标识
    think_indicators = [
        r'(?:think|reasoning|thought process)[:\s]*\n?(.*?)(?:\n\n|$|</answer>)',
        r'(?:step by step|detailed thinking)[:\s]*\n?(.*?)(?:<answer>|$)',
        r'<think>(.*)$'  # 处理换行符问题
    ]
    for pattern in think_indicators:
        match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
    
    # 情况4：完全无标识 - 返回前2/3内容（假设思考在前）
    lines = text.split('\n')
    return '\n'.join(lines[:len(lines)*2//3]).strip()
    
def delete_think(text):
    think_content = extract_think(text)
    result = text.replace(think_content, '', 1).strip()
    return result

def count_trainable_parameters(model):
    # 初始化计数器
    total_trainable_params = 0
    
    # 遍历模型的所有named_parameters()
    for name, param in model.named_parameters():
        if param.requires_grad:
            num_params = param.numel()  # numel() 返回元素的数量
            total_trainable_params += num_params
            #print(f"Layer: {name} | Parameters: {num_params}")
    
    print(f"\nTotal number of trainable parameters: {total_trainable_params}")

def format_input(query,docs):

    input = [{"role":"system","content":"You are RankGPT, an intelligent assistant that can rank passages based on their relevancy to the query."}]
    input += [{"role":"user","content":train_prompt_prefix.format(num = len(docs),query = query)},{'role': 'assistant', 'content': 'Okay, please provide the passages.'}]
    for idx,doc in enumerate(docs):
        input +=     [
                        {"role":"user","content":f"[{idx+1}] : {doc}"},
                        {"role":"assistant","content":f"Received passage [{idx+1}]."}
                        ]
    input += [{"role":"user","content":train_prompt_post.format(query = query,num = len(docs))}]
    return input 
    
def orginize_data(example):
    query = example['query']
    docs = example['docs']
    rank = example['rank']
    input_prompt = format_input(query,docs)
    example['prompt'] = input_prompt
    example['ground_truth'] = rank

    return example
    
def extract_ranks(response:str) -> List[int]:
    # if '<think>' in all_responses[0]:
    #     all_responses = [delete_think(response) for response in all_responses]  
    pattern = re.compile(r'\d+')
    final_result = []
    string_numbers = pattern.findall(response)
        # 将字符串列表转换为整数列表
    if string_numbers: # 确保列表不为空
        int_numbers = [int(num) for num in string_numbers]
        # final_result.append(int_numbers)
    else:
        int_numbers = [1000]
    return int_numbers

def check_match(match, label):
    def has_same_ele(pred):
        return len(pred) != len(set(pred))
    label_length = len(label)
    same_flag = has_same_ele(match)
    if same_flag:
        pred_1 = list(dict.fromkeys(match))
    else:
        pred_1 = match
    pred_len = len(pred_1)
    if  pred_len > label_length:
        pred_2 = pred_1[:label_length]
    elif pred_len < label_length:
        pred_2 = pred_1 + (label_length - pred_len)*[pred_1[-1]]
    else:
        pred_2 = pred_1
    return pred_2

def reward_func_listwise(completions, ground_truth, **kwargs):
    completion_contents = [delete_think(completion[0]["content"]) for completion in completions]
    matches = [extract_ranks(completion) for completion in completion_contents]

    scores = []
    for match, label in zip(matches, ground_truth):
        match = check_match(match, label)
        # safe: avoid calling kendalltau on degenerate inputs
        if len(match) < 2 or len(set(match)) == 1 or len(set(label)) == 1:
            tau = 1
        else:
            tau = kendalltau(match, label).statistic
            if tau is None or math.isnan(tau):
                tau = 1
        scores.append(-float(tau))
    return scores
          

ori_dataset = load_dataset("LiuYuanCheng/Listwise_ReasonIR",cache_dir = "./cache")['train']
print("Successfully Load the dataset")
print("Starting map dataset to train")
dataset = ori_dataset.map(orginize_data)
dataset = dataset.remove_columns(['query','docs','rank'])
print("Successfully mapped dataset, using to train")
#torch.distributed.init_process_group(backend='nccl')
print(dataset)
#model_name = "Qwen/Qwen2.5-0.5B-Instruct"

batch_size = 8
num_generations = 8


model_name = 'Qwen3-8B'
training_args = GRPOConfig(output_dir=f"checkpoints/{model_name}/GRPO",
                           learning_rate=1e-5,
                           bf16=True,
                           max_completion_length=2048,
                           max_prompt_length=8192,
                           logging_steps=10,
                           use_vllm=True,
                           #local_rank = -1,
                           #vllm_dtype="bfloat16",
                           vllm_mode = "colocate",
                           per_device_train_batch_size=batch_size,
                           report_to='wandb',
                           num_generations=num_generations,
                           log_completions=True,
                           deepspeed='ds_zero0_config.json',
                           gradient_checkpointing=True,
                           gradient_checkpointing_kwargs=dict(use_reentrant=True)
                           )
# training_args.distributed_state.distributed_type = DistributedType.DEEPSPEED
# lora_model.print_trainable_parameters()
# model.print_trainable_parameters()
#model_name = "/netcache/huggingface/Qwen3-0.6B"
model_name = "Qwen3-8B"
model = AutoModelForCausalLM.from_pretrained(
                                                model_name
                                                ).to(device)
trainer = GRPOTrainer(
    model=model,
    #model = lora_model,
    reward_funcs=reward_func_listwise,
    args=training_args,
    train_dataset=dataset,
)
print_length_distribution(dataset)
count_trainable_parameters(trainer.model)
trainer.train(resume_from_checkpoint=False)

# del os.environ['http_proxy']
# del os.environ['https_proxy']