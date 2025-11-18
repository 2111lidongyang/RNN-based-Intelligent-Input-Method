# encoding: utf-8
# @author: DayDreamer
# @file: predict.py.py
# @time: 2025/11/17 16:15
# @desc: 
"""
Your time is limited,So don't waste it living in someone else's life.
And most important,
Have the courage to follow your heart and intuition.
They somehow already know,
What you truly want to become,Everything else is secondary。
"""
import jieba
import torch

import config
from MyModel import MyModel

def predict(model, device, input_data):
    """
    模型预测，返回top5
    """
    ids = input_data.to(device) # [batch_size, vocab_size]
    # 4. 预测
    model.eval()
    with torch.no_grad():  # 只进行前向传播，不需要自动计算梯度，节省内存
        output = model(ids) 
    # 5. 输出预测结果
    # print("output的shape:".format(output.shape))
    # 取出概率最大的5个词
    # 解释一下 topk_output 的计算过程
    topk_output = output.topk(5, dim=1)
    # topk_output 是一个元组，包含两个张量：
    # - values: 每个样本在词汇表中概率最高的5个值
    # - indices: 每个样本在词汇表中概率最高的5个索引
    # 我们只需要 indices 张量
    topk_output = topk_output.indices.squeeze(0) # [seq_len, 5]
    return topk_output


def run_predict(input_data):
    # 1. 分词，将句子转换为词序列
    words = jieba.lcut(input_data)
    # 2. 将词序列转换为id
    # 2.1 加载词典
    with open("word_set.txt", "r", encoding="utf-8") as f:
        word_list = [line.strip() for line in f]
    # 2.2 构建词典
    word_to_id = {word: i for i, word in enumerate(word_list)}
    id_to_word = {i: word for i, word in enumerate(word_list)}
    # 2.3 将词序列转换为id序列(可能有不存在的词)
    ids = [word_to_id.get(word, 0) for word in words]
    # 2.4 将 id 序列转换为tensor
    ids = torch.tensor(ids, dtype=torch.long)
    # 2.5 增加一个维度batch_size=1，方便后续处理[batch_size, seq_len]
    # 也可以这么写
    # ids =  torch.tensor([ids], dtype=torch.long)
    ids = ids.unsqueeze(0)

    # 3. 加载模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MyModel(len(word_list)).to(device)
    # 注意: 如果模型是在GPU上训练的，但是在cpu上使用，那么就要加上，map_location=torch.device('cpu')
    model.load_state_dict(torch.load(config.MODEL_PATH, map_location=torch.device('cpu')))

    # 4. 预测
    topk_output = predict(model, device, ids)
    # 5. 将id转换为词
    maybe_tokens = [id_to_word.get(id.item(), "<UNK>") for id in topk_output]
    return maybe_tokens



if __name__ == '__main__':
    maybe_tokens = run_predict("我知道")
    print("推荐的词：", maybe_tokens)
