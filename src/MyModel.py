# encoding: utf-8
# @author: DayDreamer
# @file: MyModel.py.py
# @time: 2025/11/17 13:09
# @desc: 
"""
Your time is limited,So don't waste it living in someone else's life.
And most important,
Have the courage to follow your heart and intuition.
They somehow already know,
What you truly want to become,Everything else is secondary。
"""
"""
定义模型结构
"""

import torch.nn as nn
import config


class MyModel(nn.Module):
    def __init__(self, vocab_size):
        """
        :param vocab_size: 词表大小（有多少个词）
        """
        # 主要有3层，第一层是嵌入层，第二层是RNN层，第三层是全连接层
        super(MyModel, self).__init__()
        self.embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=config.EMBEDDING_DIM)
        self.rnn = nn.RNN(input_size=config.EMBEDDING_DIM, hidden_size=config.HIDDEN_SIZE, num_layers=1,
                          batch_first=True)
        self.fc = nn.Linear(in_features=config.HIDDEN_SIZE, out_features=vocab_size)

    def forward(self, x):
        """
        前向传播

        :param x: input tensor [batch_size, seq_len]
        :return: None
        """
        # x 的shape [batch_size, seq_len]
        # 进行词嵌入（将每个batch中的每个词以EMBEDDING_DIM维向量表示）
        embed = self.embedding(x)  # 输出的shape：[batch_size, seq_len, EMBEDDING_DIM]
        # 进行RNN层的前向传播
        output, _ = self.rnn(embed)  # 输出的shape：[batch_size, seq_len, HIDDEN_SIZE]
        # 进行全连接层的前向传播 (将每个batch中的每个词的 隐藏层输出 映射到词表大小的空间上)
        output = self.fc(output)  # 输出的shape：[batch_size, seq_len, vocab_size]
        # 取最后一个时间步的输出作为预测结果
        output = output[:, -1, :]
        return output
