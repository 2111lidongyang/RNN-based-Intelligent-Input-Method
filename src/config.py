# encoding: utf-8
# @author: DayDreamer
# @file: config.py
# @time: 2025/11/17 14:59
# @desc: 
"""
Your time is limited,So don't waste it living in someone else's life.
And most important,
Have the courage to follow your heart and intuition.
They somehow already know,
What you truly want to become,Everything else is secondary。
"""
TRAIN = 'train.txt'
TEST = 'test.txt'

LOG_DIR = './tf_dir/logs'

MODEL_PATH = '../models/best_model.pth'

# 学习率
LEARNING_RATE = 0.001
# 训练轮数
EPOCHS = 10
# 批大小
BATCH_SIZE = 64

EMBEDDING_DIM = 64  # 表示将每个词用多少维的向量表示（一个‘词向量’ == 列表 [15584, 2289, 11961, 11571, 11857] 中的一个元素）
HIDDEN_SIZE = 128  # RNN的隐藏层大小，也是输出的维度（全连接层的输入维度）
