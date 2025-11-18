# encoding: utf-8
# @author: DayDreamer
# @file: train.py
# @time: 2025/11/17 14:50
# @desc: 
"""
Your time is limited,So don't waste it living in someone else's life.
And most important,
Have the courage to follow your heart and intuition.
They somehow already know,
What you truly want to become,Everything else is secondary。
"""
import time

import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

import config
from MyDataSet import get_dataloader
from MyModel import MyModel

"""
训练模型
"""


def train_epoch(model, loss_func, optimizer, device, dataloder):
    """
    训练一个epoch
    :param model: 模型
    :param loss_func: 损失函数
    :param optimizer: 优化器
    :param device: 设备
    :param dataloder: 数据集
    :return: 平均损失函数值
    """
    model.train()
    total_loss = 0
    for inputs, targets in tqdm(dataloder, desc="训练"):
        inputs = inputs.to(device)
        targets = targets.to(device)
        # 1. 前向传播
        # 前向传播input的shape: [batch_size, seq_len]
        # 输出output的shape: [batch_size, vocab_size]
        outputs = model(inputs)
        # print(outputs.shape)
        # print(targets.shape)
        # 2. 计算损失
        loss = loss_func(outputs, targets)

        # 3. 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        # 4. 记录总损失
        total_loss += loss.item()
    # 5. 计算平均损失
    avg_loss = total_loss / len(dataloder)
    return avg_loss


def train():
    # 1. 加载数据
    dataloder = get_dataloader()
    # 2. 定义模型
    # 2.1 获取词表的大小
    with open('src/word_set.txt', 'r', encoding='utf-8') as f:
        vocabs = f.readlines()
        vocabs = [vocab.strip() for vocab in vocabs]
        vocab_size = len(vocabs)
        # print(vocab_size)
    # 2.2 获取设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # 2.3 定义模型
    model = MyModel(vocab_size).to(device)
    # 3. 创建损失函数
    loss_func = nn.CrossEntropyLoss()
    # 4. 定义优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

    # 5. tensorboard writer
    # writer = SummaryWriter(log_dir=config.LOG_DIR + '/' + time.strftime('%Y-%m-%d %H:%M:%S'))

    best_loss = float('inf')  # 记录最佳损失
    for epoch in range(1, config.EPOCHS + 1):
        print("=" * 10 + "Epoch: %d" % epoch + "=" * 10)
        # 5. 训练模型
        loss = train_epoch(model, loss_func, optimizer, device, dataloder)
        print("Epoch: %d, Loss: %.4f" % (epoch, loss))

        # 记录训练结果
        # writer.add_scalar('Loss/train', loss, epoch)

        # 保存模型
        # 什么条件下才保存模型？
        if loss < best_loss:
            best_loss = loss
            torch.save(model.state_dict(), config.MODEL_PATH)

    # writer.close()


if __name__ == '__main__':
    train()
