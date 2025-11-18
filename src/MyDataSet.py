# encoding: utf-8
# @author: DayDreamer
# @file: MyDataSet.py.py
# @time: 2025/11/17 12:48
# @desc: 
"""
Your time is limited,So don't waste it living in someone else's life.
And most important,
Have the courage to follow your heart and intuition.
They somehow already know,
What you truly want to become,Everything else is secondary。
"""
import config

"""
自定义数据集类
"""
import torch
from torch.utils.data import Dataset, DataLoader


class InputMethodDataSet(Dataset):
    def __init__(self, data_path):
        # 读取数据，数据文件为.txt格式
        # 数据示例：{"input": [15584, 2289, 11961, 11571, 11857], "target": 7752}
        """
        :param data_path: 数据文件路径
        """
        self.data = open(data_path, 'r').readlines()
        # 将数据转换为字典格式
        self.data = [eval(line.strip()) for line in self.data]
        # 打印数据集大小
        print("数据集大小：", len(self.data))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        # 返回数据集中第index个样本的input和target
        input_tensor = torch.tensor(self.data[index]['input'], dtype=torch.long)
        target_tensor = torch.tensor(self.data[index]['target'], dtype=torch.long)
        return input_tensor, target_tensor


def get_dataloader(train=True):
    """
    获取数据加载器。
    :param train: 是否加载训练集（True 加载训练集，False 加载测试集）。
    :return: DataLoader 对象。
    """
    file_name = config.TRAIN if train else config.TEST
    dataset = InputMethodDataSet(file_name)
    return DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=True)


if __name__ == '__main__':
    # 测试数据集
    train_loader = get_dataloader(train=False)
    for i, (input_tensor, target_tensor) in enumerate(train_loader):
        print("第{}个batch：的input_tensor大小为{}, target_tensor大小为{}".format(i + 1, input_tensor.shape, target_tensor.shape))
        # break
        # input_tensor.shape: torch.Size([128, 5])  [batch_size, seq_len]  seq_len表示输入序列长度（输入句子的长度）
        # target_tensor.shape: torch.Size([128, 1])  [batch_size, 1]
        # print(input_tensor)
        # print(target_tensor)
        break

