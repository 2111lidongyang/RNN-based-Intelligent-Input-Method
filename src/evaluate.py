"""
评估模型
"""
from MyDataSet import get_dataloader
from MyModel import MyModel
import config
import torch
from tqdm import tqdm
from predict import predict


def evaluate(model, device, test_loader):
    """
    模型评估，返回top1和top5的acc
    """
    model.eval()
    top1_number = 0
    top5_number = 0
    for test_data, res_data in tqdm(test_loader, desc="评估中"):
        # test_data = test_data.to(device)
        res_data = res_data.tolist()  # 什么意思？

        # 4. 预测
        output = predict(model, device, test_data) 
        # 统计 top-1 和 top-5 正确率
        for pred, target in zip(output, res_data):
            if pred[0] == target:
                top1_number += 1
            if target in pred:
                top5_number += 1

    top1_acc = top1_number / len(test_loader)
    top5_acc = top5_number / len(test_loader)
    return top1_acc, top5_acc
  

def run_evaluate():
    """
    评估模型在测试集上的性能
    """
    # 1. 读取测试集
    test_loader = get_dataloader(train=False)
    # 2. 创建模型
    # 2.1 加载词典
    with open("word_set.txt", "r", encoding="utf-8") as f:
        word_list = [line.strip() for line in f]

    # 3. 加载模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MyModel(len(word_list)).to(device)
    # 注意: 如果模型是在GPU上训练的，但是在cpu上使用，那么就要加上，map_location=torch.device('cpu')
    model.load_state_dict(torch.load(config.MODEL_PATH, map_location=torch.device('cpu')))

    # 4. 评估模型
    top1_acc, top5_acc = evaluate(model, device, test_loader)
    print("top1_acc:", top1_acc)
    print("top5_acc:", top5_acc)

    """
    top1_acc: 21.861226336827816
    top5_acc: 38.366920582246024
    """



if __name__ == "__main__":
    run_evaluate()
