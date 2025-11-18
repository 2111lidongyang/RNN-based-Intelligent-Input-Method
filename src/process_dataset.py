# encoding: utf-8
# @author: DayDreamer
# @file: process_dataset.py
# @time: 2025/10/29 15:25
# @desc: 
"""
Your time is limited,So don't waste it living in someone else's life.
And most important,
Have the courage to follow your heart and intuition.
They somehow already know,
What you truly want to become,Everything else is secondary。
"""
import json
import jieba


def get_word_set_and_save_dialog():
    """
    将对话记录转成句子（synthesized.txt）以及词典（word_set.txt）
    """
    # 1. 读取数据集 jsonl 文件
    with open("../synthesized_.jsonl", "r", encoding="utf-8") as f:
        with open("synthesized.txt", "w", encoding="utf-8") as fw:
            word_set = set()
            for line in f:
                # 2. 解析 json 数据
                data = json.loads(line)
                # 3. 处理数据(提取dialog部分)
                dialog = data["dialog"]  # list
                # print(dialog)

                for content in dialog:
                    data = content[6:]
                    # print(data)
                    fw.write(data + "\n")

                    # 分词
                    """
                    lcut 和 cut 的区别：
                    lcut 是精确模式，cut 是全模式，lcut 速度快，cut 准确率高。
                    """
                    seg_list = jieba.lcut(data)
                    # print(" ".join(seg_list))
                    word_set.update(seg_list)
                    # break

                # break

    # print(len(word_set))

    # 4. 保存分词结果
    with open("word_set.txt", "w", encoding="utf-8") as f:
        f.write("UNK\n")
        for word in word_set:
            f.write(word + "\n")


def word_to_id():
    """
    依据词典将句子以滑动窗口的形式制作成训练集（train.txt）和测试集（test.txt）
    """
    # 1. 读取分词结果
    with open("word_set.txt", "r", encoding="utf-8") as f:
        word_set = [line.strip() for line in f]

    # 2. 构建词典
    # word: id
    word_to_id = {word: i for i, word in enumerate(word_set)}
    # print(word_to_id)

    # 读取句子
    with open("synthesized.txt", "r", encoding="utf-8") as f:
        content_list = []
        for line in f:
            # 分词
            seg_list = jieba.lcut(line.strip())
            # 转换成 id
            id_list = [word_to_id.get(word, 0) for word in seg_list]
            # print(" ".join(str(i) for i in id_list))
            content_list.append(id_list)

        # 划分训练集和测试集
        train_data = content_list[:int(len(content_list) * 0.8)]
        test_data = content_list[int(len(content_list) * 0.8):]
        # from sklearn.model_selection import train_test_split
        # train_data, test_data = train_test_split(content_list, test_size=0.2)

        # 处理训练集
        with open("train.txt", "w", encoding="utf-8") as f:
            for c in train_data:
                for i in range(len(c) - 5):
                    input_data = c[i:i + 5]
                    target_data = c[i + 5]
                    temp_dict = {"input": input_data, "target": target_data}
                    f.write(json.dumps(temp_dict) + "\n")
                    # print(temp_dict)
                    # break
                # break
        # 处理测试集
        with open("test.txt", "w", encoding="utf-8") as f:
            for c in test_data:
                for i in range(len(c) - 5):
                    input_data = c[i:i + 5]
                    target_data = c[i + 5]
                    temp_dict = {"input": input_data, "target": target_data}
                    f.write(json.dumps(temp_dict) + "\n")
                    # print(temp_dict)
                    # break
                # break


if __name__ == '__main__':
    word_to_id()
