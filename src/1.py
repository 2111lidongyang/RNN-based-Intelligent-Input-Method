class Solution:

    def reverseWord(self , str_1: str):
        # write code here
        def back(str_):
            temp_s = ''
            # 从后往前遍历字符串
            for s in range(len(str_) - 1, -1, -1):
                # print("111",s)
                temp_s = temp_s + str_[s]
            return temp_s
        start_index = 0
        str_temp = ''
        for i in range(len(str_1)):
            # print(str_1[i]+"1")
            if str_1[i] == ' ' or i == len(str_1) - 1:
                # 将i - 1 的字符串进行倒序
                # print("存在空格")
                if i == len(str_1) -1:
                    temp_str = str_1[start_index:]
                else:
                    temp_str = str_1[start_index:i] 
                print(temp_str)
                res = back(temp_str)
                str_temp =  str_temp + res + ' '
                start_index = i + 1
            else:
                pass
            print("本轮结果", str_temp)

        return str_temp

s = Solution()
print(s.reverseWord("I am a programmer"))